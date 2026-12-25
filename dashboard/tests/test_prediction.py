import hashlib
import json
import shlex
import subprocess
import sys

import pytest
from pydantic import ValidationError

from autotuning.predictive import _signed_calibration
from dashboard.schemas.prediction import PredictionReport, PredictionRequest
from dashboard.services.memory import estimate_capacity, profile_capacity_limit, runtime_memory_report
from dashboard.services.prediction import ROOT, calibrations, measurement_command, pareto_points, predict
from dashboard.services.prediction_validation import validate_prediction
from dashboard.services.telemetry import measured_pareto, telemetry_summary


def test_real_archive_prediction_matches_cli(tmp_path):
    request = PredictionRequest(platform="sdumont", size=3328, decomposition="2d")
    studio = predict(request)
    assert studio.status == "PREDICTED"
    assert studio.best.provenance == "PREDICTED"
    assert studio.best.calibration_provenance == "legacy-unverified"
    assert len(studio.ranking) == 8
    assert studio.rejections
    assert sum(item["schema"] == 1 for item in calibrations("sdumont")) == 8
    jureca_models = calibrations("jureca")
    assert jureca_models and any(item["schema"] == 2 for item in jureca_models)
    assert not predict(PredictionRequest(platform="jupiter")).best
    assert "calibrate --help" in predict(PredictionRequest(platform="jupiter")).failure_reason
    assert PredictionReport.model_validate_json(studio.model_dump_json()) == studio

    result = subprocess.run([sys.executable, *shlex.split(studio.cli)[1:], "--output", str(tmp_path)],
                            cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    cli = json.loads((tmp_path / "autotuning_prediction.json").read_text())
    assert cli["best"]["predicted_s"] == pytest.approx(studio.best.predicted_s)
    assert cli["best"]["library"] == studio.best.library
    assert shlex.split(measurement_command(studio))[-2:] == ["--summa-bk", str(studio.best.summa_bk)]


def test_candidate_rejections_and_extrapolated_energy():
    request = PredictionRequest(platform="sdumont", size=8192, decomposition="2d", objective="energy",
                                gpu_power_w=150, memory_preflight="auto")
    report = predict(request)
    assert report.best.provenance == "EXTRAPOLATED"
    assert report.best.predicted_gpu_energy_j == pytest.approx(report.best.predicted_gpu_seconds * 150)
    assert report.best.energy_source == "cli:--gpu-power-w"
    points = pareto_points(report.ranking, "predicted_s", "estimated_peak_memory_gib")
    assert any(point["pareto_optimal"] for point in points)
    for index, expected in enumerate(points):
        x, y = expected["predicted_s"], expected["predicted_gpu_seconds"]
        dominated = any(
            other["predicted_s"] <= x and other["predicted_gpu_seconds"] <= y
            and (other["predicted_s"], other["predicted_gpu_seconds"]) != (x, y)
            for j, other in enumerate(points) if j != index
        )
        assert expected["pareto_optimal"] == (not dominated)

    limited = predict(PredictionRequest(**dict(request.model_dump(), deadline=1e-8)))
    assert not limited.best and limited.search_space["exclusions_by_reason"]["deadline"] > 0
    assert any("deadline" in row.reason.lower() for row in limited.rejections)
    miss = predict(PredictionRequest(**dict(request.model_dump(), gpu_memory_mib=1)))
    assert not miss.best and miss.search_space["memory_rejected"] > 0
    assert any(row.memory_preflight_estimate["decision"] == "skip"
               for row in miss.rejections if row.memory_preflight_estimate)


def test_schema_resolves_supported_options():
    with pytest.raises(ValidationError, match="selected|Select supported"):
        PredictionRequest(platform="sdumont", libraries=("AUTO", "NNN"))
    with pytest.raises(ValidationError, match="both process-grid"):
        PredictionRequest(platform="sdumont", grid_rows=1)
    with pytest.raises(ValidationError, match="requires a deadline"):
        PredictionRequest(platform="sdumont", deadline_policy="upper-bound")


def test_memory_uses_native_allocation_and_unknown_free_capacity():
    options = {"hbm_mib": 32, "host_mib": 1024}
    small = estimate_capacity(512, 4, 1, "2d", "NNN", include_ranks=True, **options)["memory_preflight_estimate"]
    assert small["memory_capacity_class"] == "UNKNOWN"
    assert small["decision"] == "proceed"
    assert len(small["rank_reports"]) == 4
    assert small["rank_reports"][0]["matrix_a_bytes"] == 8 * 256 * 512
    assert not small["measured"]
    large = estimate_capacity(1 << 15, 4, 1, "2d", "NNN", **options)["memory_preflight_estimate"]
    assert large["memory_capacity_class"] == "INFEASIBLE"
    assert large["decision"] == "skip"
    limit = profile_capacity_limit(8192, 4, 1, "2d", "NNN", **options)
    assert 0 < limit < 8192
    upper = estimate_capacity(limit, 4, 1, "2d", "NNN", **options)["memory_preflight_estimate"]
    above = estimate_capacity(limit + 2, 4, 1, "2d", "NNN", **options)["memory_preflight_estimate"]
    assert upper["estimated_peak_memory_bytes"] <= upper["profile_budget_upper_bound_bytes"]
    assert above["estimated_peak_memory_bytes"] > above["profile_budget_upper_bound_bytes"]


def test_telemetry_keeps_scope_and_explicitly_unavailable_power():
    samples = {
        "explicit": {"logical_case": {"size": 1024, "library": "MMM"}, "memory": "explicit",
                     "energy_scope": "GPU-only, benchmark MPI timing window",
                     "power": {"gpu_energy_j": 12, "duration_s": 0.1, "mean_gpu_power_w": 30}},
        "managed": {"logical_case": {"size": 1024}, "power": {"measurement_error": "no bracket"}},
    }
    raw = json.dumps(samples).encode()
    rows = telemetry_summary(raw, "summary.json")
    assert rows[0]["Provenance"] == "MEASURED"
    assert rows[0]["Energy scope"] == samples["explicit"]["energy_scope"]
    assert rows[0]["Source SHA-256"] == hashlib.sha256(raw).hexdigest()
    assert rows[1]["Measured GPU energy (J)"] is None
    assert rows[1]["Provenance"] == "UNAVAILABLE"


def test_measured_energy_pareto_uses_per_multiplication_medians():
    def launch(seconds, energy, *, ranks, strategy, **extra):
        return {
            "logical_case": {"size": 16384, "ranks": ranks, "library": strategy, "loops": 12,
                             "warmups": 1, "decomposition": "1d", "compute_backend": "cublas"},
            "memory": "explicit", "energy_scope": "GPU-only, benchmark MPI timing window",
            "benchmark_mean_s": seconds,
            "power": {"duration_s": 12 * seconds, "gpu_energy_j": 12 * energy},
            **extra,
        }

    summary = {
        "1gpu-NNN-1": launch(2, 260, ranks=1, strategy="NNN"),
        "1gpu-NNN-2": launch(4, 280, ranks=1, strategy="NNN"),
        "4gpu-NNN": launch(1, 350, ranks=4, strategy="NNN"),
        "1gpu-YYY": launch(5, 300, ranks=1, strategy="YYY"),
        "synthetic": launch(0.25, 1, ranks=1, strategy="NNN", synthetic=True),
    }
    rows = telemetry_summary(json.dumps(summary).encode(), "summary.json")
    ranking = measured_pareto(rows, 16384)
    assert [(row["GPUs"], row["Strategy"], row["Status"]) for row in ranking] == [
        (4, "NNN", "Pareto-optimal"), (1, "NNN", "Pareto-optimal"), (1, "YYY", "Pareto-optimal"),
    ]
    assert ranking[0]["Comparison cohort"] == ranking[1]["Comparison cohort"]
    assert ranking[1]["Comparison cohort"] != ranking[2]["Comparison cohort"]
    assert ranking[1]["Time per multiplication (s)"] == 3
    assert ranking[1]["GPU energy per multiplication (J)"] == 270
    assert ranking[1]["Launches"] == 2
    assert not measured_pareto(rows, 8192)


def test_runtime_memory_distinguishes_observed_capacity_from_estimate():
    raw = json.dumps({
        "run_id": "fixture", "preflight": [{"library": "MMM", "iteration": 1, "reports": [{
            "scope": "global", "gpu_memory_total_bytes": 120, "gpu_memory_free_bytes": 100,
            "estimated_peak_memory_bytes": 25, "decision": "proceed",
        }]}],
    }).encode()
    rows = runtime_memory_report(raw, "memory-report.json")
    assert rows[0]["Capacity provenance"] == "MEASURED"
    assert rows[0]["Allocation provenance"] == "PREDICTED"
    assert rows[0]["Observed device free (B)"] == 100
    assert rows[0]["Estimated peak GPU bytes (B)"] == 25


def _validation_fixture(path, second_strategy="YYY"):
    """Synthetic unit-test files exercising signed source validation."""
    gpu_topology = "fixture topology"
    signature = _signed_calibration({
        "schema_version": 2, "ranks": 1, "decomposition": "1d",
        "slurm_nodes": "1", "gpus_per_node": "1", "memory_mib": 32768,
        "gpu_models": ["Fixture GPU"], "driver_versions": ["fixture-driver"],
        "gpu_compute_capabilities": ["7.0"], "software": {}, "cuda_visible_devices": "0",
        "rank_placement": {}, "runtime_settings": {}, "binary_sha256": "fixture-binary",
        "local_topology_sha256": hashlib.sha256(gpu_topology.encode()).hexdigest(),
    }, {
        "launcher": "test-launcher", "launcher_args_sha256": hashlib.sha256(b"[]").hexdigest(),
        "warmup": 2, "warmup_mode": "external", "repeats": 5, "inner_loops": 1, "device_map": "local",
    })
    candidates = [
        dict(library=library, grid_rows=None, grid_cols=None, summa_bk=None,
             measurements=[{"size": size, "median_s": seconds, "allocation_id": "training",
                            "source_sha256": "training-file-hash"}
                           for size, seconds in ((1024, factor), (4096, 4 * factor))])
        for library, factor in (("MMM", 1), (second_strategy, 2))
    ]
    model = path / "model.json"
    model.write_text(json.dumps({"schema": 2, "signature": signature, "candidates": candidates}))
    files = []
    for library, measured, allocation in (("MMM", 3, "validation"), (second_strategy, 2, "validation"), ("MMM", 3, "training")):
        benchmark = {
            "schema_version": 2, "run_id": f"{library}-{allocation}",
            "environment": {
                "user": {"allocation_id": allocation, "calibration_signature_id": signature["id"]},
                "gpu_topology": gpu_topology, "binaries": {"mm_1d": signature["binary_sha256"]},
                "gpu_inventory": [{"name": "Fixture GPU", "driver_version": "fixture-driver"}],
            },
            "command_args": {"size": 2048, "ranks": 1, "decomposition": "1d", "libraries": [library],
                             "compute_backend": "cuda", "memory": "explicit", "launcher_args": "",
                             **{key: val for key, val in signature["measurement_protocol"].items()
                                if key != "launcher_args_sha256"}},
            "results": [{"validated": True, "library": library, "median_s": measured,
                         "seconds_semantics": "mean_seconds_per_multiplication"}],
        }
        file = path / f"{benchmark['run_id']}.json"
        file.write_text(json.dumps(benchmark))
        files.append(file)
    return model, files


def test_validation_excludes_training_and_refuses_incomparable_regret(tmp_path):
    model, files = _validation_fixture(tmp_path)
    report = predict(PredictionRequest(
        platform="sdumont", calibration=str(model), size=2048, ranks=(1,), decomposition="1d",
    ))
    assert report.best is not None, report.failure_reason
    validation = validate_prediction(report, files)
    assert len(validation["pairs"]) == 2 and len(validation["rejected"]) == 1
    assert "disjoint" in validation["rejected"][str(files[2])]
    metrics = validation["metrics"]
    assert metrics["MAE (s)"] == pytest.approx(1.5)
    assert metrics["Top-1 accuracy (%)"] == 0
    assert metrics["Top-3 accuracy (%)"] == 100
    assert metrics["Selection regret (%)"] == 50
    for field, value in [
        ("output_distribution", "replicated"),
        ("input_distribution", "row-block A; root B"),
        ("memory_comparison_contract", "managed"),
    ]:
        mixed = report.model_copy(deep=True)
        setattr(mixed.ranking[1], field, value)
        mixed_metrics = validate_prediction(mixed, files)["metrics"]
        assert mixed_metrics["Top-1 accuracy (%)"] is None
        assert mixed_metrics["Selection regret (%)"] is None


def test_prediction_ranks_mixed_output_contracts_and_honors_explicit_filter(tmp_path):
    model, _ = _validation_fixture(tmp_path, "NNN")
    request = PredictionRequest(platform="sdumont", calibration=str(model), size=2048,
                                ranks=(1,), decomposition="1d")
    report = predict(request)
    assert report.best.library == "MMM"
    assert [(row.library, row.output_distribution) for row in report.ranking] == [
        ("MMM", "root"), ("NNN", "replicated"),
    ]
    assert request.memory_preflight == "off"
    assert report.best.memory_preflight_estimate["decision"] == "not_evaluated"
    assert report.best.estimated_peak_memory_gib is None
    report = predict(request.model_copy(update={"output_distribution": "root"}))
    assert report.best.library == "MMM"
    assert {row.output_distribution for row in report.ranking} == {"root"}


def test_prediction_report_preserves_mixed_input_output_and_memory_contracts(tmp_path):
    model, _ = _validation_fixture(tmp_path, "SSS")
    base = json.loads(model.read_text())
    models = tmp_path / "models"
    models.mkdir()
    (models / "explicit.json").write_text(json.dumps(base))
    alternate = dict(base["candidates"][0], library="NNN")
    (models / "managed.json").write_text(json.dumps(
        dict(base, memory="managed", compute_backend="cublas", candidates=[alternate])
    ))
    report = predict(PredictionRequest(platform="sdumont", calibration=str(models), size=2048,
                                       ranks=(1,), decomposition="1d", compute_backend="auto", memory="auto"))
    assert report.status == "PREDICTED"
    assert report.mixed_input_placements and report.mixed_output_placements and report.mixed_memory_contracts
    assert {row.library: (row.input_distribution, row.output_distribution, row.memory_comparison_contract)
            for row in report.ranking} == {
        "MMM": ("root A and B", "root", "device-resident-allocation"),
        "NNN": ("root A and B", "replicated", "managed"),
        "SSS": ("row-block A; root B", "distributed", "device-resident-allocation"),
    }
    assert PredictionReport.model_validate_json(report.model_dump_json()) == report


def test_validation_accepts_module_paths_but_rejects_runtime_drift(tmp_path):
    model, files = _validation_fixture(tmp_path)
    report = predict(PredictionRequest(
        platform="sdumont", calibration=str(model), size=2048, ranks=(1,), decomposition="1d",
    ))
    benchmark = json.loads(files[0].read_text())
    benchmark["environment"]["runtime"] = {
        "NCCL_DIR": "/modules/nccl", "NCCL_HOME": "/modules/nccl", "NVSHMEM_HOME": "/modules/nvshmem",
    }
    files[0].write_text(json.dumps(benchmark))
    assert len(validate_prediction(report, files[:1])["pairs"]) == 1

    benchmark["environment"]["runtime"]["NCCL_ALGO"] = "Ring"
    files[0].write_text(json.dumps(benchmark))
    assert str(files[0]) in validate_prediction(report, files[:1])["rejected"]


def test_optimization_streamlit_smoke():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_string("""
from dashboard.views.optimization import render_predictive_autotuning
render_predictive_autotuning('sdumont')
""").run()
    assert not app.exception
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state["studio_prediction"].status == "PREDICTED"
    assert app.metric[0].label == "Predicted time"
