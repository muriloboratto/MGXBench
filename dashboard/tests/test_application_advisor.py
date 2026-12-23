"""Advisor contracts and UI smoke tests. Test fixtures never become campaign data."""

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from application_advisor.descriptor import Coefficients, Phase, read_descriptor, template
from application_advisor.engine import advise, execution_forecast
from application_advisor.evidence import (
    coverage, feedback_records, observations, profile_features, review_reports, save_feedback,
)
from application_advisor.workloads import fingerprint, phase_costs, point_to_point_seconds, roofline_seconds, stencil_distribution
from dashboard.schemas.prediction import PredictionRequest
from dashboard.services.history import HistoryStore
from dashboard.services.prediction import ROOT, calibration_locations, predict
from dashboard.services.results import load_results
from dashboard.tests.test_prediction import _validation_fixture


def test_descriptor_formats_validation_and_fingerprint():
    d = read_descriptor(b"""
schema_version: "1.0"
application:
  name: DG
  workload_class: gemm
  precision: fp64
  adapter: mgxbench_fp64_gemm
problem: {n: 16, iterations: 2}
""", "model.yaml")
    assert d.application.workload_class == "W01"
    assert read_descriptor(d.model_dump_json().encode(), "a.json") == d
    f = fingerprint(d)
    assert f.bottleneck == "Unknown"
    assert f.features["FLOPs"].value == 4 * 16**3
    assert f.features["FLOPs"].provenance == "ANALYTICAL"
    assert f.features["Arithmetic intensity (FLOP/B)"].provenance == "UNAVAILABLE"
    with pytest.raises(ValidationError):
        read_descriptor(b'{"schema_version":"8.0"}', "bad.json")
    with pytest.raises(ValueError, match="aliases"):
        read_descriptor(b"application: &a { recursive: *a }", "bad.yml")
    with pytest.raises(ValueError, match="unique"):
        read_descriptor(b"schema_version: '1.0'\nschema_version: '2.0'", "bad.yml")


def test_unsupported_and_missing_calibration_cannot_return_validated_prediction():
    for name in ("Distributed FFT", "Reverse Time Migration", "Distributed 3D Stencil"):
        report = advise(template(name), ["AUTO"])
        assert not report.recommendations
        assert report.calibration
        assert all(row.get("provenance") != "MEASURED" for row in report.candidates)
    bad = template("Distributed Dense GEMM")
    bad.application.precision = "fp32"
    assert advise(bad, ["sdumont"]).status == "OUT_OF_DISTRIBUTION"


def test_advisor_uses_engine_cli_and_keeps_archives_comparable(tmp_path):
    d = template("Distributed Dense GEMM")
    d.resources.allow_unknown_memory = True
    d.resources.gpu_candidates = (1, 4)
    path = calibration_locations("sdumont")[0]
    result = advise(d, ["sdumont"], calibration=path)
    best = result.recommendations[0]
    forecast = execution_forecast(result, best)
    original = predict(forecast.request)
    assert forecast.best == original.best
    assert best["memory_feasibility"] == "UNKNOWN"
    assert best["seconds"] == pytest.approx(original.best.predicted_s)
    run = subprocess.run([sys.executable, *shlex.split(forecast.cli)[1:], "--output", str(tmp_path)],
                         cwd=ROOT, capture_output=True, text=True, timeout=20)
    assert run.returncode == 0, run.stderr
    cli = json.loads((tmp_path / "autotuning_prediction.json").read_text())
    assert cli["best"]["predicted_s"] == pytest.approx(best["seconds"])
    assert cli["best"]["library"] == best["strategy"]

    cross = advise(d, ["auto"])
    assert {row["platform"] for row in cross.candidates} == {"sdumont", "jureca"}
    assert "jupiter" in {row["platform"] for row in cross.rejected}
    assert all(row["provenance"] in {"PREDICTED", "EXTRAPOLATED"} for row in cross.candidates)


def test_memory_deadline_energy_and_pareto():
    d = template("Distributed Dense GEMM")
    path = calibration_locations("sdumont")[0]
    assert advise(d, ["sdumont"], calibration=path).status == "CONDITIONAL_EVIDENCE"
    d.resources.allow_unknown_memory = True
    d.resources.hbm_budget_mib = 1
    assert advise(d, ["sdumont"], calibration=path).search["memory_rejected"]
    d.resources.hbm_budget_mib = None
    d.optimization.objective = "deadline"
    d.optimization.deadline_s = 1e-8
    result = advise(d, ["sdumont"], calibration=path)
    assert not result.recommendations
    assert any("deadline" in row["reason"].lower() for row in result.rejected)
    d.optimization.deadline_s = None
    d.optimization.objective = "energy"
    assert not advise(d, ["sdumont"], calibration=path).recommendations
    d.optimization.assumed_gpu_power_w = 150
    result = advise(d, ["sdumont"], calibration=path)
    assert result.recommendations[0]["energy_j"] == pytest.approx(result.recommendations[0]["gpu_seconds"] * 150)
    d.optimization.objective = "balanced"
    result = advise(d, ["sdumont"], calibration=path)
    assert result.recommendations[0]["pareto_optimal"]


def test_stencil_geometry_and_coefficient_matching():
    d = template("Distributed 3D Stencil")
    d.problem.nx, d.problem.ny, d.problem.nz = 16, 8, 8
    d.problem.time_steps = 2
    d.memory.bytes_per_point_per_step = 16
    d.resources.gpu_candidates = (2,)
    d.resources.hbm_budget_mib = 1
    d.capabilities.process_grid = (2, 1, 1)
    d.capabilities.compute_backends = ("cuda",)
    geometry = stencil_distribution(d, 2)
    assert geometry["local_dimensions"] == (8, 8, 8)
    assert geometry["messages_per_gpu"] == 1
    assert geometry["send_bytes_per_gpu"] == 8 * 8 * 8
    assert roofline_seconds(10, 40, 5, 10) == 4
    assert point_to_point_seconds(3, 40, 0.1, 10) == pytest.approx(4.3)
    with pytest.raises(ValueError, match="Process grid"):
        stencil_distribution(d, 4)
    coefficients = dict(platform="sdumont", ranks=2, nodes=1, ranks_per_node=2, precision="fp64",
                        compute_backend="cuda", communication_backend="mpi", memory_mode="explicit",
                        source="Synthetic test fixture", sustained_gpu_flops_s=1000,
                        gpu_memory_bandwidth_bytes_s=1000, communication_bandwidth_bytes_s=128,
                        communication_latency_s=0.25)
    d.coefficients = (Coefficients(**dict(coefficients, precision="fp32")),)
    assert not advise(d, ["sdumont"]).recommendations
    d.coefficients = (Coefficients(**coefficients),)
    recommendation = advise(d, ["sdumont"]).recommendations[0]
    assert recommendation["provenance"] == "ANALYTICAL"
    assert recommendation["seconds"] == pytest.approx(2 * (25.6 + 4.25))


def test_ingestion_keeps_provenance_and_synthetic_rows_out_of_measured_counts():
    data = load_results(ROOT / "experiments")
    result = coverage(data).query("Workload == 'Dense Linear Algebra'").set_index("ID")
    assert result.loc["sdumont", "Measured records"] > 0
    assert result.loc["jupiter", "Measured records"] == 0
    rows = observations(data, "jupiter")
    assert {"source_sha256", "software_environment", "git_commit", "timing_scope"}.issubset(rows.columns)
    assert set(rows["provenance"]) == {"UNVERIFIED"}
    from dashboard.tests.test_analytics import as_frame, benchmark_record
    synthetic = as_frame(benchmark_record(), "synthetic/benchmark.json")
    assert synthetic.iloc[0]["provenance"] == "SYNTHETIC"
    assert coverage(synthetic)["Measured records"].sum() == 0


def test_phase_model_and_profile_import():
    coeff = Coefficients(platform="sdumont", ranks=1, ranks_per_node=1, precision="fp64",
                         compute_backend="cuda", communication_backend="mpi", memory_mode="explicit",
                         source="Test coefficients", sustained_gpu_flops_s=10, gpu_memory_bandwidth_bytes_s=10)
    phase = Phase(name="Interior", flops=20, memory_traffic_bytes=10, communication_bytes=0,
                  messages=0, synchronization_s=0, io_bytes=0)
    phases = (phase, phase.model_copy(update={"name": "Boundary", "depends_on": ("Interior",)}))
    breakdown, bound = phase_costs(phases, coeff, overlap=0, imbalance=1)
    assert breakdown["Compute and memory"] == bound == 4
    values = profile_features(b"Time (%),Name\n90,GEMM\n10,copy\n", "synthetic-gpukernsum.csv")
    feature = values["Reported GPU kernel shares (%)"]
    assert feature.provenance == "SYNTHETIC"
    assert "SHA-256" in feature.source


def test_profile_uses_actual_report_metadata():
    path = next((ROOT / "experiments/SDUMONT-V100/raw/campaign-20261210").rglob("benchmark.json"))
    features = profile_features(path.read_bytes(), path.name)
    feature = features["Imported benchmark context"]
    assert feature.provenance == "USER_PROVIDED"
    assert feature.value
    assert all(row["platform"] == "sdumont" for row in feature.value)


def test_feedback_reaudits_and_preserves_original_bytes(tmp_path):
    model, files = _validation_fixture(tmp_path)
    raw = [(source.name, source.read_bytes()) for source in files]
    report = predict(PredictionRequest(platform="sdumont", size=2048, ranks=(1,), decomposition="1d",
                                       calibration=str(model)))
    audit = review_reports(report, raw)
    assert len(audit["pairs"]) == 2 and len(audit["rejected"]) == 1
    assert "disjoint" in audit["rejected"][0]["reason"]
    d = template("Distributed Dense GEMM")
    d.problem.n = 2048
    db = HistoryStore(tmp_path / "advisor.sqlite3")
    identifier = save_feedback(d, report, raw, {"ranks": 1, "strategy": "MMM"}, store=db)
    entries = feedback_records(db)
    assert entries[0]["id"] == identifier
    assert {Path(name).read_bytes() for name in entries[0]["result_locations"]} == {x[1] for x in raw[:2]}
    assert entries[0]["configuration"]["fingerprint"]["schema_version"] == "1.0"


def test_advisor_streamlit_flow():
    app = AppTest.from_string("""
from dashboard.services.results import load_profiles, load_results
from dashboard.views.application_advisor import render
render("sdumont", load_profiles(), load_results("experiments"))
""").run(timeout=30)
    assert not app.exception
    next(w for w in app.button if w.label == "Use application template").click().run(timeout=30)
    next(w for w in app.checkbox if w.label.startswith("Allow a conditional")).check()
    next(w for w in app.button if w.label == "Analyze application").click().run(timeout=30)
    assert not app.exception
    assert app.session_state["application_advisor_run"][1].recommendations
    view = next(widget for widget in app.button_group if widget.key == "application_advisor_section")
    view.set_value("Workload Fingerprints").run(timeout=30)
    assert len(app.dataframe) == 1 and not app.exception
    view = next(widget for widget in app.button_group if widget.key == "application_advisor_section")
    view.set_value("HPC Knowledge Base").run(timeout=30)
    assert len(app.dataframe) >= 3 and not app.exception
    view = next(widget for widget in app.button_group if widget.key == "application_advisor_section")
    view.set_value("SCALE Demo").run(timeout=30)
    assert not app.exception
    for scenario in ("Memory-aware optimization", "New scientific application", "Application validation"):
        next(w for w in app.selectbox if w.label == "SCALE demonstration scenario").select(scenario).run(timeout=30)
        assert not app.exception
