from __future__ import annotations

import hashlib
import io
import json

from openpyxl import load_workbook
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.services.results import (
    STRATEGY_COLORS, combine_results, csv_export, excel_export, filter_results, load_profiles,
    load_results, load_upload, scaling_metrics, usable_results, validation_metrics,
)
from dashboard.views.analytics import winners


def benchmark_record(*, ranks=4, size=1024, label="strong", environment="env-a", library="MMM", seconds=2):
    return {
        "schema_version": 2,
        "timestamp_utc": "2026-01-01T01:30:00Z",
        "measurement": "original MPI_Wtime",
        "run_id": f"run-{library}-{ranks}",
        "label": label,
        "environment": {
            "id": environment,
            "platform": "Linux-x86_64",
            "allocation": {"SLURM_NNODES": "1"},
            "user": {"cluster": "Santos Dumont"},
        },
        "command_args": {
            "size": size, "ranks": ranks, "decomposition": "2d",
            "libraries": [library], "compute_backend": "cuda", "memory": "explicit",
            "summa_bk": 256, "inner_loops": 1,
        },
        "results": [
            {
                "library": library, "validated": True, "mean_s": seconds,
                "effective_memory": "explicit", "seconds_semantics": "mean_seconds_per_multiplication",
                "execution_path": "distributed", "samples_s": [seconds * .95, seconds * 1.05],
                "ci95_low_s": seconds * .95, "ci95_high_s": seconds * 1.05,
            }
        ],
    }


def as_frame(record, name="benchmark.json"):
    return load_upload(json.dumps(record).encode(), name)


def test_benchmark_json_preserves_measurements_and_outcomes(tmp_path):
    doc = benchmark_record()
    doc["command_args"]["libraries"].extend(["WWW", "NNN", "XXX"])
    doc["skipped"] = [{"library": "WWW", "failure_reason": "capacity estimate"}]
    doc["failures"] = [{"library": "NNN", "error": "launch failed"}]
    file = tmp_path / "benchmark.json"
    original = json.dumps(doc).encode()
    file.write_bytes(original)
    (tmp_path / "benchmark.csv").write_text("mean_s,validated\n999,true\n")
    (tmp_path / "outcomes.csv").write_text("library,failure_category\nNNN,FAIL\n")
    data = load_results(tmp_path)
    assert file.read_bytes() == original
    assert data["source_sha256"].nunique() == 1
    assert data.iloc[0]["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert data["status"].tolist() == ["COMPLETE", "FAILED", "SKIPPED", "INCOMPLETE"]
    assert data["platform"].tolist() == ["sdumont"] * 4
    assert data["grid"].tolist() == ["2 × 2"] * 4
    assert data["mean_s"].iloc[0] == 2
    assert data["gflops"].iloc[0] == pytest.approx(2 * 1024**3 / 2e9)
    assert filter_results(data, {"ranks": [4], "status": ["SKIPPED"]})["library"].tolist() == ["WWW"]
    assert len(combine_results(data, data)) == 4


@pytest.mark.parametrize(("hostname", "nodes", "declared", "expected"), [
    ("sdumont8046", "sdumont8046", None, "sdumont"),
    ("sdumont8046", "sdumont[8046,8051,8054-8055]", None, "sdumont"),
    ("sdumont8046", "compute8046", None, None),
    ("compute8046", "sdumont8046", None, None),
    ("sdumont8046", None, None, None),
    ("sdumont8046", "sdumont8046", "JURECA", "jureca"),
])
def test_benchmark_platform_uses_recorded_sdumont_node_and_allocation(hostname, nodes, declared, expected):
    report = benchmark_record()
    environment = report["environment"]
    environment.pop("user")
    environment.update(hostname=hostname)
    environment["allocation"]["SLURM_JOB_NODELIST"] = nodes
    if declared:
        report.update(platform="Linux-x86_64", hpc_platform=declared)
    assert as_frame(report).iloc[0]["platform"] == expected


def test_xlsx_and_csv_interchange_and_explicit_classification():
    data = as_frame(benchmark_record())
    csv_loaded = load_upload(csv_export(data), "export.csv")
    excel_loaded = load_upload(excel_export(data), "export.xlsx")
    for imported in (csv_loaded, excel_loaded):
        assert imported.iloc[0]["samples_s"] == [1.9, 2.1]
        assert imported.iloc[0]["platform"] == "sdumont"
        assert imported.iloc[0]["provenance"] == "MEASURED"
        assert len(usable_results(imported, measured_only=True)) == 1
    unknown = load_upload(b"size,ranks,mean_s\n1024,4,2\n", "measurements.csv")
    assert unknown.iloc[0]["provenance"] == "UNAVAILABLE"
    assert usable_results(unknown).empty
    synthetic = as_frame(benchmark_record(), "synthetic/benchmark.json")
    assert synthetic.iloc[0]["provenance"] == "SYNTHETIC"
    assert usable_results(synthetic, measured_only=True).empty
    with pytest.raises(ValueError, match="broken.xlsx"):
        load_upload(b"not a workbook", "broken.xlsx")


def test_excel_export_preserves_numeric_benchmark_speedup():
    doc = benchmark_record(library="NNN")
    doc["results"][0].update(baseline_backend="MMM", baseline_time_s=5, global_speedup=2.5,
                             semantic_speedup=None, baseline_compatible=False, global_rank=1, semantic_rank=1)
    workbook = load_workbook(io.BytesIO(excel_export(as_frame(doc))))
    header, cells = workbook.active[1], workbook.active[2]
    row = {field.value: cell for field, cell in zip(header, cells)}
    assert row["global_speedup"].data_type == "n"
    assert row["global_speedup"].value == 2.5
    assert row["global_speedup"].number_format == '0.00"x"'
    assert row["semantic_speedup"].value is None
    assert row["baseline_compatible"].value is False


def test_strong_and_weak_scaling_require_compatible_evidence():
    one = as_frame(benchmark_record(ranks=1, seconds=4))
    four = as_frame(benchmark_record(ranks=4, seconds=1.25))
    curves = scaling_metrics(combine_results(one, four), "strong")
    assert curves["speedup"].tolist() == [1, 3.2]
    assert curves["efficiency_pct"].tolist() == [100, 80]
    assert curves["gpu_seconds"].tolist() == [4, 5]
    no_match = as_frame(benchmark_record(ranks=4, seconds=1.25, environment="env-b"))
    assert scaling_metrics(combine_results(one, no_match), "strong").empty
    assert scaling_metrics(four, "strong").empty
    weak_one = as_frame(benchmark_record(ranks=1, size=1024, seconds=4, label="weak:study"))
    weak_eight = as_frame(benchmark_record(ranks=8, size=2048, seconds=5, label="weak:study"))
    weak = scaling_metrics(combine_results(weak_one, weak_eight), "weak")
    assert weak["efficiency_pct"].tolist() == [100, 80]
    assert weak["work_per_gpu"].nunique() == 1
    misaligned = as_frame(benchmark_record(ranks=8, size=1280, seconds=5, label="weak:study"))
    assert scaling_metrics(combine_results(weak_one, misaligned), "weak").empty


def test_winner_excludes_incompatible_and_synthetic_results():
    first = as_frame(benchmark_record(library="MMM", seconds=10))
    competitor = as_frame(benchmark_record(library="CCC", seconds=5))
    assert winners(combine_results(first, competitor))["library"].tolist() == ["CCC"]
    assert winners(combine_results(first, as_frame(
        benchmark_record(library="CCC", seconds=1), "synthetic/benchmark.json"
    ))).empty
    assert winners(combine_results(first, as_frame(
        benchmark_record(library="CCC", seconds=1, environment="env-b")
    ))).empty


def test_archive_validation_requires_independent_report():
    evidence = [
        {"median_s": 2, "predicted_s": 1, "source_sha256s": ["obs1"], "calibration_sha256": "cal",
         "prediction_sha256": "pred"},
        {"median_s": 4, "predicted_s": 5, "source_sha256s": ["obs2"], "calibration_sha256": "cal",
         "prediction_sha256": "pred"},
    ]
    matched = as_frame(evidence, "historical-matched-predictions.json")
    assert validation_metrics(matched) == {"MAE (s)": 1, "RMSE (s)": 1, "MAPE (%)": 37.5, "MdAPE (%)": 37.5}
    assert validation_metrics(as_frame(evidence, "unmatched.json")) == {}
    assert validation_metrics(matched.iloc[:1]) == {}


def test_matched_report_does_not_duplicate_its_loaded_benchmark():
    native = as_frame(benchmark_record())
    matched = as_frame([{
        "median_s": 2, "predicted_s": 1, "source_sha256s": [native.iloc[0]["source_sha256"]],
        "calibration_sha256": "cal", "prediction_sha256": "pred",
    }], "historical-matched-predictions.json")
    loaded = combine_results(native, matched)
    assert usable_results(loaded)["record_type"].tolist() == ["benchmark"]
    assert len(usable_results(loaded, include_evidence=True)) == 2
    assert len(usable_results(matched)) == 1


def test_scaling_campaign_compares_allocations_with_matching_runtime():
    def recorded(ranks, environment, runtime):
        doc = benchmark_record(ranks=ranks, environment=environment)
        doc["environment"].update(
            gpu_inventory=[{"name": "V100", "driver_version": "1", "memory_mib": "32768"}],
            binaries={"mm_2d": "same-binary"},
            runtime=runtime,
        )
        doc["environment"]["user"]["scaling_campaign"] = "test-scaling"
        return as_frame(doc)

    first = recorded(1, "one-allocation", {"UCX_TLS": "all"})
    second = recorded(4, "another-allocation", {"UCX_TLS": "all"})
    curve = scaling_metrics(combine_results(first, second), "strong")
    assert curve["ranks"].tolist() == [1, 4]
    assert curve["environment_id"].tolist() == ["one-allocation", "another-allocation"]
    changed = recorded(4, "different-runtime", {"UCX_TLS": "^cma"})
    assert scaling_metrics(combine_results(first, changed), "strong").empty


def test_native_prediction_and_preflight_preserve_distinct_evidence():
    prediction = as_frame({
        "size": 1024, "status": "VALIDATED", "measured": True,
        "ranking": [
            {"library": "MMM", "ranks": 4, "predicted_s": 2, "predicted_gflops": 1.07,
             "predicted_gpu_seconds": 8, "extrapolated": True},
        ],
    }, "autotuning_prediction.json")
    assert prediction.iloc[0]["provenance"] == "EXTRAPOLATED"
    assert prediction.iloc[0]["gpu_seconds"] == 8
    assert prediction.iloc[0]["gflops"] == 1.07
    assert usable_results(prediction, measured_only=True).empty
    doc = benchmark_record()
    doc["results"] = []
    doc["offline_memory_estimates"] = [{"library": "MMM", "estimate": {
        "estimated_peak_memory_bytes": 2**30, "memory_capacity_class": "UNKNOWN", "decision": "proceed",
    }}]
    estimate = as_frame(doc).iloc[0]
    assert estimate["estimated_peak_memory_bytes"] == 2**30
    assert estimate["memory_capacity_class"] == "UNKNOWN"
    assert estimate["memory_decision"] == "proceed"
    assert estimate["status"] == "INCOMPLETE"


def test_profiles_validation_and_strategy_mapping(tmp_path):
    assert {profile.name for profile in load_profiles().values()} == {"SDumont", "JURECA", "JUPITER"}
    assert set(STRATEGY_COLORS) == {"MMM", "YYY", "CCC", "XXX", "NNN", "WWW", "SSS"}
    (tmp_path / "invalid.json").write_text('{"id":"INVALID!"}')
    with pytest.raises(ValueError, match="invalid.json"):
        load_profiles(tmp_path)


def test_performance_apptest_with_uploaded_fixture():
    app = AppTest.from_string(
        """
import json
import streamlit as st
from dashboard.services.results import load_upload
from dashboard.views.analytics import performance
payload = [{"size": 128, "ranks": 4, "library": "MMM", "mean_s": 2, "provenance": "SYNTHETIC"}]
performance(st, load_upload(json.dumps(payload).encode(), "synthetic.json"))
"""
    ).run(timeout=20)
    assert not app.exception
    assert app.header[0].value == "Performance Analytics"
    assert app.dataframe[0].value.iloc[0]["provenance"] == "SYNTHETIC"


def test_supplied_campaigns_join_evidence_without_importing_companion_rows():
    from openpyxl import load_workbook
    from dashboard.services.results import ROOT, csv_export, load_results

    root = ROOT / "experiments"
    data = load_results(sorted(root.glob("*/*results.xlsx")))
    assert len(data) == 672
    assert data.groupby(["platform", "provenance"]).size().to_dict() == {
        ("jupiter", "UNVERIFIED"): 224,
        ("jureca", "UNVERIFIED"): 224,
        ("sdumont", "MEASURED"): 219,
        ("sdumont", "UNVERIFIED"): 5,
    }
    assert data["status"].eq("COMPLETE").all()
    assert data["source"].str.endswith(".xlsx").all()
    assert not data["source"].str.contains("reciclage").any()
    assert not data["source_sheet"].eq("Audit").any()
    assert data.groupby("platform")["source_row"].min().eq(2).all()
    assert data.groupby("platform")["source_row"].max().eq(225).all()
    assert len(data["source_sha256"].unique()) == 3
    assert set(data["ranks"]) == {1, 4, 8, 16}
    assert set(data["decomposition"]) == {"1d", "2d"}
    assert set(data["size"]) == {4096, 8192, 16384, 32768}
    assert set(data["library"]) == set(STRATEGY_COLORS)
    assert filter_results(data, {"compute_backend": ["cublas"], "memory": ["explicit"]}).shape[0] == 224
    assert filter_results(data, {"compute_backend": ["cuda"]}).empty
    assert filter_results(data, {"memory": ["managed", "unified"]}).empty
    assert data.loc[data["platform"].eq("sdumont"), "configuration_source"].str.contains("Operator-confirmed").all()
    assert data.loc[data["platform"].ne("sdumont"), "configuration_source"].isna().all()
    assert data["environment_basis"].eq("file-only").all()
    subset = filter_results(data, {"ranks": [4, 8], "decomposition": ["2d"], "library": ["CCC"]})
    assert len(subset) == 24
    assert set(subset["communication_backend"]) == {"CUDA-AWARE-SYNC"}
    assert subset["time_s"].gt(0).all()
    measured = usable_results(data, measured_only=True)
    assert len(measured) == 219
    assert len(usable_results(data)) == 219
    assert measured["verification_status"].eq("VERIFIED").all()
    assert measured["samples_s"].map(len).eq(1).all()
    assert measured["warmups"].eq(1).all() and measured["repeats"].eq(1).all()
    assert measured["warmup_mode"].eq("external").all()
    from pathlib import Path
    for row in measured.itertuples():
        contents = Path(row.evidence_source).read_bytes()
        assert hashlib.sha256(contents).hexdigest() == row.evidence_sha256
        raw = json.loads(contents)["results"][int(row.evidence_row) - 1]
        assert raw["library"] == row.library
        assert raw["validated"] is True
        assert raw["ranks"] == row.ranks
        assert raw["size"] == row.size
        assert raw["compute_backend"] == row.compute_backend
        assert raw["effective_memory"] == row.effective_memory
        assert abs(raw["mean_s"] - row.time_s) <= 0.50000001e-6
    missing = data[(data["platform"] == "sdumont") & (data["provenance"] == "UNVERIFIED")]
    assert set(zip(missing["ranks"], missing["size"], missing["library"])) == {
        (1, 32768, "SSS"), (1, 32768, "WWW"), (4, 32768, "WWW"),
        (8, 32768, "WWW"), (16, 32768, "WWW"),
    }
    assert scaling_metrics(data, "strong").empty
    assert scaling_metrics(data, "strong", allow_campaign=True)["provenance"].eq("MEASURED").all()
    assert b"source_sheet" in csv_export(data)
    for source, rows in data.groupby("source"):
        workbook = load_workbook(source, read_only=True, data_only=True)
        sheet = workbook[rows["source_sheet"].iloc[0]]
        original = dict(enumerate(sheet.values, 1))
        for row in rows.itertuples():
            assert (
                row.ranks, row.decomposition.upper(), row.size, row.library,
                row.communication_backend, row.time_s, row.gflops, row.reported_speedup,
            ) == original[row.source_row][:8]
        workbook.close()


def test_campaign_archival_apptest_includes_both_presentations():
    app = AppTest.from_string(
        """
import streamlit as st
from dashboard.services.results import ROOT, load_results
from dashboard.views.analytics import performance
campaigns = load_results(sorted((ROOT / "experiments").glob("*/*results.xlsx")))
performance(st, campaigns)
"""
    ).run(timeout=25)
    assert not app.exception
    assert app.selectbox[0].value == "Archived Workbook Charts"
    assert len(app.dataframe[0].value) == 672
    assert len(app.get("plotly_chart")) == 1
    app.radio(key="workbook-presentation").set_value("Experimental simulation").run(timeout=25)
    assert not app.exception
    assert any("Experimental simulation" in info.value for info in app.info)
    assert len(app.dataframe[0].value) == 672
    assert set(app.dataframe[0].value["provenance"]) == {"MEASURED", "UNVERIFIED"}
    app.selectbox(key="workbook-metric").set_value("reported_speedup").run(timeout=25)
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1
    app.multiselect(key="performance-ranks").set_value([4, 8]).run(timeout=25)
    assert not app.exception
    assert len(app.dataframe[0].value) == 336


def test_performance_defaults_to_native_timing_when_benchmark_is_available(tmp_path):
    benchmark = tmp_path / "benchmark.json"
    benchmark.write_text(json.dumps(benchmark_record(size=4096)))
    app = AppTest.from_string(f"""
import streamlit as st
from dashboard.services.results import ROOT, combine_results, load_results
from dashboard.views.analytics import performance
campaigns = load_results(sorted((ROOT / "experiments").glob("*/*results.xlsx")))
performance(st, combine_results(campaigns, load_results({str(benchmark)!r})))
""").run(timeout=25)
    assert not app.exception
    chart = app.selectbox[0]
    assert chart.value == "Matrix Size vs. Execution Time"
    chart.select("Archived Workbook Charts").run(timeout=25)
    assert not app.exception
    assert len(app.get("plotly_chart")) == 1
    app.multiselect(key="performance-size").set_value([4096]).run(timeout=25)
    assert not app.exception
    assert app.selectbox[0].value == "GPU Count vs. Execution Time"


def test_campaign_operator_confirmation_does_not_apply_to_arbitrary_workbook():
    import io
    from openpyxl import Workbook

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.title = "JUPITER"
    worksheet.append(["GPUs", "Decomposition", "N", "Code", "Backend", "Time (s)", "GFLOP/s",
                      "Speedup", "Status", "MPI ranks"])
    worksheet.append([1, "2D", 4096, "MMM", "MPI-SYNC", 123, 1, 1, "PASS", 1])
    buffer = io.BytesIO()
    workbook.save(buffer)
    imported = load_upload(buffer.getvalue(), "MGXBench_JUPITER_results.xlsx")
    assert imported["compute_backend"].isna().all()
    assert imported["memory"].isna().all()
    assert imported["provenance"].eq("UNVERIFIED").all()
    assert usable_results(imported).empty


def test_winner_respects_input_output_contract_and_precision():
    def record(library, seconds, precision="FP64"):
        doc = benchmark_record(library=library, seconds=seconds)
        doc["command_args"]["decomposition"] = "1d"
        doc["results"][0]["precision"] = precision
        return as_frame(doc)

    root = record("MMM", 10)
    peer = record("CCC", 5)
    replicated = record("NNN", 1)
    distributed = record("SSS", 0.5)
    different_precision = record("XXX", 0.25, "FP32")
    frame = combine_results(root, peer, replicated, distributed, different_precision)
    assert frame["output_distribution"].tolist() == ["root", "root", "replicated", "distributed", "root"]
    assert winners(frame)["library"].tolist() == ["CCC"]
    assert filter_results(frame, {"output_distribution": ["distributed"]})["library"].tolist() == ["SSS"]
