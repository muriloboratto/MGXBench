"""Synthetic fixtures exercise Studio provenance without claiming HPC results."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from autotuning.predictive import SIGNATURE_SCHEMA
from studio.knowledge import (
    PredictionRequest, measurement_rows, pareto_rows, prediction_validation, recommend_similar,
)


@pytest.fixture
def measured_record(tmp_path):
    """Mimic the scheduler-validated record shape using synthetic test data."""
    configuration = {
        "size": 8192, "ranks": 4, "library": "NNN", "decomposition": "2d", "grid_rows": 2,
        "grid_cols": 2, "summa_bk": 256, "compute_backend": "cublas", "memory": "explicit",
    }
    report = {
        "schema_version": 2, "run_id": "fixture-run", "timestamp_utc": "2026-01-01T00:00:02+00:00",
        "command_args": {**configuration, "warmup": 2, "repeats": 10, "memory_preflight": "strict"},
        "results": [{
            **configuration, "precision": "FP64", "operation": "C=AB", "validated": True,
            "seconds_semantics": "mean_seconds_per_multiplication", "median_s": 2.0, "mean_s": 4.0,
            "execution_path": "distributed", "output_distribution": "distributed",
        }],
        "environment": {"gpu_inventory": [{"name": "Tesla V100-SXM2-32GB", "uuid": "GPU-fixture"}],
                        "allocation": {"SLURM_NNODES": "1"}, "gpu_topology": "fixture topology"},
        "memory_preflight": [{"library": "NNN", "decision": "proceed"}, {"library": "MMM", "decision": "skip"}],
    }
    path = tmp_path / "benchmark.json"
    path.write_text(json.dumps(report))
    return {
        "id": "fixture-experiment", "platform": "sdumont", "job_id": "100",
        "timestamp": "2026-01-01T00:00:01+00:00", "remote_git_commit": "abc", "measured": report,
        "measurement_validated": True, "result_locations": [str(path.parent)],
        "energy": {"window": "job collector", "gpu_energy_j": 10.0, "data_origin": "MEASURED"},
    }


def test_measurement_index_preserves_source_and_scope(measured_record, tmp_path):
    points = measurement_rows([measured_record, measured_record])
    assert len(points) == 1
    point = points[0]
    assert point["source_sha256"] == hashlib.sha256((tmp_path / "benchmark.json").read_bytes()).hexdigest()
    assert point["data_origin"] == "MEASURED"
    assert point["ranks"] == 4 and point["nodes"] == 1
    assert point["gpu_seconds"] == 8.0
    assert point["job_energy"]["window"] == "job collector"
    assert point.get("gpu_energy_j") is None
    assert point["memory_preflight"]["reports"] == [{"library": "NNN", "decision": "proceed"}]
    assert point["git_commit"] == "abc"
    measured_record["measured"]["provenance"] = "SYNTHETIC"
    assert measurement_rows([measured_record]) == []


def test_recommendation_find_exact_and_do_not_extend_calibration_from_one_run(measured_record):
    matched = recommend_similar(PredictionRequest("SDumont", 8192, gpu_model="V100"), [measured_record])
    assert matched["status"] == "EXACT_MATCH"
    assert matched["best_measured"]["library"] == "NNN"
    assert matched["forecast"] is None
    unsupported = recommend_similar(PredictionRequest("SDumont", 16384, gpu_model="V100"), [measured_record])
    assert unsupported["status"] == "INSUFFICIENT_EVIDENCE"
    assert unsupported["related_measurements"][0]["size"] == 8192


def test_archived_2d_model_supports_an_in_range_prediction():
    request = PredictionRequest("sdumont", 2800, ranks=(4,), gpu_model="V100")
    result = recommend_similar(request)
    assert result["status"] == "SIMILAR_WORKLOAD"
    best = result["forecast"]["best"]
    assert best["data_origin"] == "PREDICTED"
    assert best["ranks"] == 4
    assert best["memory_preflight_estimate"]["runtime_revalidation_required"]
    assert best["calibration_evidence"]["sha256"]
    assert len(best["calibration_evidence"]["measurements"]) >= 2
    assert any("uncertainty" in limitation.lower() for limitation in result["limitations"])


def test_calibration_cohort_keeps_distinct_measurement_protocols_separate(tmp_path):
    path = Path(__file__).resolve().parents[1] / "autotuning/models/sdumont/v100/4gpus/2d-explicit.json"
    fixture = json.loads(path.read_text())
    for warmup in (1, 2):
        fixture["signature"]["measurement_protocol"] = {"warmup": warmup}
        (tmp_path / f"calibration-{warmup}.json").write_text(json.dumps(fixture))
    request = PredictionRequest("sdumont", 2800, calibration=str(tmp_path), gpu_model="V100")
    unscoped = recommend_similar(request)
    assert unscoped["status"] == "INSUFFICIENT_EVIDENCE" and unscoped["forecast"] is None
    cohorts = unscoped["calibration_options"]
    assert {scope["measurement_protocol"]["warmup"] for scope in cohorts} == {1, 2}
    chosen = next(scope for scope in cohorts if scope["measurement_protocol"]["warmup"] == 2)
    forecast = recommend_similar(request, calibration_cohort=chosen["id"])["forecast"]
    assert forecast["calibration_scope"] == chosen
    assert all(row["measurement_protocol"] == {"warmup": 2} for row in forecast["ranking"])
    assert [source["path"] for source in forecast["calibration_inputs"]] == [str(tmp_path / "calibration-2.json")]


def test_pareto_classification_and_protocol_isolation(measured_record):
    point = measurement_rows([measured_record])[0]
    rows = [
        dict(point, seconds=1.0, gpu_seconds=8.0, library="MMM"),
        dict(point, seconds=1.2, gpu_seconds=4.8, library="NNN"),
        dict(point, seconds=3.0, gpu_seconds=3.0, library="YYY"),
        dict(point, seconds=2.0, gpu_seconds=8.0, library="XXX"),
        dict(point, seconds=0.1, gpu_seconds=0.2, library="CCC", data_origin="PREDICTED"),
        dict(point, seconds=0.2, gpu_seconds=0.8, library="WWW",
             protocol=dict(point["protocol"], repeats=5)),
    ]
    ranked = {row["library"]: row for row in pareto_rows(rows)}
    assert ranked["MMM"]["classification"] == "Time-optimal"
    assert ranked["NNN"]["classification"] == "Pareto balanced"
    assert ranked["YYY"]["classification"] == "Resource-optimal"
    assert ranked["XXX"]["classification"] == "Dominated"
    assert ranked["CCC"]["comparison_cohort"] != ranked["MMM"]["comparison_cohort"]
    assert ranked["WWW"]["comparison_cohort"] != ranked["MMM"]["comparison_cohort"]


def test_independent_validation_uses_frozen_median_forecast(measured_record):
    signature = {"schema_version": SIGNATURE_SCHEMA, "id": "fixture-signed"}
    measured_record["measurement_signature"] = signature
    point = measurement_rows([measured_record])[0]
    evidence = {"signature": signature, "measurements": [
        {"allocation_id": "90", "source_sha256": "training-fixture-hash"},
    ]}
    recommendation = {"forecast": {
        "timestamp_utc": "2026-01-01T00:00:00+00:00",
        "best": {**point, "seconds": 1.5, "gpu_seconds": 6.0, "calibration_evidence": evidence},
    }}
    comparison = prediction_validation(recommendation, measured_record)
    assert comparison["status"] == "COMPARABLE"
    assert comparison["absolute_error_s"] == 0.5
    assert comparison["relative_error"] == pytest.approx(0.25)
    assert comparison["measured_gpu_seconds"] == 8.0
    reused = deepcopy(recommendation)
    reused["forecast"]["best"]["calibration_evidence"]["measurements"][0]["allocation_id"] = "100"
    assert prediction_validation(reused, measured_record)["status"] == "UNAVAILABLE"
    cross_candidate = deepcopy(recommendation)
    cross_candidate["forecast"]["calibration_inputs"] = [
        {"sources": evidence["measurements"]},
        {"sources": [{"allocation_id": "100", "source_sha256": "alternative-fixture-hash"}]},
    ]
    assert prediction_validation(cross_candidate, measured_record)["status"] == "UNAVAILABLE"
    late = deepcopy(recommendation)
    late["forecast"]["timestamp_utc"] = "2026-01-01T00:00:02+00:00"
    assert prediction_validation(late, measured_record)["status"] == "UNAVAILABLE"
