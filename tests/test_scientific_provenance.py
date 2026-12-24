"""Artifacts used here are isolated fixtures or original archive files, read only."""
import hashlib
import json
from pathlib import Path

import pytest

from configuration.provenance import audit_row, evidence_index, CONFIRMED_CAMPAIGN_DIGESTS


def fixture_report(platform="sdumont", mean=1.1234564, validated=True):
    return {
        "run_id": "fixture", "environment": {"user": {"platform": platform}},
        "measurement": "original MPI_Wtime", "command_args": {
            "size": 1024, "ranks": 4, "decomposition": "1d", "compute_backend": "cublas",
            "memory": "explicit", "repeats": 1, "warmup": 1,
        },
        "results": [{"size": 1024, "ranks": 4, "library": "MMM", "decomposition": "1d",
                     "compute_backend": "cublas", "memory": "explicit", "effective_memory": "explicit",
                     "communication_backend": "MPI-SYNC", "seconds_semantics": "mean_seconds_per_multiplication",
                     "mean_s": mean, "median_s": mean, "validated": validated, "samples_s": [mean],
                     "runs": [{"seconds": mean, "validated": validated}]}],
    }


def fixture_row(**extra):
    return {"GPUs": 4, "MPI ranks": 4, "Decomposition": "1D", "N": 1024,
            "Code": "MMM", "Backend": "MPI-SYNC", "Time (s)": 1.123456,
            "Status": "PASS", **extra}


def test_same_platform_and_validated_sample_required(tmp_path):
    root = tmp_path / "experiments"
    path = root / "SDUMONT-V100" / "campaign-fixture" / "benchmark.json"
    path.parent.mkdir(parents=True)
    digest = next(iter(CONFIRMED_CAMPAIGN_DIGESTS))
    for report in (fixture_report("jupiter"), fixture_report(validated=False), fixture_report(mean=1.2)):
        path.write_text(json.dumps(report))
        assert audit_row(fixture_row(), evidence_index(root, "sdumont"), digest)["provenance"] == "UNVERIFIED"
    path.write_text(json.dumps(fixture_report()))
    matches = audit_row(fixture_row(), evidence_index(root, "sdumont"), digest)
    assert matches["provenance"] == "MEASURED"
    assert matches["evidence_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert matches["samples_s"] == [1.1234564]
    assert audit_row(fixture_row(**{"MPI ranks": 8}), evidence_index(root, "sdumont"), digest)["provenance"] == "UNVERIFIED"
    assert audit_row(fixture_row(), evidence_index(root, "sdumont"), "unknown digest")["provenance"] == "UNVERIFIED"
    path.unlink()
    missing = audit_row(fixture_row(), evidence_index(root, "sdumont"), digest)
    assert missing["provenance"] == "UNVERIFIED"
    assert "evidence_source" not in missing


def test_explicit_synthetic_classification_requires_declaration():
    digest = next(iter(CONFIRMED_CAMPAIGN_DIGESTS))
    assert audit_row(fixture_row(Provenance="SYNTHETIC"), {}, digest)["provenance"] == "SYNTHETIC"
    assert audit_row(fixture_row(), {}, digest)["provenance"] == "UNVERIFIED"
    assert audit_row(fixture_row(**{"Time (s)": None}), {}, digest)["provenance"] == "UNAVAILABLE"


def test_original_experiment_hashes_remain_intact(checkout_tracked_files):
    root = Path(__file__).resolve().parents[1]
    manifest = root / "docs/scientific_integrity/original_results.sha256"
    assert manifest.is_file()
    missing = []
    verified = 0
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        path = root / name
        # A verified distribution package may intentionally omit selected raw
        # artifacts. A Git checkout must contain every versioned original file.
        if not path.exists() and (root / "PACKAGE_MANIFEST.sha256").is_file():
            continue
        if not path.exists() and checkout_tracked_files is not None and name not in checkout_tracked_files:
            missing.append(name)
            continue
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, name
        verified += 1
    if missing:
        assert verified > 0
        pytest.skip(f"Verified {verified} original files; {len(missing)} archival files are not in the Git checkout")
