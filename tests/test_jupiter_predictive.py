"""Exercise JUPITER campaign contracts without fabricating cluster results."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autotuning import predictive
from slurm.jupiter import jupiter_predictive as campaign


def measurement(size, library, policy="off"):
    return {
        "command_args": {
            "decomposition": "1d", "size": size, "ranks": 4, "libraries": [library],
            "memory": "explicit", "compute_backend": "cublas", "warmup": 2, "repeats": 10,
            "warmup_mode": "external", "inner_loops": 1, "device_map": "local",
            "memory_preflight": policy, "label": "auto-calibration",
        },
        "offline_memory_estimates": [],
        "results": [{"library": library, "validated": True, "median_s": 1.0, "samples_s": [1.0] * 10}],
        "failures": [], "skipped": [],
    }


def test_calibrate_forwards_off_and_metadata(monkeypatch, tmp_path):
    env = tmp_path / "config.json"
    env.write_text('{"platform": "jupiter"}')
    monkeypatch.setenv("SLURM_JOB_ID", "10001")
    monkeypatch.setattr(predictive, "probe", lambda *_: "mock launcher version")
    monkeypatch.setattr(predictive, "fingerprint", lambda *_: {"schema_version": 2})
    commands = []

    def fake_benchmark(command, **_):
        commands.append(command)
        folder = Path(command[command.index("--output") + 1])
        size = int(command[command.index("--size") + 1])
        data = measurement(size, "MMM")
        campaign.write_json(folder / "runs" / str(size) / "benchmark.json", data)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(predictive.subprocess, "run", fake_benchmark)
    model = tmp_path / "model.json"
    options = SimpleNamespace(
        project_root=str(tmp_path), build_dir="build", decomposition="1d",
        ranks=4, sizes=(2048, 4096), grids=None, grid_rows=None, bks=[256], libraries=["MMM"],
        launcher="srun", launcher_args="--mpi=pspmix", warmup=2, repeats=10, warmup_mode="external",
        inner_loops=1, compute_backend="cublas", memory="explicit", model=str(model),
        output=str(tmp_path / "training"), memory_preflight="off", environment=env,
    )
    predictive.calibrate(options)
    assert len(commands) == 2
    for command in commands:
        assert command[command.index("--memory-preflight") + 1] == "off"
        assert command[command.index("--environment") + 1] == str(env)
    report = campaign.calibration_coverage(model, ranks=4, decomposition="1d")
    assert report["counts"] == {"measured": 2, "expected": 42}
    assert len(report["missing"]) == 40


def test_validation_inherits_metadata_and_keeps_off(monkeypatch, tmp_path):
    env = tmp_path / "config.json"
    env.write_text('{"platform": "jupiter"}')
    monkeypatch.setattr(predictive, "probe", lambda *_: "mock launcher version")
    commands = []

    def fake_benchmark(command, **_):
        commands.append(command)
        folder = Path(command[command.index("--output") + 1])
        data = measurement(32768, "MMM")
        data["command_args"]["label"] = "auto-validation"
        campaign.write_json(folder / "runs" / "holdout" / "benchmark.json", data)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(predictive.subprocess, "run", fake_benchmark)
    options = SimpleNamespace(
        build_dir="build", decomposition="1d", ranks=4, size=32768,
        launcher="srun", launcher_args="--mpi=pspmix", warmup=2, repeats=10, timeout=600,
        compute_backend="cublas", memory="explicit", output=str(tmp_path / "validation"),
        memory_preflight="off", environment=env, auto_feedback=False,
    )
    model = {"signature": {"measurement_protocol": predictive._measurement_protocol(options)}}
    best = {"library": "MMM", "compute_backend": "cublas", "memory": "explicit", "predicted_s": 0.9}
    report = {}
    assert predictive.validate_and_feedback(options, best, report, model, tmp_path / "model.json", tmp_path) == 0
    assert report["validation"]["matched_measurement_protocol"] is True
    assert commands[0][commands[0].index("--memory-preflight") + 1] == "off"
    assert commands[0][commands[0].index("--environment") + 1] == str(env)


def test_audit_rejects_bad_report_and_same_allocation(tmp_path, monkeypatch):
    path = tmp_path / "raw.json"
    campaign.write_json(path, measurement(32768, "MMM", policy="auto"))
    with pytest.raises(ValueError, match="Measurement protocol differs"):
        campaign.check_run(path, size=32768, library="MMM")

    model = {"candidates": [{"measurements": [{"allocation_id": "1000"}]}]}
    monkeypatch.setenv("SLURM_JOB_ID", "1000")
    with pytest.raises(ValueError, match="disjoint"):
        campaign.assert_disjoint(model)
    monkeypatch.setenv("SLURM_JOB_ID", "1001")
    campaign.assert_disjoint(model)
    with pytest.raises(ValueError, match="disjoint"):
        campaign.assert_disjoint(model, "1001")


def test_cli_reserves_native_memory_checks_and_experimental_placement(monkeypatch):
    monkeypatch.setenv("SLURM_JOB_ID", "1001")
    monkeypatch.setenv("SLURM_NNODES", "4")
    monkeypatch.setenv("SLURM_NTASKS", "16")
    campaign.check_allocation(16)
    with pytest.raises(ValueError, match=r"Expected 2 node"):
        campaign.check_allocation(8)
    assert "500" in campaign.OBJECTIVES["EXP-12"]
    assert "--energy-metrics" not in campaign.OBJECTIVES["EXP-12"]
    assert campaign.FEEDBACK_HOLDOUT not in (*campaign.SIZES, campaign.TARGET)
