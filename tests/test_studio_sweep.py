"""Synthetic sweep evidence and reviewed campaign tests."""

import json
import subprocess
from dataclasses import asdict, replace

import pytest

from studio.slurm import JobRequest, render_script
from studio.sweep import _objectives, analyze_sweep
from studio.live import event_files, event_identity, read_events


def _request():
    return JobRequest("sdumont", "sdumont-test", "/scratch/mgx", "gpu", "test",
                      2048, 4, 1, "2d", ("MMM", "NNN"), "cublas", "explicit",
                      repeats=2, live_monitoring=True, memory_preflight="strict",
                      sweep_sizes=(2048, 4096), sampling_interval=0.5)


def test_sweep_script_uses_one_allocation_and_runs_every_size():
    request = _request()
    script = render_script(request, "a" * 32)
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert script.count("#SBATCH --nodes=1") == 1
    assert script.count("--output /scratch/mgx/results/mgxbench-studio/" + "a" * 32 + "/cases/") == 2
    assert script.count("--libraries MMM NNN") == 2
    assert script.count("--memory-preflight strict") == 2
    assert "sleep 1.0" in script


@pytest.mark.parametrize("nodes", (2, 4))
def test_distributed_sweep_uses_four_ranks_and_one_gpu_sampler_per_node(tmp_path, nodes):
    request = replace(_request(), nodes=nodes, ranks=4 * nodes, grid_rows=nodes, grid_cols=4)
    script = render_script(request, "a" * 32)
    subprocess.run(["bash", "-n"], input=script, text=True, check=True)
    assert f"#SBATCH --nodes={nodes}" in script
    assert f"#SBATCH --ntasks={4 * nodes}" in script
    assert "#SBATCH --gpus-per-node=4" in script
    assert f"srun --overlap --exact --nodes={nodes} --ntasks={nodes} --ntasks-per-node=1" in script
    assert "--launcher-args '--map-by ppr:4:node'" in script
    streams = event_files(asdict(request))
    readiness = next(line for line in script.splitlines() if line.startswith("for i in {1..60}"))
    for index in range(nodes):
        assert streams[f"gpu-{index}"] == f"gpu-events-{index}.jsonl"
        assert f"/gpu-events-{index}.jsonl" in readiness
    trace = tmp_path / "trace.jsonl"
    emit = {"event_type": "gpu_telemetry", "metrics": {"power_w": 75}}
    _write_jsonl(trace, [{**emit, "node": "first"}], "gpu")
    first, _ = read_events(trace.read_bytes(), "gpu-0", "123", "sdumont")
    _write_jsonl(trace, [{**emit, "node": "second"}], "gpu")
    second, _ = read_events(trace.read_bytes(), "gpu-1", "123", "sdumont")
    assert first[0]["stream"] == second[0]["stream"] == "gpu"
    assert event_identity(first[0]) != event_identity(second[0])


def test_advice_combines_memory_modes_and_uses_gpu_seconds_for_pareto():
    points = [
        dict(strategy=code, status="MEASURED", median_s=seconds, gpu_energy_j=joules, effective_memory=memory)
        for code, seconds, joules, memory in (
            ("MMM", 1, 12, "explicit"), ("YYY", 10, 2, "explicit"),
            ("SSS", 3, 5, "symmetric-only"), ("NNN", 4, 10, "explicit"),
        )
    ]
    result = _objectives(points, 4)
    assert result["effective_memory"] == "explicit" and result["measured_strategies"] == 4
    assert result["time_optimal"]["strategy"] == "MMM"
    assert result["energy_optimal"]["strategy"] == "YYY"
    assert result["pareto_balanced"]["strategy"] == "MMM"
    assert result["frontier"][0]["gpu_seconds"] == 4
    assert result["recommended"]["strategy"] == "SSS"
    assert result["recommended"]["effective_memory"] == "symmetric-only"
    points[2]["gpu_energy_j"] = None
    result = _objectives(points, 4)
    assert result["energy_optimal"] is None and result["recommended"] is None
    assert result["pareto_balanced"]["strategy"] == "MMM"


def _write_jsonl(path, rows, stream):
    envelope = {"schema_version": "1.0", "stream": stream, "job_id": "123", "platform": "sdumont",
                "node": "fixture", "timestamp": "2026-01-01T00:00:00+00:00", "data_origin": "MEASURED"}
    path.write_text("".join(json.dumps({**envelope, "sequence": index, **row}) + "\n"
                            for index, row in enumerate(rows, 1)))


def test_energy_uses_only_validated_launch_windows_and_preserves_missing_cases(tmp_path):
    request = _request()
    config = json.loads(json.dumps(asdict(request)))
    record = {"configuration": config, "id": "b" * 32, "job_id": "123", "platform": "sdumont"}
    run_id = "20260101T000000.000000Z-1234abcd"
    run = tmp_path / "cases" / "2048" / "runs" / run_id
    run.mkdir(parents=True)
    args = {**config, "grid_rows": 2, "grid_cols": 2, "summa_bk": 256}
    values = {"MMM": [0.1, 0.2], "NNN": [0.3, 0.4]}
    rows = [
        {"library": key, "validated": True, "effective_memory": "explicit", "samples_s": samples,
         "runs": [{"validated": True}] * len(samples)}
        for key, samples in values.items()
    ]
    (run / "benchmark.json").write_text(json.dumps(
        {"command_args": args, "results": rows, "run_id": run_id, "label": f"studio-{record['id']}"}
    ))
    devices = [{"gpu_uuid": f"GPU-fixture-{index}", "gpu_model": "V100 fixture"} for index in range(4)]
    (tmp_path / "gpu-inventory.json").write_text(json.dumps({"devices": devices, "job_id": "123", "node": "fixture"}))
    power = [
        {"event_type": "gpu_telemetry", "gpu_uuid": device["gpu_uuid"], "sample_monotonic_s": stamp / 2,
         "metrics": {"power_w": 10 if stamp < 10 else 5}}
        for device in devices for stamp in range(20)
    ]
    _write_jsonl(tmp_path / "gpu-events.jsonl", power, "gpu")
    windows = [
        {"event_type": "benchmark_progress", "status": "completed", "stage": "run", "run_id": run_id,
         "matrix_size": 2048, "library": library, "iteration": index, "attempts": 1, "metrics": {"seconds": seconds},
         "launcher_start_monotonic_s": offset + index, "launcher_end_monotonic_s": offset + index + 0.6}
        for library, offset in (("MMM", 0), ("NNN", 5)) for index, seconds in enumerate(values[library], 1)
    ]
    _write_jsonl(tmp_path / "benchmark-events.jsonl", windows, "benchmark")
    report, paths = analyze_sweep(record, tmp_path)
    assert paths == [str(run)]
    first, pending = report["results"]
    cohort = first["objectives"]
    assert cohort["time_optimal"]["strategy"] == "MMM"
    assert cohort["energy_optimal"]["strategy"] == "NNN"
    assert abs(first["points"][0]["gpu_energy_j"] - 24) < 1e-9
    assert abs(first["points"][1]["gpu_energy_j"] - 12) < 1e-9
    assert pending["objectives"] is None

    windows[-1]["attempts"] = 2
    _write_jsonl(tmp_path / "benchmark-events.jsonl", windows, "benchmark")
    report, _ = analyze_sweep(record, tmp_path)
    assert report["results"][0]["objectives"]["recommended"] is None
