import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from streamlit.testing.v1 import AppTest

from dashboard.services.history import HistoryStore
from dashboard.services.slurm import (
    JobRequest,
    SITE_RUNTIMES,
    SlurmService,
    benchmark_command,
    compare_selected_prediction,
    render_script,
)
from dashboard.services.ssh import OpenSSH, SSHError, ssh_command
from dashboard.views.execution import _linked_prediction

EXPERIMENT = "a" * 32
RUN = "20260101T120000.123456Z-aabbccdd"


class MockSSH:
    def __init__(self, responses):
        self.alias = "mgx-cluster"
        self.responses = iter(responses)
        self.calls = []

    def run(self, *argv, stdin=b""):
        self.calls.append((argv, stdin))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def request_():
    return JobRequest(
        platform="sdumont", ssh_alias="mgx-cluster", remote_repository="/scratch/MGX Bench",
        partition="gpu_dev", account="approved", size=4096, ranks=4, nodes=1,
        decomposition="2d", libraries=("MMM",), compute_backend="cublas", memory="explicit",
        grid_rows=2, grid_cols=2, summa_bk=256, repeats=1,
    )


@pytest.fixture
def history(tmp_path):
    return HistoryStore(tmp_path / "history.sqlite")


def test_history_persists_search_and_updates(history):
    created = history.save_experiment(
        configuration={"size": 4096}, platform="sdumont", predicted={"status": "PREDICTED"},
        calibration_provenance="model.json", memory_feasibility="UNKNOWN", cli="python benchmark.py",
    )
    reopened = HistoryStore(history.path)
    assert reopened.search(query="MODEL.JSON", platform="sdumont", status="SAVED")[0]["id"] == created
    reopened.update(created, status="REVIEWED")
    assert reopened.get(created)["configuration"] == {"size": 4096}
    assert not history.search(status="SAVED")
    assert history.search(status="REVIEWED")


def test_history_submission_claim_is_exclusive(history):
    with ThreadPoolExecutor(4) as pool:
        claims = list(pool.map(lambda _: history.claim_submission(EXPERIMENT, platform="sdumont"), range(8)))
    assert claims.count(True) == 1


def test_ssh_uses_verified_aliases_and_literal_arguments():
    argv = ssh_command("mgx-cluster", ("head", "--", "/scratch/a 'file'"))
    assert argv[:2] == ["ssh", "-T"]
    assert "BatchMode=yes" in argv
    assert "StrictHostKeyChecking=yes" in argv
    assert "ForwardAgent=no" in argv
    assert argv[-3:-1] == ["--", "mgx-cluster"]
    assert shlex.split(argv[-1]) == ["head", "--", "/scratch/a 'file'"]
    for alias in ("-F", "user@host", "alias; test"):
        with pytest.raises(ValueError):
            ssh_command(alias, ("true",))


def test_ssh_timeout_is_bounded(monkeypatch):
    def timeout(argv, **options):
        assert options["timeout"] == 17
        assert options["input"] == b""
        raise subprocess.TimeoutExpired(argv, 17)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(SSHError, match="timed out"):
        OpenSSH("mgx-cluster", timeout=17).validate()


@pytest.mark.parametrize("platform", SITE_RUNTIMES)
def test_site_script_and_cli_reuse_engine(request_, platform):
    if platform == "jupiter":
        request_ = replace(request_, platform=platform, ranks=1, grid_rows=1, grid_cols=1)
    else:
        request_ = replace(request_, platform=platform)
    script = render_script(request_, EXPERIMENT)
    subprocess.run(("bash", "-n"), input=script, text=True, check=True)
    command = benchmark_command(request_, EXPERIMENT)
    assert command[:3] == ["python3", "-u", "benchmark.py"]
    assert str(request_.ranks) == command[command.index("--ranks") + 1]
    assert "configuration/validate_run.py" in script
    assert SITE_RUNTIMES[platform].example in script
    assert "#SBATCH --account=approved" in script
    if platform == "sdumont":
        assert "NVSHMEM_DISABLE_GDRCOPY=1" in script and "--launcher mpirun" in script
    else:
        assert "UCX_TLS='^cma'" in script and "--launcher srun --launcher-args=--mpi=pspmix" in script
    if platform == "jupiter":
        assert "#SBATCH --gres=gpu:1" in script


def test_site_request_validates_resources(request_):
    with pytest.raises(ValueError, match="same number"):
        replace(request_, nodes=3)
    with pytest.raises(ValueError, match="grid"):
        replace(request_, grid_cols=3)
    with pytest.raises(ValueError, match="one GPU"):
        replace(request_, platform="jupiter")


def test_prediction_handoff_matches_effective_summa_layout(request_):
    report = {
        "platform": "sdumont", "request": {"size": 4096},
        "best": {
            "decomposition": "2d", "ranks": 4, "nodes": 1, "compute_backend": "cublas",
            "memory": "explicit", "library": "MMM", "grid_rows": 2, "grid_cols": 2,
            "summa_bk": 256, "nvshmem_source_slots": 1,
        },
    }
    request_ = replace(request_, grid_rows=None, grid_cols=None, summa_bk=None, nvshmem_source_slots=1)
    assert _linked_prediction(request_, report) == report
    assert _linked_prediction(replace(request_, grid_rows=1, grid_cols=4), report) is None
    assert _linked_prediction(replace(request_, summa_bk=128), report) is None
    assert _linked_prediction(replace(request_, nvshmem_source_slots=2), report) is None


def test_runtime_constraints_in_benchmark_cli(request_):
    configured = replace(request_, memory_safety_margin=0.1, max_host_memory_mib=512,
                         nvshmem_source_slots=2, allow_oversubscription=True)
    command = benchmark_command(configured, EXPERIMENT)
    assert command[:2] == ["env", "MGXBENCH_NVSHMEM_SOURCE_SLOTS=2"]
    assert "--memory-preflight" not in command
    assert command[command.index("--memory-safety-margin") + 1] == "0.1"
    assert command[command.index("--max-host-memory-mib") + 1] == "512"
    assert "--allow-oversubscription" in command
    command = benchmark_command(replace(configured, memory_preflight="strict"), EXPERIMENT)
    assert command[command.index("--memory-preflight") + 1] == "strict"


def test_ucx_policy_is_preserved_in_reviewed_benchmark(request_):
    policy = {"tls": None, "rndv_rails": 2, "protocol": "v2"}
    request = replace(request_, libraries=("CCC",), ucx=policy)
    command = benchmark_command(request, EXPERIMENT)
    assert command[-4:] == ["--ucx-rndv-rails", "2", "--ucx-protocol", "v2"]
    baseline = replace(request, ucx=dict.fromkeys(policy))
    assert benchmark_command(baseline, EXPERIMENT)[-1] == "--ucx-baseline"
    with pytest.raises(ValueError, match="CUDA-aware MPI"):
        replace(request, libraries=("NNN",))


def test_submit_is_confirmed_and_idempotent(request_, history):
    ssh = MockSSH([b"505\n"])
    service = SlurmService(history, ssh)
    with pytest.raises(ValueError, match="Confirm"):
        service.submit(request_, EXPERIMENT, confirmed=False)
    assert ssh.calls == []
    first = service.submit(request_, EXPERIMENT, confirmed=True)
    second = service.submit(request_, EXPERIMENT, confirmed=True)
    assert first == second
    assert first["job_id"] == "505"
    assert len(ssh.calls) == 1
    assert ssh.calls[0][0] == ("sbatch", "--parsable", "--chdir=/scratch/MGX Bench")
    assert ssh.calls[0][1].startswith(b"#!/bin/bash\n")


def test_unknown_submission_reconciles_without_retrying(request_, history):
    ssh = MockSSH([
        SSHError("transport timed out"),
        b"",
        f"505|mgx-{EXPERIMENT}|COMPLETED|00:05:00|gpu_dev|approved|1|2026-01-01T12:00:00\n".encode(),
    ])
    service = SlurmService(history, ssh)
    with pytest.raises(SSHError, match="timed out"):
        service.submit(request_, EXPERIMENT, confirmed=True)
    assert service.submit(request_, EXPERIMENT, confirmed=True)["status"] == "SUBMISSION_UNKNOWN"
    assert len(ssh.calls) == 1
    assert service.status(EXPERIMENT).state == "COMPLETED"
    assert history.get(EXPERIMENT)["job_id"] == "505"
    assert ssh.calls[1][0][0] == "squeue"
    assert f"--name=mgx-{EXPERIMENT}" in ssh.calls[1][0]
    assert f"--name=mgx-{EXPERIMENT}" in ssh.calls[2][0]


def test_cancel_checks_identity_and_confirmation(request_, history):
    ssh = MockSSH([
        b"505\n",
        f"505|mgx-{EXPERIMENT}|RUNNING|00:01:00|gpu_dev|approved|1|2026-01-01T12:00:00\n".encode(),
        b"",
    ])
    service = SlurmService(history, ssh)
    service.submit(request_, EXPERIMENT, confirmed=True)
    service.status(EXPERIMENT)
    with pytest.raises(ValueError, match="Confirm"):
        service.cancel(EXPERIMENT, "505", confirmed=False)
    with pytest.raises(ValueError, match="does not match"):
        service.cancel(EXPERIMENT, "999", confirmed=True)
    assert service.cancel(EXPERIMENT, "505", confirmed=True)["status"] == "CANCEL_REQUESTED"
    assert ssh.calls[-1][0] == ("scancel", f"--job-name=mgx-{EXPERIMENT}", "505")


def test_retrieve_preserves_original_bytes_and_checks_prediction(request_, history, tmp_path):
    source = {
        "label": f"studio-{EXPERIMENT}",
        "command_args": {
            "size": 4096, "ranks": 4, "decomposition": "2d", "compute_backend": "cublas",
            "memory": "explicit", "libraries": ["MMM"], "repeats": 1, "warmup": 1, "grid_rows": 2,
            "grid_cols": 2, "summa_bk": 256, "warmup_mode": "external", "inner_loops": 1, "device_map": "local",
        },
        "failures": [],
        "results": [{"library": "MMM", "validated": True, "mean_s": 2.0, "runs": [{"validated": True}]}],
    }
    raw = json.dumps(source, indent=2).encode()
    predicted = {
        "platform": "sdumont", "request": {"size": 4096},
        "best": {
            "ranks": 4, "decomposition": "2d", "compute_backend": "cublas", "memory": "explicit",
            "grid_rows": 2, "grid_cols": 2, "summa_bk": 256, "library": "MMM",
            "calibration_signature_id": "calibrated", "predicted_s": 1.5,
            "predicted_gpu_seconds": 6.0, "provenance": "PREDICTED",
        },
    }
    ssh = MockSSH([
        b"505\n", (RUN + "\x00").encode(), raw, b"library,mean_s\nMMM,2\n",
        SSHError("missing", 1), SSHError("missing", 1), SSHError("missing", 1),
        b'{"id":"test-environment"}', SSHError("missing", 1),
        ("b" * 40).encode(), b'{"platform":"sdumont"}', b'{"id":"calibrated"}',
    ])
    service = SlurmService(history, ssh)
    service.submit(request_, EXPERIMENT, confirmed=True, predicted=predicted)
    history.update(EXPERIMENT, status="COMPLETED")
    destination = tmp_path / "results"
    record = service.retrieve(EXPERIMENT, destination)
    assert (destination / EXPERIMENT / "runs" / RUN / "benchmark.json").read_bytes() == raw
    assert record["remote_git_commit"] == "b" * 40
    assert record["measurement_validated"]
    assert record["measured_validation"]["absolute_percentage_error"] == 25
    assert record["measured_validation"]["selection_regret"] is None
    assert compare_selected_prediction(record, source, {"id": "different"}, None)["status"] == "UNAVAILABLE"
    assert service.retrieve(EXPERIMENT, destination) == record


def test_retrieval_without_output_keeps_scheduler_status(request_, history, tmp_path):
    ssh = MockSSH([b"505\n", SSHError("runs unavailable", 1)])
    service = SlurmService(history, ssh)
    service.submit(request_, EXPERIMENT, confirmed=True)
    history.update(EXPERIMENT, status="FAILED")
    with pytest.raises(ValueError, match="No MGXBench output"):
        service.retrieve(EXPERIMENT, tmp_path)
    assert not (tmp_path / EXPERIMENT).exists()
    assert history.get(EXPERIMENT)["status"] == "FAILED"


def test_streamlit_views_smoke(monkeypatch, tmp_path):
    monkeypatch.setenv("MGXBENCH_STUDIO_HOME", str(tmp_path))
    app = AppTest.from_string(
        "from dashboard.views.execution import render_jobs, render_history\n"
        "render_jobs('Live Execution', 'sdumont')\nrender_history()\n"
    ).run()
    assert not app.exception
    assert "SLURM Job Management" in [title.value for title in app.title]
    assert "Experimental History" in [title.value for title in app.title]
    assert "Review SLURM script" in [button.label for button in app.button]
