import json
import shlex
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from studio.history import HistoryStore
from studio.platforms import PlatformCatalog
from studio.slurm import (
    JobRequest,
    SITE_RUNTIMES,
    SlurmService,
    benchmark_command,
    compare_selected_prediction,
    render_script,
)
from studio.ssh import OpenSSH, SSHError, ssh_command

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


def test_custom_platform_can_be_restored_and_rendered_without_a_builtin_recipe(tmp_path, monkeypatch, request_):
    monkeypatch.setenv("MGXBENCH_STUDIO_HOME", str(tmp_path))
    catalog = PlatformCatalog()
    platform = catalog.add("Lab GPU", "lab-ssh", "H100", "Research lab")
    catalog.save_profile(platform, {"hostname": "lab-ssh", "launcher": "srun-pmix", "gpu_model": "H200"})
    catalog.set_visible(platform, False)
    catalog = PlatformCatalog()
    visible, hidden = catalog.entries()
    assert platform not in visible and hidden[platform].gpu_model == "H200"
    catalog.set_visible(platform, True)
    visible, _ = catalog.entries()
    assert visible[platform].name == "Lab GPU"
    profile = catalog.profile(platform)
    request = replace(request_, platform=platform, ssh_alias=profile["hostname"], launcher=profile["launcher"],
                      gpu_model=visible[platform].gpu_model, modules=("CUDA/12.4",), live_monitoring=True)
    script = render_script(request, EXPERIMENT)
    subprocess.run(("bash", "-n"), input=script, text=True, check=True)
    assert "#SBATCH --gpus-per-node=4" in script
    assert f"--platform {platform} --model H200" in script
    assert "--launcher srun --launcher-args=--mpi=pmix" in script
    assert "module load CUDA/12.4" in script and "NVSHMEM_DISABLE_GDRCOPY" not in script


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


def test_ssh_authentication_failure_and_control_socket(monkeypatch, tmp_path):
    def denied(arguments, **_options):
        assert arguments[arguments.index("-l") + 1] == "tester"
        assert arguments[arguments.index("-p") + 1] == "2222"
        assert arguments[arguments.index("-S") + 1] == str(tmp_path / "ssh.socket")
        assert "StrictHostKeyChecking=yes" in arguments
        return subprocess.CompletedProcess(arguments, 255, b"", b"tester: Permission denied")

    monkeypatch.setattr(subprocess, "run", denied)
    with pytest.raises(SSHError, match="Permission denied") as denied:
        OpenSSH("compute.example.org", username="tester", port=2222,
                control_path=str(tmp_path / "ssh.socket")).validate()
    assert denied.value.returncode == 255


def test_live_script_keeps_native_preflight_and_submission_review(request_, history):
    request = replace(request_, live_monitoring=True, modules=("python/3.11+cuda",), sampling_interval=.5,
                      remote_working_directory="/scratch/my space")
    script = render_script(request, EXPERIMENT)
    subprocess.run(("bash", "-n"), input=script, text=True, check=True)
    assert "module load python/3.11+cuda" in script
    assert "--preflight-only" in script
    assert "Strict memory preflight did not authorize" in script
    assert "preflight-events.jsonl" in script and "benchmark-events.jsonl" in script
    assert "gpu-events.jsonl" in script and "collector_pid=$!" in script
    ssh = MockSSH([b"505\n"])
    service = SlurmService(history, ssh)
    with pytest.raises(ValueError, match="Review the current"):
        service.submit(request, EXPERIMENT, confirmed=True, reviewed_script=script + "# edited")
    assert not ssh.calls
    service.submit(request, EXPERIMENT, confirmed=True, reviewed_script=script)
    assert ssh.calls == [(("sbatch", "--parsable", "--chdir=/scratch/my space"), script.encode())]


def test_remote_admission_uses_only_test_only_mode(request_):
    from studio.remote import validate_configuration

    class Scheduler(MockSSH):
        def validate(self):
            return "slurm synthetic fixture"

    ssh = Scheduler([
        b"tester\n", b"login-node\n", b"sbatch\nsqueue\nscontrol\nsacct\nsinfo\nsacctmgr\n",
        b"gpu_dev*|up|00:30:00|2|gpu:v100:4(S:0-1)\n",
        b"approved|gpu_dev|normal|normal\n",
        b"", b"",
        b"--decomposition --size --ranks --libraries --compute-backend --memory --warmup --repeats "
        b"--output --grid-rows --grid-cols --memory-preflight --preflight-only --memory-report",
        b"",
    ])
    request = replace(request_, live_monitoring=True, qos="normal")
    checked = validate_configuration(ssh, request)
    assert checked["cli_verified"] and checked["scheduler_validated"]
    assert checked["discovery"]["partitions"][0]["gpus_per_node"] == 4
    submissions = [args for args, _ in ssh.calls if args[0] == "sbatch"]
    assert submissions == [("sbatch", "--test-only", "--chdir=/scratch/MGX Bench")]


def test_gpu_sample_missing_sensors_and_allocated_identity(monkeypatch):
    from studio.collect_gpu import allocated_devices, parse_smi

    monkeypatch.setenv("SLURM_JOB_ID", "505")
    monkeypatch.setenv("SLURM_JOB_NUM_NODES", "1")
    monkeypatch.setenv("SLURM_JOB_GPUS", "2,3")
    observed = parse_smi(
        "2, GPU-cccc, NVIDIA V100, 73, 0, 902, 9942, 61, N/A, 200, 1515, 600\n"
        "3, GPU-dddd, NVIDIA V100, 24, N/A, 643, 9999, 54, 80.5, 200, 1515, 600\n"
    )
    queried = []
    from studio import collect_gpu
    monkeypatch.setattr(collect_gpu, "smi_query", lambda ids: queried.append(ids) or observed)
    assert allocated_devices(2) == observed
    assert queried == [["2", "3"]]
    assert observed[0]["gpu_uuid"] == "GPU-cccc"
    assert observed[0]["metrics"]["power_w"] is None
    assert observed[1]["metrics"]["memory_utilization_pct"] is None
    assert observed[1]["metrics"]["nvlink_rx_kib_s"] is None


def _gpu_event(sequence, stamp, power, uuid="GPU-aabb"):
    return {
        "schema_version": "1.0", "stream": "gpu", "sequence": sequence, "event_type": "gpu_telemetry",
        "job_id": "505", "platform": "sdumont", "timestamp": f"2026-01-01T12:00:{stamp:02d}Z",
        "source": "synthetic-test", "data_origin": "MEASURED", "gpu_uuid": uuid,
        "metrics": {"power_w": power}, "sample_monotonic_s": float(stamp),
    }


def _line(event):
    return (json.dumps(event) + "\n").encode()


def test_cursor_partial_events_and_deduplication():
    from studio.live import EventCursor

    cursor = EventCursor()
    event = _gpu_event(1, 0, 100)
    payload = _line(event)
    assert cursor.accept(payload[:20], "gpu", "505", "sdumont") == ([], 0)
    assert cursor.accept(payload[20:] + payload, "gpu", "505", "sdumont") == ([event], 0)
    assert cursor.offset == 2 * len(payload)
    assert cursor.accept(_line({**event, "job_id": "506"}), "gpu", "505", "sdumont") == ([], 1)


def test_monitor_reconnect_resumes_at_last_read(request_, history):
    from studio.live import LiveMonitor

    job_name = f"mgx-{EXPERIMENT}"
    running = f"505|{job_name}|RUNNING|00:00:01|gpu_dev|approved|1|2026-01-01T12:00:00\n".encode()
    detail = (
        f"JobId=505 JobName={job_name} JobState=RUNNING RunTime=00:00:01 TimeLimit=00:20:00 "
        "NumNodes=1 NodeList=node1 AllocTRES=cpu=4,gres/gpu=4\n"
    ).encode()
    first, second = _gpu_event(1, 0, 100), _gpu_event(2, 1, 110)
    ssh = MockSSH([
        b"505\n", running, detail, b"", b"", _line(first),
        SSHError("connection closed", 255),
        running, detail, b"", b"", _line(second),
    ])
    service = SlurmService(history, ssh)
    service.submit(replace(request_, live_monitoring=True), EXPERIMENT, confirmed=True)
    monitor = LiveMonitor(service, EXPERIMENT)
    first_snapshot = monitor.poll()
    assert first_snapshot["connection"] == "CONNECTED"
    assert first_snapshot["status"]["allocated_gpus"] == 4
    interrupted = monitor.poll()
    assert interrupted["connection"] == "DISCONNECTED"
    assert first in interrupted["events"]
    recovered = monitor.poll()
    assert recovered["connection"] == "CONNECTED"
    assert recovered["status"]["remaining"] == 1199
    assert [event for event in recovered["events"] if event["stream"] == "gpu"] == [first, second]
    assert f"skip={len(_line(first))}" in ssh.calls[-1][0]
    assert len(history.get(EXPERIMENT)["scheduler_observations"]) == 1


def test_power_uses_only_measured_samples_and_reports_missing_values():
    from studio.live import energy_summary

    observed = [
        _gpu_event(1, 0, 100), _gpu_event(2, 1, 110),
        _gpu_event(3, 0, 200, uuid="GPU-ccdd"), _gpu_event(4, 1, 230, uuid="GPU-ccdd"),
    ]
    estimate = _gpu_event(5, 1, 999)
    estimate["data_origin"] = "ESTIMATED"
    measured = energy_summary([*observed, estimate], 1.0, 2)
    assert measured["energy_provenance"] == "MEASURED"
    assert measured["gpu_energy_j"] == pytest.approx(320)
    assert measured["coverage_fraction"] == 1.0
    assert measured["series"][-1]["gpu_energy_j"] == pytest.approx(320)
    observed[-1]["metrics"]["power_w"] = None
    incomplete = energy_summary(observed, 1.0, 2)
    assert incomplete["energy_provenance"] == "UNAVAILABLE"
    assert incomplete["gpu_energy_j"] is None
    assert incomplete["missing_samples"] == 1


def test_archived_replay_keeps_scheduler_states_and_original_samples(tmp_path):
    from studio.live import archive_events

    raw = _line(_gpu_event(1, 0, 100)) + _line(_gpu_event(2, 1, 110))
    source = tmp_path / "gpu-events.jsonl"
    source.write_bytes(raw)
    observations = [
        {"job_id": "505", "scheduler": "squeue", "state": "PENDING", "timestamp": "2026-01-01T11:59:58Z"},
        {"job_id": "505", "scheduler": "squeue", "state": "RUNNING", "timestamp": "2026-01-01T11:59:59Z"},
        {"job_id": "505", "scheduler": "sacct", "state": "COMPLETED", "timestamp": "2026-01-01T12:01:00Z"},
    ]
    record = {"job_id": "505", "platform": "sdumont", "configuration": {"ranks": 1},
              "scheduler_observations": observations}
    evidence = archive_events(tmp_path, record)
    assert source.read_bytes() == raw
    replay = [json.loads(line) for line in (tmp_path / "live-events.jsonl").read_text().splitlines()]
    assert [event["status"] for event in replay if event["event_type"] == "job_status"] == [
        "PENDING", "RUNNING", "COMPLETED",
    ]
    assert [item for item in replay if item["stream"] == "gpu"] == [_gpu_event(1, 0, 100), _gpu_event(2, 1, 110)]
    assert evidence["live_event_parse_errors"] == 0
    assert evidence["energy"]["gpu_energy_j"] == 105


def test_local_profile_overrides_packaged_defaults(monkeypatch, tmp_path):
    from studio.remote import load_profile

    monkeypatch.setenv("MGXBENCH_STUDIO_HOME", str(tmp_path))
    assert load_profile("sdumont").hostname == "login.sdumont.lncc.br"
    path = tmp_path / "profiles" / "sdumont.yaml"
    path.parent.mkdir()
    path.write_text(
        'platform: sdumont\nssh_alias: example\nssh_port: 2222\nwalltime: "00:20:00"\nmodules: [cuda/11.2]\n'
    )
    profile = load_profile("sdumont")
    assert profile.modules == ("cuda/11.2",)
    assert profile.ssh_connection().alias == "example"
    assert profile.ssh_connection().port == 2222
    path.write_text("platform: sdumont\npassword: forbidden\n")
    with pytest.raises(ValueError, match="only supported fields"):
        load_profile("sdumont")
