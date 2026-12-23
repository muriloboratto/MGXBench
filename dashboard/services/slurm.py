"""Generate an MGXBench job and operate it through a configured SSH alias."""

from __future__ import annotations

import json
import math
import re
import shlex
import tempfile
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from textwrap import dedent

from benchmark import LIBRARY_NAMES
from autotuning.ucx import OPTIONS as UCX_OPTIONS, UCX_LIBRARIES, append_ucx_options, requested, ucx_environment
from configuration.grid import resolve_grid
from configuration.validate_run import validate

from dashboard.services.history import HistoryStore, Record, studio_home
from dashboard.services.ssh import ALIAS, OpenSSH, SSHError

TOKEN = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}")
EXPERIMENT_ID = re.compile(r"[a-f0-9]{32}")
JOB_ID = re.compile(r"[1-9][0-9]*")
RUN_ID = re.compile(r"\d{8}T\d{6}\.\d{6}Z-[a-f0-9]{8}")
WALLTIME = re.compile(r"[0-9]{1,3}:[0-5][0-9]:[0-5][0-9]")
GIT_COMMIT = re.compile(r"[a-f0-9]{40}|[a-f0-9]{64}")
TERMINAL_STATES = {
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "TIMEOUT",
}
REQUIRED_RESULTS = ("benchmark.json", "benchmark.csv")
OPTIONAL_RESULTS = ("memory-report.json", "memory-report.csv", "outcomes.csv", "environment.json", "gpu-topology.txt")
CANCEL_STATES = {"PENDING", "RUNNING", "CONFIGURING", "SUSPENDED", "COMPLETING"}
JSC_MODULES = (
    "module --force purge", "module load Stages/2026", "module load GCC/14.3.0",
    "module load OpenMPI/5.0.8", "module load CUDA/13",
    "module load NVSHMEM/3.3.20-CUDA-13", "module load CMake/3.31.8",
    "export OMP_NUM_THREADS=1", "export UCX_TLS='^cma'",
)


@dataclass(frozen=True)
class SiteRuntime:
    name: str
    example: str
    partition_example: str
    setup: tuple[str, ...]
    launcher: tuple[str, ...]


SITE_RUNTIMES = {
    "sdumont": SiteRuntime(
        "SDumont", "slurm/sdumont/slurm-memory-cublas-sdumont-8GPUs.sh", "sequana_gpu_dev",
        (
            "module load nvshmem/3.1.7_cuda-11.2_sequana",
            "module load anaconda3/2020.07_sequana",
            "module load cmake/3.30.3_sequana",
            "export NVSHMEM_DISABLE_GDRCOPY=1",
        ),
        ("--launcher", "mpirun"),
    ),
    "jureca": SiteRuntime(
        "JURECA", "slurm/jureca/slurm-memory-cublas-jureca-4GPUs-ucx.sh", "dc-gpu-devel",
        JSC_MODULES, ("--launcher", "srun", "--launcher-args=--mpi=pspmix"),
    ),
    "jupiter": SiteRuntime(
        "JUPITER", "slurm/jupiter/slurm-memory-cublas-jupiter-1GPU_ucx.sh", "booster",
        JSC_MODULES, ("--launcher", "srun", "--launcher-args=--mpi=pspmix"),
    ),
}


@dataclass(frozen=True)
class JobRequest:
    platform: str
    ssh_alias: str
    remote_repository: str
    partition: str
    account: str
    size: int
    ranks: int
    nodes: int
    decomposition: str
    libraries: tuple[str, ...]
    compute_backend: str
    memory: str
    grid_rows: int | None = None
    grid_cols: int | None = None
    summa_bk: int | None = None
    warmup: int = 1
    repeats: int = 3
    warmup_mode: str = "external"
    inner_loops: int = 1
    device_map: str = "local"
    nvshmem_source_slots: int | None = None
    memory_preflight: str | None = None
    memory_safety_margin: float | None = None
    max_host_memory_mib: int | None = None
    allow_oversubscription: bool = False
    walltime: str = "00:20:00"
    qos: str = ""
    ucx: dict | None = None

    def __post_init__(self):
        if self.platform not in SITE_RUNTIMES:
            raise ValueError("Select a platform with a configured site runtime.")
        if not ALIAS.fullmatch(self.ssh_alias):
            raise ValueError("Use a valid OpenSSH configuration alias.")
        repo = PurePosixPath(self.remote_repository)
        if (
            not repo.is_absolute() or repo.anchor != "/" or repo == repo.parent
            or ".." in repo.parts or any(ord(char) < 32 or ord(char) == 127 for char in self.remote_repository)
        ):
            raise ValueError("Specify the absolute remote MGXBench repository path.")
        if not TOKEN.fullmatch(self.partition) or not TOKEN.fullmatch(self.account):
            raise ValueError("Specify your authorized partition and account.")
        if self.qos and not TOKEN.fullmatch(self.qos):
            raise ValueError("Invalid QoS name.")
        if not WALLTIME.fullmatch(self.walltime) or not any(int(part) for part in self.walltime.split(":")):
            raise ValueError("Enter a positive walltime as HH:MM:SS.")
        if min(self.size, self.ranks, self.nodes, self.repeats, self.inner_loops) < 1 or self.warmup < 0:
            raise ValueError("Sizes, ranks, nodes and repeats must be positive. Warmup may be zero.")
        if self.warmup_mode not in {"external", "internal"} or self.device_map not in {"local", "explicit"}:
            raise ValueError("Select supported warmup and device mapping modes.")
        if self.device_map == "explicit" and self.platform != "sdumont":
            raise ValueError("The site's srun launcher requires local device mapping.")
        if self.nvshmem_source_slots not in {None, 1, 2}:
            raise ValueError("NVSHMEM SUMMA source slots must be 1 or 2.")
        if self.memory_preflight not in {None, "auto", "strict", "warn", "off"}:
            raise ValueError("Unsupported memory preflight policy.")
        if self.memory_safety_margin is not None and not 0 <= self.memory_safety_margin < 1:
            raise ValueError("Memory safety margin must be in [0, 1).")
        if self.max_host_memory_mib is not None and self.max_host_memory_mib < 1:
            raise ValueError("Host memory budget must be positive.")
        if self.ranks % self.nodes:
            raise ValueError("The site recipe requires the same number of ranks and GPUs on every node.")
        if self.platform == "jupiter" and self.ranks != 1:
            raise ValueError("The repository's JUPITER execution recipe covers one GPU.")
        if not self.libraries or set(self.libraries) - LIBRARY_NAMES.keys() or len(set(self.libraries)) != len(self.libraries):
            raise ValueError("Select distinct supported communication strategy codes.")
        if self.ucx is not None:
            if not isinstance(self.ucx, dict) or set(self.ucx) != set(UCX_OPTIONS):
                raise ValueError("The selected UCX configuration is incomplete.")
            if set(self.libraries) - UCX_LIBRARIES:
                raise ValueError("UCX policies require a CUDA-aware MPI strategy.")
            ucx_environment(self.ucx)
        if self.compute_backend not in {"cuda", "cublas"} or self.memory not in {"explicit", "managed", "unified"}:
            raise ValueError("Select a concrete compute backend and memory mode.")
        if self.decomposition == "1d":
            if self.size % self.ranks:
                raise ValueError("1D requires N divisible by the rank count.")
            if any(value is not None for value in (self.grid_rows, self.grid_cols, self.summa_bk, self.nvshmem_source_slots)):
                raise ValueError("Process-grid, panel-width and NVSHMEM source-slot settings apply to 2D.")
        elif self.decomposition == "2d":
            if self.warmup_mode != "external" or self.inner_loops != 1:
                raise ValueError("2D requires external warmups and one inner loop.")
            rows, cols = resolve_grid(self.ranks, self.grid_rows, self.grid_cols)
            if self.size % rows or self.size % cols:
                raise ValueError("2D requires N divisible by both grid dimensions.")
            if self.summa_bk is not None and self.summa_bk < 1:
                raise ValueError("SUMMA panel width must be positive.")
        else:
            raise ValueError("Select a concrete domain decomposition.")

    @property
    def gpus_per_node(self) -> int:
        return self.ranks // self.nodes


def output_directory(request: JobRequest, experiment_id: str) -> PurePosixPath:
    if not EXPERIMENT_ID.fullmatch(experiment_id):
        raise ValueError("Invalid Studio experiment ID.")
    return PurePosixPath(request.remote_repository, "results", "mgxbench-studio", experiment_id)


def benchmark_command(request: JobRequest, experiment_id: str) -> list[str]:
    output = output_directory(request, experiment_id)
    command = [
        "python3", "-u", "benchmark.py", "--decomposition", request.decomposition,
        "--size", str(request.size), "--ranks", str(request.ranks), "--libraries", *request.libraries,
        "--compute-backend", request.compute_backend, "--memory", request.memory,
        "--warmup", str(request.warmup), "--repeats", str(request.repeats),
        "--warmup-mode", request.warmup_mode, "--inner-loops", str(request.inner_loops),
        "--device-map", request.device_map,
        "--environment", str(output / "platform.json"),
        "--label", f"studio-{experiment_id}", "--output", str(output),
        *SITE_RUNTIMES[request.platform].launcher,
    ]
    if request.decomposition == "2d":
        rows, cols = resolve_grid(request.ranks, request.grid_rows, request.grid_cols)
        command.extend(("--grid-rows", str(rows), "--grid-cols", str(cols)))
        if request.summa_bk is not None:
            command.extend(("--summa-bk", str(request.summa_bk)))
    preflight = request.memory_preflight
    if preflight is None and request.max_host_memory_mib is not None:
        preflight = "auto"
    if preflight is not None:
        command.extend(("--memory-preflight", preflight))
    if request.memory_safety_margin is not None:
        command.extend(("--memory-safety-margin", str(request.memory_safety_margin)))
    if request.max_host_memory_mib is not None:
        command.extend(("--max-host-memory-mib", str(request.max_host_memory_mib)))
    if request.allow_oversubscription:
        command.append("--allow-oversubscription")
    if request.nvshmem_source_slots is not None:
        command[:0] = ["env", f"MGXBENCH_NVSHMEM_SOURCE_SLOTS={request.nvshmem_source_slots}"]
    if request.ucx is not None:
        if requested(request.ucx):
            append_ucx_options(command, request.ucx)
        else:
            command.append("--ucx-baseline")
    return command


def render_script(request: JobRequest, experiment_id: str) -> str:
    runtime = SITE_RUNTIMES[request.platform]
    output = output_directory(request, experiment_id)
    command = benchmark_command(request, experiment_id)
    gpus = request.gpus_per_node
    headers = [
        f"--job-name=mgx-{experiment_id}", f"--partition={request.partition}",
        f"--account={request.account}", f"--nodes={request.nodes}",
        f"--ntasks={request.ranks}", f"--ntasks-per-node={gpus}",
        f"--time={request.walltime}", "--output=mgx-studio-%j.out", "--error=mgx-studio-%j.err",
    ]
    if request.qos:
        headers.append(f"--qos={request.qos}")
    if request.platform == "jupiter":
        headers.extend(("--gres=gpu:1", "--gpus-per-task=1"))
    else:
        headers.append(f"--gpus-per-node={gpus}")
    platform_metadata = json.dumps({"platform": request.platform}, separators=(",", ":"))
    capture_signature = dedent("""
        from argparse import Namespace
        import json
        from pathlib import Path
        import sys

        from autotuning.predictive import fingerprint, _measurement_protocol, _signed_calibration

        options = json.loads(sys.argv[1])
        observed = fingerprint(Path.cwd(), options.pop("decomposition"), options.pop("ranks"))
        protocol = _measurement_protocol(Namespace(**options))
        print(json.dumps(_signed_calibration(observed, protocol)))
    """).strip()
    signature_arguments = {
        "decomposition": request.decomposition, "ranks": request.ranks,
        "warmup": request.warmup, "repeats": request.repeats, "device_map": request.device_map,
        "warmup_mode": request.warmup_mode, "inner_loops": request.inner_loops,
        "launcher": runtime.launcher[1],
        "launcher_args": "--mpi=pspmix" if runtime.launcher[1] == "srun" else "",
    }
    signature_command = shlex.join(("python3", "-c", capture_signature, json.dumps(signature_arguments)))
    if request.nvshmem_source_slots is not None:
        signature_command = f"MGXBENCH_NVSHMEM_SOURCE_SLOTS={request.nvshmem_source_slots} {signature_command}"
    return "\n".join(
        [
            "#!/bin/bash",
            *(f"#SBATCH {header}" for header in headers),
            "",
            f"# Site recipe drawn from {runtime.example}",
            "set -eo pipefail",
            f"cd -- {shlex.quote(request.remote_repository)}",
            *runtime.setup,
            "",
            f"mkdir -p -- {shlex.quote(str(output.parent))}",
            f"mkdir -- {shlex.quote(str(output))}",
            f"printf '%s\\n' {shlex.quote(platform_metadata)} > {shlex.quote(str(output / 'platform.json'))}",
            f"git rev-parse HEAD > {shlex.quote(str(output / 'git-commit.txt'))} 2>/dev/null || true",
            f"{signature_command} > {shlex.quote(str(output / 'calibration-signature.json'))}"
            " || echo 'Measurement signature unavailable' >&2",
            shlex.join(command),
            shlex.join(("python3", "configuration/validate_run.py", str(output), *request.libraries)),
            "",
        ]
    )


@dataclass(frozen=True)
class JobStatus:
    job_id: str
    name: str
    state: str
    elapsed: str
    partition: str
    account: str
    nodes: int | None
    submit_time: str
    scheduler: str


def _find_status(raw: bytes, job_name: str, source: str) -> JobStatus | None:
    matches = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        columns = [item.strip() for item in line.split("|")]
        if len(columns) != 8:
            continue
        job_id, name, state, elapsed, partition, account, nodes, submit_time = columns
        if JOB_ID.fullmatch(job_id) and name == job_name:
            state = state.split()[0].rstrip("+") if state.split() else "UNKNOWN"
            matches.append(JobStatus(job_id, name, state, elapsed, partition, account,
                                     int(nodes) if nodes.isdigit() else None, submit_time, source))
    if len(matches) > 1:
        raise ValueError("More than one scheduler record matches this submission. Inspect Slurm before continuing.")
    return matches[0] if matches else None


class SlurmService:
    def __init__(self, history: HistoryStore, ssh: OpenSSH):
        self.history = history
        self.ssh = ssh

    def submit(
        self, request: JobRequest, experiment_id: str, *, confirmed: bool,
        predicted: Record | None = None, prediction_model: str | None = None,
        calibration_provenance: Record | str | None = None, memory_feasibility: str | None = None,
    ) -> Record:
        if not confirmed:
            raise ValueError("Confirm the reviewed script before submitting the job.")
        if self.ssh.alias != request.ssh_alias:
            raise ValueError("Connection alias differs from the reviewed script.")
        script = render_script(request, experiment_id)
        claimed = self.history.claim_submission(
            experiment_id, configuration=asdict(request), platform=request.platform,
            job_name=f"mgx-{experiment_id}", predicted=predicted, prediction_model=prediction_model,
            calibration_provenance=calibration_provenance, memory_feasibility=memory_feasibility,
            cli=shlex.join(benchmark_command(request, experiment_id)),
            remote_output=str(output_directory(request, experiment_id)),
        )
        if not claimed:
            return self._record(experiment_id)
        try:
            raw = self.ssh.run("sbatch", "--parsable", f"--chdir={request.remote_repository}",
                               stdin=script.encode("utf-8"))
            response = raw.decode("utf-8", errors="replace").strip().split(";")
            if len(response) > 2 or not JOB_ID.fullmatch(response[0]):
                raise SSHError("Slurm returned an unrecognized submission receipt.")
            cluster = response[1] if len(response) == 2 else None
            if cluster and not TOKEN.fullmatch(cluster):
                raise SSHError("Slurm returned an unrecognized cluster name.")
        except SSHError as error:
            self.history.update(experiment_id, status="SUBMISSION_UNKNOWN", execution_error=str(error))
            raise
        return self.history.update(experiment_id, status="SUBMITTED", job_id=response[0], cluster=cluster)

    def _record(self, experiment_id: str) -> Record:
        if not EXPERIMENT_ID.fullmatch(experiment_id):
            raise ValueError("Invalid Studio experiment ID.")
        record = self.history.get(experiment_id)
        if not record or not record.get("job_name"):
            raise ValueError("No job is associated with this experiment.")
        if record["configuration"]["ssh_alias"] != self.ssh.alias:
            raise ValueError("Use the SSH alias recorded at submission.")
        return record

    @staticmethod
    def _cluster_option(record: Record) -> tuple[str, ...]:
        cluster = record.get("cluster")
        return (f"--clusters={cluster}",) if cluster else ()

    def status(self, experiment_id: str) -> JobStatus | None:
        record = self._record(experiment_id)
        job_name = record["job_name"]
        name_option = f"--name={job_name}"
        cluster = self._cluster_option(record)
        job_option = f"--jobs={record['job_id']}" if record.get("job_id") else name_option
        queue = self.ssh.run(
            "squeue", "--noheader", "--format=%i|%j|%T|%M|%P|%a|%D|%V", job_option, *cluster,
        )
        status = _find_status(queue, job_name, "squeue")
        if status is None:
            # Include the preceding day because the scheduler's date may differ from local UTC.
            since = datetime.fromisoformat(record["timestamp"]).date() - timedelta(days=1)
            accounting = self.ssh.run(
                "sacct", "--noheader", "--parsable2", "--allocations", f"--starttime={since}",
                "--format=JobIDRaw,JobName%64,State%40,Elapsed,Partition,Account,NNodes,Submit",
                job_option, *cluster,
            )
            status = _find_status(accounting, job_name, "sacct")
        if status is not None:
            self.history.update(experiment_id, status=status.state, job_id=status.job_id,
                                scheduler=asdict(status), execution_error=None)
        return status

    def cancel(self, experiment_id: str, job_id: str, *, confirmed: bool) -> Record:
        if not confirmed:
            raise ValueError("Confirm the job ID before requesting cancellation.")
        record = self._record(experiment_id)
        if not JOB_ID.fullmatch(job_id) or record.get("job_id") != job_id:
            raise ValueError("The job ID does not match the selected experiment.")
        if record["status"] not in CANCEL_STATES:
            raise ValueError("Refresh the job state before requesting cancellation.")
        self.ssh.run("scancel", f"--job-name={record['job_name']}", *self._cluster_option(record), job_id)
        return self.history.update(experiment_id, status="CANCEL_REQUESTED")

    def logs(self, experiment_id: str) -> dict[str, str | None]:
        record = self._record(experiment_id)
        job_id = record.get("job_id")
        if not job_id or not JOB_ID.fullmatch(job_id):
            raise ValueError("No confirmed scheduler job ID is available.")
        root = PurePosixPath(record["configuration"]["remote_repository"])
        logs = {}
        for label, suffix in (("stdout", "out"), ("stderr", "err")):
            try:
                raw = self.ssh.run("tail", "-c", "65536", "--", str(root / f"mgx-studio-{job_id}.{suffix}"))
                logs[label] = raw.decode("utf-8", errors="replace")
            except SSHError as error:
                if error.returncode != 1:
                    raise
                logs[label] = None
        return logs

    def _read_result(self, path: PurePosixPath, *, maximum: int = 32_000_000) -> bytes:
        raw = self.ssh.run("head", "-c", str(maximum + 1), "--", str(path))
        if len(raw) > maximum:
            raise ValueError(f"{path.name} exceeds the Studio retrieval limit.")
        return raw

    def retrieve(self, experiment_id: str, destination: Path | None = None) -> Record:
        record = self._record(experiment_id)
        if record["status"] not in TERMINAL_STATES:
            raise ValueError("Retrieve results after Slurm reports a terminal job state.")
        root = PurePosixPath(record["remote_output"])
        destination = Path(destination) if destination is not None else studio_home() / "results"
        destination.mkdir(mode=0o700, parents=True, exist_ok=True)
        local = destination / experiment_id
        if not local.exists():
            self._download(root, local, record)
        report_path, report = _verified_report(local, record)
        configuration = record["configuration"]
        validation_error = None
        try:
            validate(local, configuration["libraries"])
        except (KeyError, TypeError, ValueError) as error:
            validation_error = str(error)
        commit_file = local / "git-commit.txt"
        commit = commit_file.read_text().strip() if commit_file.exists() else ""
        signature_file = local / "calibration-signature.json"
        try:
            signature = json.loads(signature_file.read_bytes())
        except (OSError, ValueError):
            signature = None
        prediction_validation = compare_selected_prediction(record, report, signature, validation_error)
        return self.history.update(
            experiment_id, measured=report, measurement_validated=validation_error is None,
            measurement_validation_error=validation_error, result_locations=[str(report_path.parent)],
            remote_git_commit=commit if GIT_COMMIT.fullmatch(commit) else None,
            measured_validation=prediction_validation, measurement_signature=signature,
        )

    def _download(self, root: PurePosixPath, local: Path, record: Record) -> None:
        try:
            raw = self.ssh.run(
                "find", str(root / "runs"), "-mindepth", "1", "-maxdepth", "1", "-type", "d", "-printf", "%f\\0",
            )
        except SSHError as error:
            if error.returncode == 1:
                raise ValueError(f"No MGXBench output directory is available. {error}") from error
            raise
        names = [entry for entry in raw.decode("utf-8", errors="replace").split("\x00") if entry]
        if len(names) != 1 or not RUN_ID.fullmatch(names[0]):
            raise ValueError("No unique MGXBench run directory was found on the remote platform.")
        remote_run = root / "runs" / names[0]
        with tempfile.TemporaryDirectory(dir=local.parent) as temp:
            staging = Path(temp) / "archive"
            local_run = staging / "runs" / names[0]
            local_run.mkdir(parents=True)
            for filename in (*REQUIRED_RESULTS, *OPTIONAL_RESULTS):
                try:
                    contents = self._read_result(remote_run / filename)
                except SSHError as error:
                    if filename in OPTIONAL_RESULTS and error.returncode == 1:
                        continue
                    raise
                (local_run / filename).write_bytes(contents)
            for filename in ("git-commit.txt", "platform.json", "calibration-signature.json"):
                try:
                    contents = self._read_result(root / filename, maximum=131_072)
                except SSHError as error:
                    if error.returncode == 1:
                        continue
                    raise
                (staging / filename).write_bytes(contents)
            _verified_report(staging, record)
            try:
                staging.rename(local)
            except OSError:
                if not local.is_dir():
                    raise


def _verified_report(local: Path, record: Record) -> tuple[Path, Record]:
    reports = list(local.glob("runs/*/benchmark.json"))
    if len(reports) != 1:
        raise ValueError("The local result directory must contain one benchmark.json.")
    try:
        report = json.loads(reports[0].read_bytes())
    except ValueError as error:
        raise ValueError("The retrieved benchmark.json is incomplete or invalid.") from error
    if not isinstance(report, dict) or not isinstance(report.get("command_args"), dict):
        raise ValueError("The retrieved benchmark.json lacks the MGXBench command record.")
    args = report["command_args"]
    configuration = record["configuration"]
    matching_keys = (
        "size", "ranks", "decomposition", "compute_backend", "memory", "libraries", "repeats",
        "warmup", "warmup_mode", "inner_loops", "device_map",
    )
    if any(args.get(key) != configuration[key] for key in matching_keys):
        raise ValueError("The retrieved benchmark configuration differs from the submitted experiment.")
    if configuration["decomposition"] == "2d":
        grid = resolve_grid(configuration["ranks"], configuration.get("grid_rows"), configuration.get("grid_cols"))
        if grid != (args.get("grid_rows"), args.get("grid_cols")) or (configuration.get("summa_bk") or 256) != args.get("summa_bk"):
            raise ValueError("The retrieved SUMMA layout differs from the submitted experiment.")
    if report.get("label") != f"studio-{record['id']}":
        raise ValueError("The retrieved benchmark label differs from the submitted experiment.")
    return reports[0], report


def compare_selected_prediction(record: Record, measured: Record, signature: Record | None,
                                validation_error: str | None) -> Record | None:
    prediction = record.get("predicted")
    if not prediction or not prediction.get("best"):
        return None
    best = prediction["best"]
    unavailable = {"status": "UNAVAILABLE", "selection_regret": None}
    if validation_error is not None:
        return {**unavailable, "reason": "The measured benchmark did not pass validation."}
    if not isinstance(signature, dict) or not signature.get("id") or signature["id"] != best.get("calibration_signature_id"):
        return {**unavailable, "reason": "The live calibration signature does not match the prediction."}
    args = measured["command_args"]
    keys = ("decomposition", "ranks", "compute_backend", "memory")
    compatible = (
        args["size"] == prediction.get("request", {}).get("size")
        and prediction.get("platform") == record["platform"]
        and all(args.get(key) == best.get(key) for key in keys)
    )
    if compatible and args["decomposition"] == "2d":
        compatible = all(args.get(key) == best.get(key) for key in ("grid_rows", "grid_cols", "summa_bk"))
    if not compatible:
        return {**unavailable, "reason": "Workload or execution settings differ from the selected prediction."}
    result = next((row for row in measured["results"] if row["library"] == best["library"]), None)
    if result is None or result.get("execution_path") == "local-gemm":
        return {**unavailable, "reason": "No matching distributed timing is available."}
    measured_s, predicted_s = result.get("mean_s"), best.get("predicted_s")
    if not all(isinstance(value, (int, float)) and value > 0 and math.isfinite(value)
               for value in (measured_s, predicted_s)):
        return {**unavailable, "reason": "A positive observed and predicted timing is required."}
    return {
        "status": "COMPARABLE", "measured_provenance": "MEASURED", "prediction_provenance": best["provenance"],
        "measured_s": measured_s, "predicted_s": predicted_s, "selection_regret": None,
        "absolute_percentage_error": 100.0 * abs(measured_s - predicted_s) / measured_s,
        "predicted_gpu_seconds": best["predicted_gpu_seconds"],
        "measured_gpu_seconds": args["ranks"] * measured_s,
    }
