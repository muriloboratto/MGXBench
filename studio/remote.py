"""SSH profiles, remote inventory, and Slurm admission checks."""

from __future__ import annotations

import re
import shlex
import uuid
from dataclasses import dataclass, fields
from pathlib import Path

from studio.slurm import SITE_RUNTIMES, TOKEN, absolute_remote_path, render_script, runtime_setup, slurm_duration
from studio.history import studio_home
from studio.ssh import OpenSSH, SSHError


@dataclass(frozen=True)
class ConnectionProfile:
    platform: str
    hostname: str = ""
    ssh_alias: str = ""
    ssh_username: str = ""
    ssh_port: int | None = None
    ssh_control_path: str | None = None
    remote_repository: str = ""
    remote_working_directory: str | None = None
    account: str = ""
    partition: str = ""
    qos: str = ""
    walltime: str = "00:20:00"
    gpus: int = 4
    sampling_interval: float = 1.0
    sampling_interval: float = 1.0
    modules: tuple[str, ...] | None = None
    python_executable: str = "python3"
    environment_file: str | None = None

    def ssh_connection(self) -> OpenSSH:
        return OpenSSH(self.ssh_alias or self.hostname, username=self.ssh_username,
                       port=self.ssh_port, control_path=self.ssh_control_path)


def load_profile(platform: str, path: Path | None = None) -> ConnectionProfile:
    import yaml

    if platform not in SITE_RUNTIMES:
        raise ValueError("Select a supported Studio platform.")
    local_profile = studio_home() / "profiles" / f"{platform}.yaml"
    if path:
        source = Path(path)
    elif local_profile.is_file():
        source = local_profile
    else:
        source = Path(__file__).parent / "profiles" / f"{platform}.yaml"
    try:
        values = yaml.safe_load(source.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid SSH profile in {source.name}.") from error
    allowed = {field.name for field in fields(ConnectionProfile)}
    if not isinstance(values, dict) or values.keys() - allowed or values.get("platform") != platform:
        raise ValueError("The SSH profile must identify this platform and contain only supported fields.")
    for name in ("hostname", "ssh_alias", "ssh_username", "remote_repository", "account", "partition", "qos",
                 "walltime", "python_executable"):
        if name in values and not isinstance(values[name], str):
            raise ValueError(f"Profile field {name} must be text.")
    for name in ("ssh_control_path", "remote_working_directory", "environment_file"):
        if values.get(name) is not None and not isinstance(values[name], str):
            raise ValueError(f"Profile field {name} must be text.")
    if "gpus" in values and (type(values["gpus"]) is not int or not 1 <= values["gpus"] <= 64):
        raise ValueError("The profile GPU count must be between 1 and 64.")
    if values.get("ssh_port") is not None and (type(values["ssh_port"]) is not int or not 1 <= values["ssh_port"] <= 65535):
        raise ValueError("The profile SSH port must be between 1 and 65535.")
    if "sampling_interval" in values and (type(values["sampling_interval"]) not in (int, float)
                                          or not .5 <= values["sampling_interval"] <= 1.0):
        raise ValueError("The profile sampling interval must be between 0.5 and 1.0 seconds.")
    if values.get("modules") is not None:
        if not isinstance(values["modules"], list) or not all(isinstance(item, str) for item in values["modules"]):
            raise ValueError("Module names must be a YAML list.")
        values["modules"] = tuple(values["modules"])
    return ConnectionProfile(**values)


def _decode(raw):
    return raw.decode("utf-8", errors="replace").strip()


def _optional(ssh, warnings, *args, stdin=b""):
    try:
        return _decode(ssh.run(*args, stdin=stdin))
    except SSHError as error:
        if error.returncode in (None, 255):
            raise
        warnings.append(f"{args[0]}: {error}")
        return ""


def parse_partitions(text):
    partitions = []
    for line in text.splitlines():
        columns = [item.strip() for item in line.split("|")]
        if len(columns) != 5 or not columns[3].isdigit():
            continue
        name, state, walltime, nodes, gres = columns
        counts = [int(count) for count in re.findall(r"(?:^|,)gpu(?::[\w.-]+)?:(\d+)", gres)]
        partitions.append({
            "name": name.rstrip("*"), "available": state == "up", "state": state, "walltime": walltime,
            "nodes": int(nodes), "gres": gres, "gpus_per_node": sum(counts) if counts else None,
        })
    return partitions


def parse_associations(text):
    associations = []
    for line in text.splitlines():
        columns = [item.strip() for item in line.split("|")]
        if len(columns) >= 3 and TOKEN.fullmatch(columns[0]):
            account, partition, qos = columns[:3]
            associations.append({
                "account": account, "partition": partition, "qos": qos.split(",") if qos else [],
                "default_qos": columns[3] if len(columns) > 3 else "",
            })
    return associations


def _test(ssh, predicate, path):
    try:
        ssh.run("test", predicate, path)
    except SSHError as error:
        if error.returncode != 1:
            raise
        return False
    return True


def discover(ssh, remote_repository="", *, config=None):
    """Read scheduler and checkout facts without starting work on the cluster."""
    warnings = []
    username = _decode(ssh.run("whoami"))
    if not TOKEN.fullmatch(username):
        raise ValueError("Could not identify the authenticated remote user.")
    if getattr(ssh, "username", "") and username != ssh.username:
        raise ValueError("Remote user differs from the SSH profile.")
    hostname = _decode(ssh.run("hostname"))
    slurm_version = ssh.validate()
    commands = _optional(ssh, warnings, "bash", "-s", stdin=b"""
for tool in sbatch squeue scontrol sacct sinfo sacctmgr git; do
  command -v "$tool" >/dev/null 2>&1 && echo "$tool"
done
exit 0
""").splitlines()
    partitions = parse_partitions(_optional(
        ssh, warnings, "sinfo", "--noheader", "--format=%P|%a|%l|%D|%G",
    ))
    associations = parse_associations(_optional(
        ssh, warnings, "sacctmgr", "-nP", "show", "assoc", "where", f"user={username}",
        "format=Account,Partition,QOS,DefaultQOS",
    ))
    repo = str(absolute_remote_path(remote_repository, "MGXBench checkout")) if remote_repository else ""
    repository_found = _test(ssh, "-f", repo + "/benchmark.py") if repo else False
    if config is not None and getattr(config, "working_directory", None):
        working_directory_found = _test(ssh, "-w", config.working_directory)
    else:
        working_directory_found = None
    if associations:
        permitted = {association["partition"] for association in associations}
        authorized_partitions = [
            partition for partition in partitions if "" in permitted or partition["name"] in permitted
        ]
    else:
        authorized_partitions = []
    return {
        "username": username, "hostname": hostname, "slurm_version": slurm_version,
        "commands": commands, "partitions": partitions, "associations": associations,
        "authorized_partitions": authorized_partitions, "remote_repository": repo,
        "repository_found": repository_found, "working_directory_found": working_directory_found,
        "warnings": warnings,
    }


def _validate_inventory(inventory, request):
    if not inventory["repository_found"]:
        raise ValueError("The configured checkout does not contain benchmark.py.")
    if not inventory["working_directory_found"]:
        raise ValueError("The configured remote working directory is missing or not writable.")
    matches = [row for row in inventory["partitions"] if row["name"] == request.partition and row["available"]]
    if inventory["partitions"] and not matches:
        raise ValueError("The requested partition is unavailable in the remote scheduler inventory.")
    capacities = [row["gpus_per_node"] for row in matches if row["gpus_per_node"] is not None]
    if capacities and request.gpus_per_node > max(capacities):
        raise ValueError("The requested GPUs per node exceed published partition capacity.")
    eligible = sum(row["nodes"] for row in matches if row["gpus_per_node"] is not None
                   and row["gpus_per_node"] >= request.gpus_per_node)
    if capacities and request.nodes > eligible:
        raise ValueError("The requested node count exceeds published partition capacity.")
    limits = [limit for row in matches if (limit := slurm_duration(row["walltime"])) is not None]
    if limits and slurm_duration(request.walltime) > max(limits):
        raise ValueError("The requested walltime exceeds the partition limit.")
    associations = inventory["associations"]
    matching = [row for row in associations if row["account"] == request.account
                and row["partition"] in ("", request.partition)]
    if associations and not matching:
        raise ValueError("The configured account has no visible association with the partition.")
    allowed_qos = {qos for association in matching for qos in association["qos"]}
    if request.qos and allowed_qos and request.qos not in allowed_qos:
        raise ValueError("The requested QoS is outside the visible account association.")


def validate_configuration(ssh, request, *, experiment_id=None, reviewed_script=None):
    """Validate a fixed recipe with read-only checks and the Slurm test-only mode."""
    inventory = discover(ssh, request.remote_repository, config=request)
    _validate_inventory(inventory, request)
    launcher = request.runtime.launcher[1]
    binary = "mm_1d" if request.decomposition == "1d" else "mm_2d"
    energy_support = ()
    if request.sweep_sizes:
        energy_support = (shlex.join((
            request.python_executable, "-c",
            "import sys\n"
            "import benchmark\n"
            "if getattr(benchmark, 'SWEEP_LAUNCHER_WINDOWS', None) != 1:\n"
            "    sys.exit('The configured remote checkout lacks sweep instrumentation. "
            "Update the checkout or choose an instrumented MGXBench directory in Settings.')",
        )),)
    runtime = "\n".join((
        "set -eo pipefail",
        "cd -- " + shlex.quote(request.remote_repository),
        *runtime_setup(request),
        "test -x " + shlex.quote("build/" + binary),
        *energy_support,
        shlex.join((launcher, "--version")) + " >&2",
        shlex.join((request.python_executable, "benchmark.py", "--help")),
    ))
    cli = _decode(ssh.run("bash", "-s", stdin=runtime.encode("utf-8")))
    required = {"--decomposition", "--size", "--ranks", "--libraries", "--compute-backend", "--memory",
                "--warmup", "--repeats", "--output"}
    if request.decomposition == "2d":
        required.update(("--grid-rows", "--grid-cols"))
    if request.live_monitoring:
        required.update(("--memory-preflight", "--preflight-only", "--memory-report"))
    if missing := sorted(flag for flag in required if not re.search(r"(?<![\w-])" + flag + r"(?![\w-])", cli)):
        raise ValueError("The remote benchmark CLI lacks: " + ", ".join(missing))
    script = render_script(request, experiment_id or uuid.uuid4().hex)
    if reviewed_script is not None and reviewed_script != script:
        raise ValueError("The current configuration differs from the reviewed script.")
    admission = _decode(ssh.run("sbatch", "--test-only", f"--chdir={request.working_directory}",
                                stdin=script.encode("utf-8")))
    checks = {
        "remote_checkout": "Verified",
        "launcher": launcher,
        "compiled_executable": binary,
        "gpu_inventory": "Runtime UUID and model probe is required on the assigned node.",
        "memory_preflight": "Strict native preflight will run in the allocation." if request.live_monitoring
        else "Uses the reviewed benchmark settings.",
        "scheduler": "Slurm accepted the test-only admission request.",
    }
    if request.sweep_sizes:
        checks["sweep"] = "Launcher-window reporting verified; GPU power coverage is checked after execution."
    return {
        "discovery": inventory, "cli_verified": True, "scheduler_validated": True,
        "scheduler_response": admission, "quota_status": "Slurm test-only accepted; quota balance not exposed.",
        "checks": checks,
    }
