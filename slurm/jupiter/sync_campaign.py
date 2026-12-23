#!/usr/bin/env python3
"""Import verified JUPITER or JURECA results through an authenticated SSH control connection."""

import argparse
import io
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
SITES = {
    "jupiter": ("boratto1@login.jupiter.fz-juelich.de", "JUPITER-GH200",
                r"/e/scratch/mgx/mgxbench-jupiter-[0-9]{8}\.[A-Za-z0-9]+"),
    "jureca": ("boratto1@jureca.fz-juelich.de", "JURECA-A100",
               r"/p/scratch/paj2636/mgxbench-jureca-[0-9]{8}\.[A-Za-z0-9]+"),
}
CAMPAIGN = re.compile(r"[A-Za-z0-9_.-]+")

INVENTORY = r"""
from pathlib import Path
import json

root = Path(".")
selected = set()
selected.update(root.glob("jobs*.tsv"))
for folder in (root / "logs", root / "baseline" / "slurm"):
    for pattern in ("*.out", "*.err"):
        selected.update(folder.glob(pattern))
for field in ("manifest.json", "campaign-outcomes.csv", "controller.log", "controller-all.json"):
    item = root / "baseline" / field
    if item.is_file():
        selected.add(item)
for state in root.glob("baseline/state/*.json"):
    doc = json.loads(state.read_text())
    if doc.get("report"):
        selected.add(root / "baseline" / doc["report"])
for area in ("predictive", "smoke", "energy", "topology", "ucx"):
    for item in (root / area).rglob("*"):
        if item.is_file() and item.suffix in (".json", ".csv", ".txt", ".sha256", ".gz"):
            if item.name.startswith(".") or item.name in ("command.json", "campaign-environment.json"):
                continue
            selected.add(item)
        if item.is_file() and (item.name == "execution.log" or
                               (area == "ucx" and item.suffix == ".log" and len(item.parts) == 3)):
            selected.add(item)
for item in sorted(selected):
    print(item.as_posix())
"""

ACTIVE = r"""
from pathlib import Path
import fcntl
import json
import subprocess

for name in ("pilot-gate.lock", "controller.lock"):
    path = Path("baseline", name)
    if path.is_file():
        with path.open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                print("active")
                raise SystemExit
tickets = set()
for ledger in Path(".").glob("jobs*.tsv"):
    tickets.update(line.split()[1] for line in ledger.read_text().splitlines() if line.strip())
for submission in Path("baseline/submissions").glob("*.json"):
    tickets.add(json.loads(submission.read_text())["job_id"])
queue = subprocess.check_output(["squeue", "--me", "--noheader", "--format=%A"], text=True)
print("active" if tickets.intersection(queue.split()) else "idle")
"""


def connection(socket, remote, command, platform):
    return ["ssh", "-S", str(socket), "-o", "BatchMode=yes", "-o", "ConnectTimeout=6",
            SITES[platform][0], f"cd {shlex.quote(remote)} && {command}"]


def valid_path(name):
    return name and all(part not in {".", ".."} and CAMPAIGN.fullmatch(part)
                        for part in name.split("/"))


def destination(path, campaign_id, local):
    parts = path.parts
    if parts[0] == "baseline":
        return local / "raw" / campaign_id / Path(*parts[1:])
    if parts[0] in {"smoke", "logs"} or len(parts) == 1:
        return local / "raw" / campaign_id / path
    if parts[:2] == ("predictive", "models"):
        return local / "calibration" / campaign_id / Path(*parts[2:])
    if parts[0] in {"energy", "topology", "ucx"}:
        return local / path
    return local / "predictive" / campaign_id / Path(*parts[1:])


def verify(name, data, platform="jupiter"):
    if PurePosixPath(name).name != "benchmark.json":
        return
    doc = json.loads(data)
    if (doc["command_args"].get("memory_preflight") != "off" or doc.get("offline_memory_estimates") != []
            or doc["environment"].get("user", {}).get("platform") != platform):
        raise ValueError(f"Benchmark lacks explicit {platform}/off evidence: {name}")


def sync(socket, remote, local, platform="jupiter"):
    command = lambda statement: connection(socket, remote, statement, platform)
    listing = subprocess.run(command(f"MGX_CAMPAIGN_PLATFORM={platform} "
                                     "python3 source/slurm/jupiter/baseline_campaign.py status baseline >/dev/null"
                                     " && python3 -"), input=INVENTORY, text=True,
                             capture_output=True, check=True, timeout=120).stdout.splitlines()
    campaign_id = PurePosixPath(remote).name
    copied = 0
    paths = {}
    changing = {"campaign-outcomes.csv", "controller.log", "controller-all.json"}
    for name in listing:
        if not valid_path(name):
            raise ValueError(f"Unexpected campaign path: {name}")
        path = PurePosixPath(name)
        target = destination(path, campaign_id, local)
        if (not target.is_file() or path.name in changing
                or path.suffix in {".tsv", ".log", ".out", ".err"}):
            paths[name] = target
    names = list(paths)
    for start in range(0, len(names), 40):
        group = names[start:start + 40]
        blob = subprocess.run(command("tar -czf - --verbatim-files-from -T -"),
                              input=("\n".join(group) + "\n").encode(), stdout=subprocess.PIPE,
                              check=True, timeout=180).stdout
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as bundle:
            members = bundle.getmembers()
            if any(not member.isfile() for member in members) or {member.name for member in members} != set(group):
                raise ValueError("Unexpected remote tar file list")
            for member in members:
                target = paths[member.name]
                data = bundle.extractfile(member).read()
                verify(member.name, data, platform)
                if target.is_file() and target.read_bytes() == data:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as temporary:
                    pending = Path(temporary.name)
                    temporary.write(data)
                pending.replace(target)
                copied += 1
    return copied


def campaign_idle(socket, remote, platform):
    status = subprocess.run(connection(socket, remote, "python3 -", platform), input=ACTIVE,
                            text=True, capture_output=True, check=True, timeout=60).stdout.strip()
    if status not in {"active", "idle"}:
        raise ValueError(f"Unknown campaign activity: {status}")
    return status == "idle"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote")
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--platform", choices=SITES, default="jupiter")
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--interval", type=float, help="Repeat synchronization at this interval in seconds")
    parser.add_argument("--until-idle", action="store_true", help="Stop after the campaign is idle and synchronized")
    args = parser.parse_args()
    _, directory, pattern = SITES[args.platform]
    if not re.fullmatch(pattern, args.remote):
        parser.error(f"Expected a generated {args.platform} campaign directory")
    local = args.destination or ROOT / "experiments" / directory
    if args.interval is not None and args.interval < 30:
        parser.error("Use a synchronization interval of at least 30 seconds")
    if args.until_idle and args.interval is None:
        parser.error("--until-idle requires --interval")
    while True:
        try:
            idle = args.until_idle and campaign_idle(args.socket, args.remote, args.platform)
            copied = sync(args.socket, args.remote, local, args.platform)
        except (OSError, ValueError, subprocess.SubprocessError, tarfile.TarError) as error:
            if not args.interval:
                raise
            print(f"Synchronization waiting to retry: {error}", flush=True)
        else:
            print(f"Imported {copied} campaign files.", flush=True)
            if idle:
                print("Campaign is idle. Final synchronization completed.", flush=True)
                break
        if not args.interval:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
