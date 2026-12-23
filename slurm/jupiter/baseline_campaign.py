#!/usr/bin/env python3
"""Plan and resume the JUPITER and JURECA baselines in Slurm allocations."""

import argparse
from collections import Counter
from contextlib import contextmanager
import csv
from datetime import datetime
import fcntl
import io
from itertools import product
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time


RANKS = (1, 4, 8, 16, 32, 64)
SIZES = (4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)
DECOMPOSITIONS = ("1d", "2d")
BACKENDS = ("cublas", "cuda")
MEMORIES = ("explicit", "managed", "unified")
STRATEGIES = ("MMM", "NNN", "SSS", "YYY", "CCC", "XXX", "WWW")
GRIDS = {1: (1, 1), 4: (2, 2), 8: (2, 4), 16: (4, 4), 32: (4, 8), 64: (8, 8)}
WAVES = ("pilot", "standard", "extended", "all")
TERMINAL = {"VALIDATED", "SKIPPED", "FAILED", "NO_REPORT"}
RETRYABLE = {"INITIALIZATION_TIMEOUT", "EXECUTION_TIMEOUT", "SLURM_RESOURCE_UNAVAILABLE", "NO_REPORT"}
PLATFORM = os.environ.get("MGX_CAMPAIGN_PLATFORM", "jupiter")
GPU_MODEL = {"jupiter": "GH200", "jureca": "A100"}[PLATFORM]
LABEL = f"{PLATFORM}-baseline-preflight-off"
WARMUP = 1
REPEATS = 1
MAX_ATTEMPTS = 2


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(data)
    temporary.replace(path)


def save(path, data):
    atomic(path, json.dumps(data, indent=2, sort_keys=True) + "\n")


def read(path):
    return json.loads(path.read_text())


@contextmanager
def exclusive(path, *, required=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if required:
                raise ValueError(f"Already active: {path.name}") from None
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def node_count(ranks):
    return (ranks + 3) // 4


def cases():
    for ranks, size, decomposition, backend, memory, library in product(
            RANKS, SIZES, DECOMPOSITIONS, BACKENDS, MEMORIES, STRATEGIES):
        # JURECA's archived campaign covers this complete cuBLAS/explicit cohort.
        if (PLATFORM == "jureca" and ranks <= 16 and size <= 32768
                and backend == "cublas" and memory == "explicit"):
            continue
        pilot_backend = "cuda" if PLATFORM == "jureca" else "cublas"
        pilot = size == 4096 and backend == pilot_backend and memory == "explicit" and library in STRATEGIES[:3]
        wave = "pilot" if pilot else "standard" if size <= 32768 else "extended"
        yield {
            "id": f"gpu{ranks}-n{size}-{decomposition}-{backend}-{memory}-{library}",
            "ranks": ranks, "nodes": node_count(ranks), "gpus_per_node": min(ranks, 4),
            "size": size, "decomposition": decomposition, "backend": backend, "memory": memory,
            "strategy": library, "wave": wave,
        }


def expected_manifest():
    return {
        "schema": 1,
        "platform": PLATFORM,
        "memory_preflight": "off",
        "warmup_mode": "external",
        "warmup": WARMUP,
        "repeats": REPEATS,
        "cases": list(cases()),
    }


def plan(root):
    path = root / "manifest.json"
    with exclusive(root / "plan.lock"):
        if not path.exists():
            save(path, expected_manifest())
        load_manifest(root)
    print(path)


def load_manifest(root):
    manifest = read(root / "manifest.json")
    if manifest != expected_manifest():
        raise ValueError(f"Manifest differs from the frozen {PLATFORM} baseline protocol")
    return manifest["cases"]


def selected(manifest, ranks=None, wave="all"):
    return [case for case in manifest if (ranks is None or case["ranks"] == ranks)
            and (wave == "all" or case["wave"] == wave
                 or wave == "standard" and case["wave"] == "pilot")]


def state_path(root, case):
    return root / "state" / f"{case['id']}.json"


def observed(root, case):
    path = state_path(root, case)
    return read(path) if path.is_file() else None


def summary(root):
    records = []
    counts = Counter()
    dimensions = Counter()
    for case in load_manifest(root):
        state = observed(root, case) or {}
        status = state.get("status", "PENDING")
        counts[status] += 1
        dimensions[case["ranks"], status] += 1
        records.append({**case, "status": status, "attempts": state.get("attempt", 0),
                        "reason": state.get("reason"), "failure_category": state.get("failure_category"),
                        "report": state.get("report"), "job_id": state.get("job_id")})
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
    atomic(root / "campaign-outcomes.csv", output.getvalue())
    print(json.dumps({"target": len(records), "status": counts,
                      "by_ranks": {ranks: {status: count for (rank, status), count in dimensions.items()
                                          if rank == ranks} for ranks in RANKS}}, indent=2))


def reports(root):
    for case in load_manifest(root):
        state = observed(root, case)
        if state and state["status"] == "VALIDATED":
            print(state["report"])


def inspect_report(report, case, job):
    args = report["command_args"]
    expected = {
        "decomposition": case["decomposition"], "ranks": case["ranks"], "size": case["size"],
        "compute_backend": case["backend"], "memory": case["memory"], "libraries": [case["strategy"]],
        "memory_preflight": "off", "warmup_mode": "external", "warmup": WARMUP, "repeats": REPEATS,
        "device_map": "local", "single_gpu_fast_path": "off", "inner_loops": 1,
    }
    if case["decomposition"] == "2d":
        rows, columns = GRIDS[case["ranks"]]
        expected.update(grid_rows=rows, grid_cols=columns, summa_bk=256)
    if any(args.get(key) != value for key, value in expected.items()) or report["offline_memory_estimates"] != []:
        raise ValueError("Report does not match the baseline protocol")
    environment = report["environment"]["user"]
    if (environment.get("platform") != PLATFORM or environment.get("allocation_id") != job
            or environment.get("expected_nodes") != case["nodes"]
            or environment.get("expected_gpus_per_node") != case["gpus_per_node"]):
        raise ValueError(f"Report does not match the {PLATFORM} allocation")
    scored = [(status, row) for key, status in (("results", "VALIDATED"), ("skipped", "SKIPPED"),
                                               ("failures", "FAILED")) for row in report[key]]
    if len(scored) != 1 or scored[0][1]["library"] != case["strategy"]:
        raise ValueError("Report does not account for the requested communication strategy")
    status, row = scored[0]
    if status == "VALIDATED":
        samples = row["samples_s"]
        runs = row["runs"]
        if (row["validated"] is not True or len(samples) != REPEATS or len(runs) != REPEATS
                or any(item["validated"] is not True for item in runs)
                or any(not math.isfinite(value) or value <= 0 for value in [row["mean_s"], *samples])):
            raise ValueError("Invalid benchmark timing or validation record")
    return {"status": status, "failure_category": row.get("failure_category"),
            "reason": row.get("failure_reason") or row.get("error")}


def per_launch_deadline(size):
    return {4096: 150, 8192: 180, 16384: 240, 32768: 360,
            65536: 600, 131072: 1200, 262144: 1800, 524288: 2400}[size]


def benchmark_command(args, case, destination, allocation, time_limit):
    launcher = os.environ.get("MGX_JUPITER_LAUNCHER_ARGS", "--mpi=pspmix")
    gpu_binding = " --gpus-per-task=1" if PLATFORM == "jupiter" else ""
    command = [
        sys.executable, "-u", str(args.source / "benchmark.py"),
        "--decomposition", case["decomposition"], "--size", str(case["size"]),
        "--ranks", str(case["ranks"]), "--libraries", case["strategy"],
        "--compute-backend", case["backend"], "--memory", case["memory"],
        "--memory-preflight", "off", "--warmup-mode", "external", "--warmup", str(WARMUP),
        "--repeats", str(REPEATS), "--single-gpu-fast-path", "off",
        "--launcher", "srun",
        f"--launcher-args={launcher} --nodes={case['nodes']} --ntasks-per-node={case['gpus_per_node']}"
        f"{gpu_binding} --distribution=block:block",
        "--timeout-policy", "fixed", "--timeout", str(time_limit),
        "--build-dir", str(args.build_dir), "--output", str(destination),
        "--environment", str(allocation), "--label", LABEL,
    ]
    if case["decomposition"] == "2d":
        rows, columns = GRIDS[case["ranks"]]
        command += ["--grid-rows", str(rows), "--grid-cols", str(columns), "--summa-bk", "256"]
    if args.host_memory_mib is not None:
        command.extend(("--max-host-memory-mib", str(args.host_memory_mib)))
    return command


def recover_outcome(root, case, destination, attempt, job, code):
    paths = list(destination.glob("runs/*/benchmark.json"))
    result = {"status": "NO_REPORT", "failure_category": "NO_REPORT", "reason": f"No report, benchmark exit {code}"}
    path = None
    if len(paths) == 1:
        path = paths[0]
        try:
            result = inspect_report(read(path), case, job)
        except (OSError, KeyError, TypeError, ValueError) as error:
            result["reason"] = f"Unreadable or mismatched report: {error}"
    if result.get("failure_category") in RETRYABLE and attempt < MAX_ATTEMPTS:
        result["status"] = "RETRY_PENDING"
    result.update(attempt=attempt, job_id=job, report=str(path.relative_to(root)) if path else None)
    save(state_path(root, case), result)
    print(case["id"], result["status"], result.get("failure_category") or "", flush=True)
    return result


def previous_attempts(root, case):
    reference = root / "runs" / case["id"]
    return sorted((int(path.name.split("-")[1]), path) for path in reference.glob("attempt-*")
                  if re.fullmatch(r"attempt-\d+", path.name))


def run_case(root, args, case, allocation, job, time_limit):
    attempt = 1 + max((index for index, _ in previous_attempts(root, case)), default=0)
    destination = root / "runs" / case["id"] / f"attempt-{attempt:03d}"
    destination.mkdir(parents=True)
    command = benchmark_command(args, case, destination, allocation, time_limit)
    save(destination / "command.json", {"command": command, "job_id": job})
    with (destination / "execution.log").open("w") as log:
        code = subprocess.run(command, cwd=args.source, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
    recover_outcome(root, case, destination, attempt, job, code)


def reconcile(root, case):
    state = observed(root, case)
    attempts = previous_attempts(root, case)
    if attempts:
        attempt, path = attempts[-1]
        if attempt > (state or {}).get("attempt", 0):
            command = path / "command.json"
            recorded_job = read(command)["job_id"] if command.is_file() else "interrupted before launch"
            return recover_outcome(root, case, path, attempt, recorded_job, "interrupted")
    return state


def require_allocation(args):
    job = os.environ.get("SLURM_JOB_ID")
    nodes, per_node = node_count(args.ranks), min(args.ranks, 4)
    if not job or os.environ.get("SLURM_NNODES") != str(nodes) or os.environ.get("SLURM_NTASKS") != str(args.ranks):
        raise ValueError("Worker requires a Slurm allocation matching the selected rank count")
    gpu_count = os.environ.get("SLURM_GPUS_ON_NODE")
    if gpu_count and gpu_count != str(per_node):
        raise ValueError("Allocation GPUs per node differ from the manifest")
    for name in ("mm_1d", "mm_2d"):
        if not os.access(args.build_dir / name, os.X_OK):
            raise ValueError(f"Missing benchmark binary: {args.build_dir / name}")
    result = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                            text=True, capture_output=True, check=True, timeout=30)
    devices = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if len(devices) < per_node or not all(GPU_MODEL in device.upper() for device in devices):
        raise ValueError(f"Allocation did not identify NVIDIA {GPU_MODEL} devices")
    return job, nodes, per_node, devices


def work(root, args):
    job, nodes, per_node, devices = require_allocation(args)
    allocation = root / "allocations" / f"{job}.json"
    save(allocation, {"platform": PLATFORM, "allocation_id": job, "expected_nodes": nodes,
                      "expected_gpus_per_node": per_node, "physical_gpu_inventory": devices,
                      "wave": args.wave, "partition": os.environ.get("SLURM_JOB_PARTITION")})
    end = int(os.environ.get("SLURM_JOB_END_TIME", "0"))
    if not end:
        job_info = subprocess.run(["scontrol", "show", "job", "-o", job], text=True,
                                  capture_output=True, check=True, timeout=30)
        match = re.search(r"\bEndTime=(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})\b", job_info.stdout)
        if match:
            end = int(datetime.fromisoformat(match[1]).timestamp())
    if end <= time.time():
        raise ValueError("Allocation does not expose a usable SLURM_JOB_END_TIME")
    rows = selected(load_manifest(root), args.ranks, args.wave)
    with exclusive(root / "locks" / f"ranks-{args.ranks}.lock"):
        completed = 0
        for case in rows:
            current = reconcile(root, case)
            if current and (current["status"] in TERMINAL or current.get("job_id") == job):
                continue
            time_limit = per_launch_deadline(case["size"])
            needed = (WARMUP + REPEATS) * time_limit + 70
            if end - time.time() < needed:
                print("Deferred remaining cases because of Slurm walltime", flush=True)
                break
            run_case(root, args, case, allocation, job, time_limit)
            completed += 1
            if args.max_cases is not None and completed >= args.max_cases:
                break
        print(f"Allocation {job} attempted {completed} configurations", flush=True)


def validate_source(args):
    if not (args.source / "benchmark.py").is_file():
        raise ValueError(f"Missing benchmark.py in {args.source}")
    if args.host_memory_mib is not None and args.host_memory_mib < 1:
        raise ValueError("Host memory budget must be positive")
    if args.max_cases is not None and args.max_cases < 1:
        raise ValueError("Case budget must be positive")


def submit(root, args):
    validate_source(args)
    candidates = selected(load_manifest(root), args.ranks, args.wave)
    pending = [case for case in candidates if (observed(root, case) or {}).get("status") not in TERMINAL]
    if not pending:
        print("No pending cases for this selection")
        return None
    if args.cpus_per_task < 1:
        raise ValueError("CPUs per task must be positive")
    if not args.dry_run:
        if not all(os.access(args.build_dir / name, os.X_OK) for name in ("mm_1d", "mm_2d")):
            raise ValueError(f"Compile both benchmarks before submitting: {args.build_dir}")
        if args.env_script and not args.env_script.is_file():
            raise ValueError(f"Missing campaign environment script: {args.env_script}")
    per_node = min(4, args.ranks)
    script = Path(__file__).resolve().with_name("baseline_job.sh")
    logs = root / "slurm"
    logs.mkdir(exist_ok=True)
    command = [
        "sbatch", "--parsable", f"--account={args.account}", f"--partition={args.partition}",
        f"--time={args.time}", f"--job-name=mgx-{PLATFORM}-{args.wave}-{args.ranks}",
        f"--nodes={node_count(args.ranks)}", f"--ntasks={args.ranks}", f"--ntasks-per-node={per_node}",
        f"--gres=gpu:{per_node}", "--gpus-per-task=1", f"--cpus-per-task={args.cpus_per_task}",
        f"--output={logs}/%j.out", f"--error={logs}/%j.err",
    ]
    if args.qos:
        command.append(f"--qos={args.qos}")
    if args.memory:
        command.append(f"--mem={args.memory}")
    worker = [str(script), str(args.source), str(root), str(args.build_dir), str(args.ranks), args.wave,
              str(args.env_script.resolve()) if args.env_script else "-"]
    if args.host_memory_mib is not None:
        worker.extend(("--host-memory-mib", str(args.host_memory_mib)))
    if args.max_cases is not None:
        worker.extend(("--max-cases", str(args.max_cases)))
    command += worker
    if args.dry_run:
        import shlex
        print(shlex.join(command))
        return None
    with exclusive(root / "submission.lock"):
        result = subprocess.run(command, text=True, capture_output=True, check=True)
        ticket = result.stdout.strip()
        job = ticket.split(";", 1)[0]
        if not re.fullmatch(r"\d+", job):
            raise ValueError(f"Unrecognized Slurm submission response: {ticket}")
        save(root / "submissions" / f"{job}.json", {
            "job_id": job, "ranks": args.ranks, "wave": args.wave, "command": command,
            "submitted_at_epoch": time.time(), "scheduler": getattr(args, "scheduler", None),
            "attempts_before_job": getattr(args, "attempts_before_job", None),
        })
        print(ticket)
        return job


def active_jobs():
    result = subprocess.run(["squeue", "--noheader", "--me", "--format=%A"], capture_output=True,
                            text=True, check=True, timeout=30)
    return {line.strip().split("_", 1)[0] for line in result.stdout.splitlines() if line.strip()}


def totals(root, manifest, ranks, wave):
    cases = selected(manifest, ranks, wave)
    states = [observed(root, case) or {} for case in cases]
    return {
        "pending": sum(state.get("status") not in TERMINAL for state in states),
        "attempts": sum(state.get("attempt", 0) for state in states),
    }


def controller(root, args):
    if args.max_active < 1 or args.poll < 5 or args.max_allocations < 1:
        raise ValueError("Job and allocation limits must be positive; poll interval must be at least 5 seconds")
    baseline = root / f"controller-{args.wave}.json"
    manifest = load_manifest(root)
    with exclusive(root / "controller.lock"):
        state = read(baseline) if baseline.is_file() else {
            "waiting": {}, "stalled": {}, "allocations": 0, "seen_submissions": [],
        }
        seen = set(state.setdefault("seen_submissions", list(state["waiting"])))
        args.scheduler = baseline.name
        for path in sorted((root / "submissions").glob("*.json")):
            ticket = read(path)
            job = ticket["job_id"]
            if ticket.get("scheduler") != args.scheduler or job in seen:
                continue
            state["waiting"][job] = {"ranks": ticket["ranks"], "attempts": ticket["attempts_before_job"]}
            state["seen_submissions"].append(job)
            state["allocations"] += 1
        save(baseline, state)
        while True:
            try:
                active = active_jobs()
            except (OSError, subprocess.SubprocessError) as error:
                print(f"Slurm temporarily unavailable: {error}", flush=True)
                time.sleep(args.poll)
                continue
            for job, recorded in list(state["waiting"].items()):
                if job in active:
                    continue
                ranks = recorded["ranks"]
                actual = totals(root, manifest, ranks, args.wave)
                key = str(ranks)
                # Do not submit indefinitely after a module/build/launcher failure or unusable walltime.
                made_progress = actual["attempts"] > recorded["attempts"]
                state["stalled"][key] = 0 if made_progress else state["stalled"].get(key, 0) + 1
                del state["waiting"][job]
                save(baseline, state)
            outstanding = {ranks: totals(root, manifest, ranks, args.wave) for ranks in args.rank_options}
            if not any(status["pending"] for status in outstanding.values()) and not state["waiting"]:
                print("All selected configurations have a recorded outcome", flush=True)
                summary(root)
                return
            waiting_ranks = {recorded["ranks"] for recorded in state["waiting"].values()}
            ready = [ranks for ranks, status in outstanding.items() if status["pending"] and ranks not in waiting_ranks
                     and state["stalled"].get(str(ranks), 0) < 2]
            if not state["waiting"] and (not ready or state["allocations"] >= args.max_allocations):
                print("Controller paused with outstanding cases. Review Slurm logs and the allocation limit.", flush=True)
                summary(root)
                return
            for ranks in ready[:max(0, args.max_active - len(active))]:
                if state["allocations"] >= args.max_allocations:
                    break
                args.ranks = ranks
                args.attempts_before_job = outstanding[ranks]["attempts"]
                submitted = submit(root, args)
                if submitted:
                    state["waiting"][submitted] = {"ranks": ranks, "attempts": args.attempts_before_job}
                    state["seen_submissions"].append(submitted)
                    state["allocations"] += 1
                    save(baseline, state)
            time.sleep(args.poll)


def workload_options(parser, *, fixed_ranks=True):
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path)
    if fixed_ranks:
        parser.add_argument("--ranks", type=int, required=True, choices=RANKS)
    parser.add_argument("--wave", choices=WAVES, required=True)
    parser.add_argument("--max-cases", type=int)
    parser.add_argument("--host-memory-mib", type=int)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    for verb in ("plan", "status", "reports", "work", "submit", "controller"):
        sub = modes.add_parser(verb)
        sub.add_argument("root", type=Path)
        if verb in ("work", "submit", "controller"):
            workload_options(sub, fixed_ranks=verb != "controller")
        if verb in ("submit", "controller"):
            sub.add_argument("--account", required=True)
            sub.add_argument("--partition", required=True)
            sub.add_argument("--time", required=True)
            sub.add_argument("--cpus-per-task", default=8, type=int)
            sub.add_argument("--qos")
            sub.add_argument("--memory")
            sub.add_argument("--env-script", type=Path)
            sub.set_defaults(dry_run=False)
        if verb == "submit":
            sub.add_argument("--dry-run", action="store_true")
        if verb == "controller":
            sub.add_argument("--rank-options", type=int, nargs="+", choices=RANKS, default=RANKS)
            sub.add_argument("--max-active", type=int, default=1)
            sub.add_argument("--max-allocations", type=int, required=True)
            sub.add_argument("--poll", type=int, default=45)
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        if args.mode in ("work", "submit", "controller"):
            args.source = args.source.resolve()
            args.build_dir = args.build_dir.resolve() if args.build_dir else args.source / "build"
            validate_source(args)
        if args.mode == "plan":
            plan(root)
        elif args.mode == "status":
            summary(root)
        elif args.mode == "reports":
            reports(root)
        elif args.mode == "work":
            work(root, args)
        elif args.mode == "controller":
            controller(root, args)
        else:
            submit(root, args)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        details = getattr(error, "stderr", "")
        parser.exit(1, f"{error}\n{details}" if details else f"{error}\n")


if __name__ == "__main__":
    main()
