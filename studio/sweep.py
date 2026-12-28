"""Retrieve a single-allocation sweep and rank its measured configurations."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

from autotuning.energy import integrate_gpu_power
from autotuning.resource_selection import ranked_candidates
from configuration.grid import resolve_grid
from studio.history import studio_home
from studio.live import archive_events, event_files, read_events
from studio.slurm import GIT_COMMIT, _log_paths, _verified_report
from studio.ssh import SSHError

ENERGY_SCOPE = "GPU-only energy during validated MPI launches, including launch and cleanup"


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _strategy_energy(repetitions, traces, devices, interval, *, wall_clock_error=None):
    windows = []
    for event in sorted(repetitions, key=lambda row: row["iteration"]):
        start, end = event.get("launcher_start_monotonic_s"), event.get("launcher_end_monotonic_s")
        if wall_clock_error is not None:
            wall_start, wall_end = event.get("launcher_start_wall_s"), event.get("launcher_end_wall_s")
            if not all(_finite(value) for value in (start, end, wall_start, wall_end)) or abs(
                (wall_end - wall_start) - (end - start)
            ) > wall_clock_error + 0.01:
                return None, {"reason": "The launcher wall clock disagrees with its monotonic clock."}
            start, end = wall_start, wall_end
        if not (_finite(start) and _finite(end) and start < end and event.get("attempts") == 1):
            return None, {"reason": "An aligned, unretried launcher window is required for every repetition."}
        if windows and start < windows[-1][1]:
            return None, {"reason": "Launcher windows overlap."}
        windows.append((start, end))
    if not devices:
        return None, {"reason": "Allocated device UUIDs are unavailable."}
    integrated = []
    try:
        for start, end in windows:
            result = integrate_gpu_power(traces, devices, start, end, max_sample_gap_s=2.5 * interval)
            if any(device["samples_in_window"] < 1 for device in result["devices"].values()):
                raise ValueError("Every GPU needs an in-window power sample for each repetition.")
            integrated.append(result)
    except ValueError as error:
        return None, {"covered_repetitions": len(integrated), "reason": str(error)}
    return statistics.mean(row["gpu_energy_j"] for row in integrated), {
        "scope": ENERGY_SCOPE, "coverage": "all validated repetitions",
        "method": "trapezoidal-linear-interpolation", "sampling_interval_s": interval,
        "max_allowed_sample_gap_s": 2.5 * interval, "gpu_count": len(devices),
        "repetitions": len(integrated), "window_duration_s": sum(end - start for start, end in windows),
        "samples_in_windows": sum(device["samples_in_window"] for row in integrated for device in row["devices"].values()),
        "max_sample_gap_s": max(device["max_sample_gap_s"] for row in integrated for device in row["devices"].values()),
        "joules_by_repetition": [row["gpu_energy_j"] for row in integrated],
        "cross_node_clock_error_bound_s": wall_clock_error,
    }


OBJECTIVE_WEIGHTS = {"time": 0.4, "energy": 0.4, "pareto": 0.2}


def _objectives(points, gpu_count):
    measured = [{**point, "gpu_seconds": point["median_s"] * gpu_count}
                for point in points if point["status"] == "MEASURED"]
    if not measured:
        return None
    candidates = [{
        "library": point["strategy"], "calibration_file": point.get("source", ""),
        "predicted_s": point["median_s"], "predicted_gpu_seconds": point["gpu_seconds"],
        "predicted_gpu_energy_j": point["gpu_energy_j"], "point": point,
    } for point in measured]
    fastest = ranked_candidates(candidates, "time")[0]["point"]
    ordered = ranked_candidates(candidates, "pareto", pareto_policy="balanced")
    frontier = [row["point"] for row in ordered if row["pareto_optimal"]]
    efficient = None
    weighted = []
    if len(candidates) > 1 and all(row["predicted_gpu_energy_j"] is not None for row in candidates):
        efficient = ranked_candidates(candidates, "energy")[0]["point"]
        fields = ("median_s", "gpu_energy_j", "gpu_seconds")
        bounds = {field: (min(p[field] for p in measured), max(p[field] for p in measured)) for field in fields}
        for point in measured:
            costs = {field: (point[field] - low) / (high - low) if high > low else 0.0
                     for field, (low, high) in bounds.items()}
            components = {"time": costs["median_s"], "energy": costs["gpu_energy_j"],
                          "pareto": (costs["median_s"] + costs["gpu_seconds"]) / 2}
            score = sum(OBJECTIVE_WEIGHTS[key] * cost for key, cost in components.items())
            weighted.append({**point, "weighted_score": score, "objective_costs": components})
        weighted.sort(key=lambda point: (point["weighted_score"], point["median_s"], point["strategy"]))
    return {
        "effective_memory": "explicit", "measured_strategies": len(measured),
        "time_optimal": fastest, "energy_optimal": efficient, "pareto_balanced": frontier[0],
        "frontier": frontier, "weighted_rank": weighted,
        "recommended": weighted[0] if weighted else None,
    }


def _gpu_links(topology: str) -> list[dict]:
    """Read hardware links from the archived nvidia-smi topology matrix."""
    names = []
    links = []
    for line in topology.splitlines():
        fields = re.sub(r"\x1b\[[0-9;]*m", "", line).split()
        if not fields:
            continue
        if not names:
            names = [name for name in fields if re.fullmatch(r"GPU[0-9]+", name)]
            continue
        source, *values = fields
        if source not in names or len(values) < len(names):
            continue
        for i, (target, connection) in enumerate(zip(names, values)):
            if source == target and connection == "X":
                for peer, link in zip(names[i + 1:], values[i + 1:]):
                    if re.fullmatch(r"NV[0-9]+|SYS|NODE|PHB|PXB|PIX", link):
                        links.append({"source": source, "target": peer, "label": link})
                break
    return links


def sweep_advice(analysis, configuration, topology=""):
    """Refresh derived objectives from existing measurements, including archived sweeps."""
    gpu_count = analysis["gpu_count"]
    grid = resolve_grid(gpu_count, configuration.get("grid_rows"), configuration.get("grid_cols"))
    results = []
    for case in analysis["results"]:
        points = [{**point, "gpu_seconds": point["median_s"] * gpu_count}
                  if point["status"] == "MEASURED" else point for point in case["points"]]
        results.append({"size": case["size"], "points": points, "objectives": _objectives(points, gpu_count)})
    return {**analysis, "schema_version": 2, "comparison_memory": "explicit", "process_grid": list(grid),
            "gpu_links": _gpu_links(topology) if topology else analysis.get("gpu_links", []),
            "objective_weights": OBJECTIVE_WEIGHTS, "results": results}


def archived_advice(record):
    analysis = record["sweep_analysis"]
    if analysis.get("schema_version") == 2:
        return analysis
    for directory in record.get("result_locations", []):
        topology = Path(directory) / "gpu-topology.txt"
        if topology.is_file():
            return sweep_advice(analysis, record["configuration"], topology.read_text())
    return sweep_advice(analysis, record["configuration"])


def archived_node_placement(record, size):
    """Read per-strategy MPI placement and hardware evidence from the saved run."""
    directory = next((path for name in record.get("result_locations", [])
                      if (path := Path(name)).parent.parent.name == str(size)), None)
    if directory is None or not (directory / "benchmark.json").is_file():
        return {}
    report = json.loads((directory / "benchmark.json").read_text())
    archive = directory.parents[3]
    devices = {}
    for source in archive.glob("gpu-inventory-*.json"):
        inventory = json.loads(source.read_text())
        if inventory.get("job_id") == record.get("job_id"):
            devices.update({(inventory["node"], gpu["gpu_uuid"]): gpu["gpu_index"] for gpu in inventory["devices"]})
    by_strategy = defaultdict(list)
    count = record["configuration"]["ranks"]
    for group in report.get("memory_preflight", []):
        if group.get("iteration", -1) < 0:
            continue
        ranks = sorted((row["rank"], row["hostname"], devices.get((row["hostname"], row["gpu_uuid"])))
                       for row in group["reports"] if row.get("scope") == "rank" and row.get("decision") == "proceed")
        if [rank for rank, _, _ in ranks] == list(range(count)) and all(gpu is not None for _, _, gpu in ranks):
            by_strategy[group["library"]].append(ranks)
    return {
        "ranks": {strategy: runs[0] for strategy, runs in by_strategy.items()
                  if len(runs) == report["command_args"]["repeats"] and all(run == runs[0] for run in runs)},
        "topology_node": (report.get("environment") or {}).get("hostname"),
    }


def analyze_sweep(record, local):
    config = record["configuration"]
    repeats = config["repeats"]
    interval = config["sampling_interval"]
    distributed = config.get("nodes", 1) > 1
    events = defaultdict(list)
    for stream, filename in event_files(config).items():
        source = local / filename
        if source.is_file():
            events["gpu" if stream.startswith("gpu-") else stream].extend(
                read_events(source.read_bytes(), stream, record["job_id"], record["platform"])[0]
            )
    names = [f"gpu-inventory-{index}.json" for index in range(config["nodes"])] if distributed else ["gpu-inventory.json"]
    inventories = [json.loads(path.read_bytes()) for name in names if (path := local / name).is_file()]
    valid = [inventory for inventory in inventories if inventory.get("job_id") == record["job_id"] and inventory.get("node")]
    node_devices = {inventory["node"]: {item["gpu_uuid"] for item in inventory.get("devices", [])} for inventory in valid}
    devices = tuple(sorted(set().union(*node_devices.values())))
    if len(devices) != config["ranks"] or len(node_devices) != config.get("nodes", 1):
        devices = ()
    clock_error = None
    if distributed and devices:
        clock_reports = [inventory.get(key) for inventory in valid for key in ("clock_error_start_s", "clock_error_end_s")]
        if all(_finite(value) and 0 <= value <= min(0.025, interval / 20) for value in clock_reports):
            clock_error = 2 * max(clock_reports)
    power = {}
    for event in events["gpu"]:
        watts = event["metrics"].get("power_w")
        stamp = event.get("sample_wall_s" if distributed else "sample_monotonic_s")
        device = event.get("gpu_uuid")
        if (event["event_type"] == "gpu_telemetry" and event.get("data_origin") == "MEASURED"
                and device in devices and device in node_devices.get(event.get("node"), ())
                and _finite(watts) and watts >= 0 and _finite(stamp)):
            power[(device, stamp)] = watts
    traces = [(device, stamp, watts) for (device, stamp), watts in power.items()]
    progress = defaultdict(dict)
    for event in events["benchmark"]:
        if (event["event_type"] == "benchmark_progress" and event.get("status") == "completed"
                and event.get("stage") == "run" and not event.get("preflight_only")
                and event.get("node") in node_devices and type(event.get("iteration")) is int):
            key = event.get("run_id"), event.get("matrix_size"), event.get("library")
            progress[key][event["iteration"]] = event

    by_size = []
    locations = []
    for size in config["sweep_sizes"]:
        case = local / "cases" / str(size)
        try:
            path, report = _verified_report(case, {**record, "configuration": {**config, "size": size}})
            if report["command_args"].get("memory_preflight") != "strict":
                raise ValueError("Expected strict memory preflight.")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            locations.append(str(path.parent))
            missing = "No validated result for this strategy."
        except (ValueError, OSError) as error:
            report = {}
            missing = str(error)
        points = []
        for strategy in config["libraries"]:
            outcome = {"strategy": strategy, "status": "UNAVAILABLE", "reason": missing}
            matches = [row for row in report.get("results", []) if row.get("library") == strategy]
            if len(matches) == 1:
                row = matches[0]
                samples = row.get("samples_s", [])
                runs = row.get("runs", [])
                if (row.get("validated") is True and len(samples) == len(runs) == repeats
                        and all(run.get("validated") is True for run in runs)
                        and all(_finite(seconds) and seconds > 0 for seconds in samples)
                        and row.get("effective_memory")):
                    aligned = progress[(report["run_id"], size, strategy)]
                    if distributed and clock_error is None:
                        energy, coverage = None, {"reason": "A common clock could not be verified across all compute nodes."}
                    elif (set(aligned) == set(range(1, repeats + 1)) and all(
                        aligned[index]["metrics"].get("seconds") == samples[index - 1] for index in aligned
                    )):
                        energy, coverage = _strategy_energy(list(aligned.values()), traces, devices, interval,
                                                            wall_clock_error=clock_error)
                    else:
                        energy, coverage = None, {"reason": "Aligned timing events are missing or differ from the benchmark report."}
                    outcome = {
                        "strategy": strategy, "status": "MEASURED", "effective_memory": row["effective_memory"],
                        "median_s": statistics.median(samples), "min_s": min(samples), "max_s": max(samples),
                        "gpu_energy_j": energy, "energy_coverage": coverage, "repetitions": repeats,
                        "source": str(path.relative_to(local)), "source_sha256": digest,
                    }
            elif failures := [item for key in ("failures", "skipped") for item in report.get(key, [])
                              if item.get("library") == strategy]:
                outcome["reason"] = failures[0].get("failure_reason") or missing
            points.append(outcome)
        by_size.append({"size": size, "points": points})
    analysis = {
        "platform": record["platform"], "job_id": record["job_id"],
        "gpu_count": config["ranks"],
        "gpu_models": sorted({item["gpu_model"] for inventory in valid for item in inventory.get("devices", [])}),
        "node": ", ".join(sorted(node_devices)) or None, "nodes": sorted(node_devices),
        "compute_backend": config["compute_backend"], "decomposition": config["decomposition"],
        "energy_scope": ENERGY_SCOPE, "results": by_size,
    }
    topology = next((path for directory in locations
                     if (path := Path(directory) / "gpu-topology.txt").is_file()), None)
    return sweep_advice(analysis, config, topology.read_text() if topology else ""), locations


def retrieve_sweep(service, record, destination):
    directory = Path(destination) if destination is not None else studio_home() / "results"
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    local = directory / record["id"]
    root = PurePosixPath(record["remote_output"])
    if not local.exists():
        with tempfile.TemporaryDirectory(dir=directory) as temp:
            staging = Path(temp) / "archive"
            staging.mkdir()
            for size in record["configuration"]["sweep_sizes"]:
                try:
                    service._copy_run(root / "cases" / str(size), staging / "cases" / str(size))
                except SSHError as error:
                    if error.returncode != 1 or "no such file" not in str(error).lower():
                        raise
            metadata = {
                "gpu-events.jsonl": root / "gpu-events.jsonl", "benchmark-events.jsonl": root / "benchmark-events.jsonl",
                "gpu-inventory.json": root / "gpu-inventory.json", "platform.json": root / "platform.json",
                "git-commit.txt": root / "git-commit.txt", "calibration-signature.json": root / "calibration-signature.json",
                "mpi-version.txt": root / "mpi-version.txt", "benchmark-help.txt": root / "benchmark-help.txt",
            }
            if record["configuration"]["nodes"] > 1:
                for index in range(record["configuration"]["nodes"]):
                    for name in (f"gpu-events-{index}.jsonl", f"gpu-inventory-{index}.json"):
                        metadata[name] = root / name
            if record["job_id"]:
                metadata.update({f"slurm-{label}.txt": path for label, path in _log_paths(record, record["job_id"]).items()})
            for name, path in metadata.items():
                try:
                    (staging / name).write_bytes(service._read_result(path))
                except SSHError as error:
                    if error.returncode != 1 or "no such file" not in str(error).lower():
                        raise
            if record.get("approved_script"):
                (staging / "submitted.slurm").write_text(record["approved_script"], encoding="utf-8")
            try:
                staging.rename(local)
            except OSError:
                if not local.is_dir():
                    raise
    analysis, locations = analyze_sweep(record, local)
    commit_path = local / "git-commit.txt"
    commit = commit_path.read_text().strip() if commit_path.is_file() else ""
    evidence = archive_events(local, record) if record["job_id"] else {}
    evidence.pop("energy", None)
    return service.history.update(record["id"], sweep_analysis=analysis, result_locations=locations,
                                  remote_git_commit=commit if GIT_COMMIT.fullmatch(commit) else None, **evidence)
