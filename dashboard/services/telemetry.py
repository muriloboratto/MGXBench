"""Read measured GPU telemetry from the existing MGXBench sampler."""

import hashlib
import json
import math
from collections import defaultdict
from statistics import median

from autotuning.resource_selection import ranked_candidates
from autotuning.predictive import memory_comparison_contract
from configuration.protocol import output_placement
from dashboard.services.results import site_allocations


MPI_WINDOW = "GPU-only, benchmark MPI timing window"


def _nonnegative(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def telemetry_summary(raw: bytes, source: str):
    """Load the sampler's summary while preserving its energy window and errors."""
    data = json.loads(raw)
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a GPU telemetry summary with at least one case.")
    digest = hashlib.sha256(raw).hexdigest()
    rows = []
    for name, case in data.items():
        if not isinstance(case, dict) or not ({"logical_case", "error"} & case.keys()):
            raise ValueError(f"Invalid MGXBench telemetry case: {name}")
        power = case.get("power", {})
        if not isinstance(power, dict):
            raise ValueError(f"Invalid power measurements in telemetry case: {name}")
        logical = case.get("logical_case", {})
        if not isinstance(logical, dict):
            raise ValueError(f"Invalid problem specification in telemetry case: {name}")
        failure = case.get("error") or power.get("measurement_error")
        energy = None if failure else _nonnegative(power.get("gpu_energy_j"))
        mean_power = None if failure else _nonnegative(power.get("mean_gpu_power_w"))
        provenance = ("SYNTHETIC" if case.get("synthetic") or case.get("provenance") == "SYNTHETIC"
                      else power.get("energy_provenance", "MEASURED"))
        if provenance not in ("MEASURED", "ESTIMATED", "SYNTHETIC") or failure:
            provenance = "UNAVAILABLE"
        decomposition, library = logical.get("decomposition"), logical.get("library")
        placement = output_placement(decomposition, library) if decomposition and library else None
        effective = case.get("effective_memory")
        if effective is None and "effective_memory" not in case and case.get("memory") == "explicit":
            effective = "symmetric-only" if library in ("WWW", "SSS") else "explicit"
        contract = memory_comparison_contract(effective)
        duration = _nonnegative(power.get("duration_s"))
        seconds = _nonnegative(case.get("benchmark_mean_s"))
        iterations = logical.get("loops")
        scope = case.get("energy_scope")
        per_operation = (
            provenance == "MEASURED" and scope == MPI_WINDOW and energy and seconds and duration
            and type(iterations) is int and iterations > 0
            and math.isclose(duration, seconds * iterations, abs_tol=0.002)
        )
        rows.append({
            "Case": name, "Matrix dimension": logical.get("size"), "Strategy": logical.get("library"),
            "Memory": case.get("memory"), "Effective memory": effective, "Output distribution": placement,
            "Memory contract": contract, "GPUs": logical.get("ranks"), "Nodes": logical.get("nodes"),
            "Decomposition": logical.get("decomposition"), "Compute backend": logical.get("compute_backend"),
            "Warmups": logical.get("warmups"), "Timed iterations": iterations,
            "Energy window (s)": duration, "Time per multiplication (s)": seconds if per_operation else None,
            "GPU energy per multiplication (J)": energy / iterations if per_operation else None,
            "Measured GPU energy (J)": energy if provenance == "MEASURED" else None,
            "Estimated GPU energy (J)": energy if provenance == "ESTIMATED" else None,
            "Mean GPU power (W)": mean_power,
            "Energy scope": scope, "Provenance": provenance if energy is not None else "UNAVAILABLE",
            "Error": failure, "Source": source, "Source SHA-256": digest,
        })
    return rows


def measured_pareto(rows, size):
    """Rank median time and GPU joules per multiplication within one allocation and size."""
    keys = ("GPUs", "Strategy", "Memory", "Decomposition", "Compute backend", "Warmups", "Timed iterations",
            "Output distribution", "Memory contract")
    time = "Time per multiplication (s)"
    energy = "GPU energy per multiplication (J)"
    groups = defaultdict(list)
    for row in rows:
        if (row["Matrix dimension"] == size and row[time] is not None
                and row[energy] is not None and row["Memory contract"] != "unknown"
                and all(row[key] is not None for key in keys)):
            groups[tuple(row[key] for key in keys)].append(row)

    cohorts = defaultdict(list)
    for config, launches in groups.items():
        point = dict(zip(keys, config))
        point.update({time: median(row[time] for row in launches),
                      energy: median(row[energy] for row in launches),
                      "Launches": len(launches), "Provenance": "MEASURED"})
        cohort = tuple(point[field] for field in ("Decomposition", "Compute backend", "Warmups", "Timed iterations",
                                                  "Output distribution", "Memory contract"))
        point["Comparison cohort"] = " · ".join(str(value) for value in cohort)
        cohorts[cohort].append({"predicted_s": point[time], "predicted_gpu_seconds": point[energy],
                                "calibration_file": "", "point": point})
    return [dict(row["point"], Status="Pareto-optimal" if row["pareto_optimal"] else "Dominated")
            for projected in cohorts.values() for row in ranked_candidates(projected, "pareto")]


def load_energy_campaigns(experiments, platform):
    """Read the allocation and sampler output bundled with a platform's experiments."""
    campaigns = []
    for directory, allocation in site_allocations(experiments, "energy", platform):
        summary = directory / "telemetry" / "summary.json"
        if summary.is_file():
            campaigns.append((allocation, telemetry_summary(summary.read_bytes(), str(summary))))
    return campaigns
