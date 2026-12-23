"""Offline memory analysis through the same screening model used by AUTO."""

from argparse import Namespace
import hashlib
import json
from math import lcm

from autotuning.memory import MIB, validate_memory_options
from autotuning.memory_constraints import screen_candidate
from autotuning.predictive import LIBRARIES
from configuration.grid import resolve_grid
from dashboard.services.results import site_allocations


def estimate_capacity(
    size, ranks, nodes, decomposition, strategy, *, memory="explicit", compute="cuda",
    grid=None, panel=256, nvshmem_slots=1, hbm_mib=None, host_mib=None, gpus_per_node=None,
    margin=10.0, allow_oversubscription=False, include_ranks=False, allocation=None,
):
    """Return bounds and the engine decision for a configured allocation."""
    if size <= 0 or ranks <= 0 or not 0 < nodes <= ranks or strategy not in LIBRARIES:
        raise ValueError("Use a positive size, one rank per GPU and at least one rank per node.")
    if not 0 <= margin < 100:
        raise ValueError("Safety margin must be between 0% (inclusive) and 100% (exclusive).")
    if gpus_per_node is not None and (gpus_per_node <= 0 or nodes * gpus_per_node < ranks):
        raise ValueError("GPU count exceeds the configured node capacity.")
    rows, cols = resolve_grid(ranks, *(grid or (None, None))) if decomposition == "2d" else (None, None)
    config = {"library": strategy, "grid_rows": rows, "grid_cols": cols,
              "summa_bk": panel if decomposition == "2d" else None}
    args = Namespace(
        memory_preflight="auto", allow_oversubscription=allow_oversubscription,
        memory_safety_margin=margin / 100, max_host_memory_mib=host_mib,
    )
    profile = dict(allocation or {})
    if hbm_mib is not None:
        if hbm_mib <= 0:
            raise ValueError("HBM capacity must be positive.")
        profile["memory_mib"] = hbm_mib
    if gpus_per_node is not None:
        profile["gpus_per_node"] = gpus_per_node
    if profile.get("nvshmem_source_slots") is not None:
        nvshmem_slots = int(profile["nvshmem_source_slots"])
    validate_memory_options(args)
    report, _ = screen_candidate(
        args, config, profile, size=size, ranks=ranks, nodes=nodes, decomposition=decomposition,
        memory=memory, compute_backend=compute, source_slots=nvshmem_slots,
        source="configured-offline-profile", include_rank_reports=include_ranks,
    )
    return report


def dimension_multiple(ranks, decomposition, grid=None):
    """Return the benchmark's valid matrix-size stride."""
    if decomposition == "1d":
        return ranks
    return lcm(*resolve_grid(ranks, *(grid or (None, None))))


def profile_capacity_limit(ceiling, ranks, nodes, decomposition, strategy, **options):
    """Find the largest aligned dimension within an offline HBM upper bound."""
    stride = dimension_multiple(ranks, decomposition, options.get("grid"))
    lo, hi, maximum = 1, ceiling // stride, None
    options = dict(options, include_ranks=False)
    while lo <= hi:
        index = (lo + hi) // 2
        candidate = index * stride
        try:
            estimate = estimate_capacity(candidate, ranks, nodes, decomposition, strategy, **options)
            evidence = estimate["memory_preflight_estimate"]
            within_bound = (
                evidence["decision"] == "proceed"
                and evidence["profile_budget_upper_bound_bytes"] is not None
                and evidence["estimated_peak_memory_bytes"] <= evidence["profile_budget_upper_bound_bytes"]
            )
        except OverflowError:
            within_bound = False
        if within_bound:
            maximum, lo = candidate, index + 1
        else:
            hi = index - 1
    return maximum


def flatten_capacity(report):
    evidence = report["memory_preflight_estimate"]
    fields = {
        "HBM upper bound (GiB)": evidence["gpu_memory_total_bytes"],
        "Peak per GPU (GiB)": evidence["estimated_peak_memory_bytes"],
        "Fixed per GPU (GiB)": evidence["estimated_gpu_memory_bytes"],
        "Symmetric allocations (GiB)": evidence["estimated_symmetric_heap_bytes"],
        "Host lower bound per node (GiB)": evidence["estimated_host_lower_bound_bytes_per_node"],
        "Host budget per node (GiB)": evidence["host_budget_bytes_per_node"],
        "HBM safety budget upper bound (GiB)": evidence["profile_budget_upper_bound_bytes"],
    }
    return {**{key: value / (1024 * MIB) if value is not None else None for key, value in fields.items()},
            "HBM pressure vs. total (%)": evidence["profile_hbm_pressure_percent"],
            "Host pressure lower bound (%)": (
                100 * evidence["estimated_host_lower_bound_bytes_per_node"] / evidence["host_budget_bytes_per_node"]
                if evidence["host_budget_bytes_per_node"] else None),
            "Feasibility": evidence["memory_capacity_class"], "Decision": evidence["decision"].upper(),
            "Reason": evidence["failure_reason"], "Provenance": "PREDICTED"}


def runtime_memory_report(raw: bytes, source: str):
    """Read native probe outcomes without treating modeled allocations as telemetry."""
    report = json.loads(raw)
    if not isinstance(report, dict) or not isinstance(report.get("preflight"), list):
        raise ValueError("Expected the memory-report.json from a concrete MGXBench run.")
    provenance = "SYNTHETIC" if report.get("synthetic") or report.get("provenance") == "SYNTHETIC" else "MEASURED"
    sha = hashlib.sha256(raw).hexdigest()
    config = report.get("configuration") or {}
    rows = []
    for group in report["preflight"]:
        if not isinstance(group, dict) or not isinstance(group.get("reports"), list):
            raise ValueError("Invalid MGXBench preflight group.")
        for probe in group["reports"]:
            if not isinstance(probe, dict):
                raise ValueError("Invalid MGXBench preflight probe.")
            rows.append({
                "Run ID": report.get("run_id"), "Environment": report.get("environment_id"),
                "SLURM job": report.get("job_id"), "N": config.get("size"), "GPUs": config.get("ranks"),
                "Decomposition": config.get("decomposition"), "Memory": config.get("memory"),
                "Strategy": group.get("library"), "Repetition": group.get("iteration"),
                "Scope": probe.get("scope"), "Rank": probe.get("rank"),
                "Feasibility": probe.get("memory_capacity_class"), "Decision": probe.get("decision"),
                "Reason": probe.get("reason"), "Source": source, "Source SHA-256": sha,
                "Observed device total (B)": probe.get("gpu_memory_total_bytes"),
                "Observed device free (B)": probe.get("gpu_memory_free_bytes"),
                "Observed host available (B)": probe.get("host_available_bytes"),
                "Estimated peak GPU bytes (B)": probe.get("estimated_peak_memory_bytes"),
                "Estimated host bytes (B)": probe.get("estimated_host_memory_bytes"),
                "Capacity provenance": (
                    provenance if any(probe.get(key) is not None
                                      for key in ("gpu_memory_free_bytes", "host_available_bytes"))
                    else "UNAVAILABLE"),
                "Allocation provenance": "SYNTHETIC" if provenance == "SYNTHETIC" else "PREDICTED",
            })
    return rows


def load_memory_campaigns(experiments, platform):
    """Read sampled peaks and native capacity probes from real platform jobs."""
    peaks, preflight = [], []
    for directory, allocation in site_allocations(experiments, "memory", platform):
        summary_path = directory / "telemetry" / "summary.json"
        if summary_path.is_file():
            for name, case in json.loads(summary_path.read_bytes()).items():
                if case.get("error") or case.get("synthetic") or case.get("provenance") == "SYNTHETIC":
                    continue
                for rank in case.get("ranks", []):
                    peaks.append({
                        "SLURM job": allocation["job_id"], "Case": name, "Memory": case["memory"],
                        "N": case["logical_case"]["size"], "GPUs": case["logical_case"]["ranks"],
                        "Strategy": case["logical_case"]["library"], "Rank": rank["rank"],
                        "Node": rank.get("node") or allocation.get("node"),
                        "Peak sampled GPU used (GiB)": rank["sampled_device_used_peak_mib"] / 1024,
                        "Peak host process RSS (GiB)": rank["peak_process_rss_kib"] / (1024 * 1024),
                        "GPU samples": rank["device_memory_samples"], "Source": str(summary_path),
                        "Provenance": "MEASURED",
                    })
        for report in sorted((directory / "preflight").rglob("memory-report.json")):
            preflight.extend(runtime_memory_report(report.read_bytes(), str(report)))
    return peaks, preflight
