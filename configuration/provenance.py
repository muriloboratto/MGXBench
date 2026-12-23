"""Corroborate historical workbook values against platform-specific benchmark evidence.

Workbook values stay immutable. A matching run must have an attributed platform,
consistent command and result metadata, validated samples, and a matching reported
statistic at the precision actually stored in the workbook.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean, median

PLATFORMS = {"jupiter": "JUPITER-GH200", "jureca": "JURECA-A100", "sdumont": "SDUMONT-V100"}
STRATEGIES = {
    "MMM": "MPI-SYNC", "YYY": "MPI-CHUNKED-ASYNC", "CCC": "CUDA-AWARE-SYNC",
    "XXX": "CUDA-AWARE-ASYNC", "NNN": "NCCL-ASYNC", "WWW": "NVSHMEM-CHUNKED-SYNC",
    "SSS": "NVSHMEM-ASYNC",
}

# These are the previously documented operator-confirmed workbook digests. The
# current JURECA and JUPITER files have different digests; the attribution is
# deliberately scoped to the exact workbook bytes.
CONFIRMED_CAMPAIGN_DIGESTS = {
    "2ad7ffced37394acf3814cf4cb356346b4aa92c0d5cc9d476739cf3e2e599f48",
    "6df9914f8348b632c96ebe6633ebca302ee15d3521a619f44f2effe9e45000da",
    "a5c643f494386ac90c90b2722086e7afdaecdef4d362b6282d988d9d47272b49",
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def _attributed_platform(doc):
    environment = doc.get("environment") or {}
    user = environment.get("user") or {}
    platforms = set()
    for source in (doc, user, environment):
        for key in ("hpc_platform", "platform", "cluster", "system"):
            compact = re.sub(r"[^a-z0-9]", "", str(source.get(key, "")).lower())
            name = {"santosdumont": "sdumont", "jupiterbooster": "jupiter"}.get(compact, compact)
            if name in PLATFORMS:
                platforms.add(name)
    hostname = str(environment.get("hostname", ""))
    nodelist = str((environment.get("allocation") or {}).get("SLURM_JOB_NODELIST", ""))
    if (re.fullmatch(r"sdumont\d+", hostname)
            and re.fullmatch(r"sdumont(?:\d+|\[[0-9,-]+\])", nodelist)):
        platforms.add("sdumont")
    return next(iter(platforms)) if len(platforms) == 1 else None


def _positive(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def _same(value, expected):
    return _positive(value) and math.isclose(value, expected, rel_tol=1e-10, abs_tol=1e-12)


def _reported_match(observed, reported):
    if not _positive(observed) or not _positive(reported):
        return False
    # The six-digit SDumont/JURECA workbook values are rounded. Values stored
    # with more significant decimals (e.g. JUPITER) retain that precision.
    if reported == round(reported, 6):
        return abs(observed - reported) <= 0.50000001e-6
    return math.isclose(observed, reported, rel_tol=1e-12, abs_tol=1e-12)


def _declared_nonmeasurement(doc, result):
    for source in (doc, result):
        if source.get("synthetic") or source.get("extrapolated"):
            return True
        for field in ("provenance", "data_provenance", "label"):
            value = str(source.get(field, "")).upper()
            if any(kind in value for kind in ("SYNTHETIC", "PREDICTED", "EXTRAPOLATED", "UNVERIFIED", "UNAVAILABLE")):
                return True
    return False


def _benchmark_candidates(path, platform):
    try:
        contents = path.read_bytes()
        doc = json.loads(contents)
    except (OSError, ValueError):
        return []
    if not isinstance(doc, dict) or _attributed_platform(doc) != platform:
        return []
    environment = doc.get("environment") or {}
    user = environment.get("user") or {}
    allocation = environment.get("allocation") or {}
    args = doc.get("command_args") or {}
    campaign = next((part for part in path.parts if part.startswith(("campaign-", "mgxbench-"))), None)
    report_id = doc.get("run_id")
    digest = sha256(contents)
    result_rows = []
    for group in ("results", "skipped", "failures"):
        for index, result in enumerate(doc.get(group) or [], 1):
            if not isinstance(result, dict):
                continue
            strategy = result.get("library")
            size = result.get("size", args.get("size"))
            ranks = result.get("ranks", args.get("ranks"))
            decomposition = str(result.get("decomposition", args.get("decomposition", ""))).upper()
            if strategy not in STRATEGIES or not size or not ranks or decomposition not in {"1D", "2D"}:
                continue
            if (args.get("size") != size or args.get("ranks") != ranks
                    or str(args.get("decomposition", "")).upper() != decomposition):
                continue
            samples = result.get("samples_s") or []
            runs = result.get("runs") or []
            backend = result.get("compute_backend")
            memory = result.get("memory_requested", result.get("memory"))
            effective = result.get("memory_effective", result.get("effective_memory"))
            nodes = allocation.get("SLURM_NNODES", user.get("nodes"))
            gpus_per_node = allocation.get("SLURM_GPUS_ON_NODE", user.get("gpus_per_node"))
            allocation_matches = True
            if nodes is not None and gpus_per_node is not None:
                try:
                    allocation_matches = int(nodes) * int(gpus_per_node) == ranks
                except (TypeError, ValueError):
                    allocation_matches = False
            valid = (group == "results" and result.get("validated") is True
                     and bool(samples) and all(_positive(sample) for sample in samples)
                     and len(samples) == args.get("repeats") == len(runs)
                     and all(run.get("validated") is True and _same(run.get("seconds"), sample)
                             for run, sample in zip(runs, samples))
                     and _same(result.get("mean_s"), mean(samples))
                     and _same(result.get("median_s"), median(samples))
                     and backend == args.get("compute_backend") and memory == args.get("memory")
                     and bool(effective) and result.get("communication_backend") == STRATEGIES[strategy]
                     and bool(doc.get("measurement")) and bool(result.get("seconds_semantics"))
                     and bool(report_id) and allocation_matches
                     and result.get("execution_path", "distributed") == "distributed"
                     and args.get("single_gpu_fast_path", "off") == "off"
                     and str(result.get("precision", args.get("precision", "FP64"))).upper() == "FP64"
                     and result.get("operation", "C=AB") == "C=AB"
                     and not _declared_nonmeasurement(doc, result))
            result_rows.append({
                "key": (ranks, decomposition, size, strategy), "eligible": valid,
                "result_group": group, "evidence_row": index, "evidence_source": str(path),
                "evidence_sha256": digest, "run_id": report_id, "campaign_id": campaign,
                "label": doc.get("label"), "environment_id": environment.get("id"),
                "nodes": nodes, "gpus_per_node": gpus_per_node,
                "job_id": allocation.get("SLURM_JOB_ID") or next((part for part in path.parts if re.fullmatch(r"\d{6,}", part)), None),
                "compute_backend": backend, "memory": memory, "effective_memory": effective,
                "warmups": args.get("warmup"), "warmup_mode": args.get("warmup_mode"),
                "repeats": args.get("repeats"), "original_inner_loops": result.get("original_inner_loops"),
                "timing_scope": doc.get("measurement"), "seconds_semantics": result.get("seconds_semantics"),
                "mean_s": result.get("mean_s"), "median_s": result.get("median_s"),
                "samples_s": samples, "validated": result.get("validated"),
                "binary_sha256": (environment.get("binaries") or {}).get(f"mm_{decomposition.lower()}"),
                "git_commit": doc.get("git_commit") or environment.get("git_commit") or user.get("git_commit"),
                "execution_path": result.get("execution_path"), "device_map": args.get("device_map"),
                "summa_bk": args.get("summa_bk") if decomposition == "2D" else None,
                "grid_rows": args.get("grid_rows") if decomposition == "2D" else None,
                "grid_cols": args.get("grid_cols") if decomposition == "2D" else None,
                "failure_reason": result.get("failure_reason"),
            })
    return result_rows


@lru_cache(maxsize=6)
def _index(platform, file_versions):
    records = defaultdict(list)
    seen = set()
    for name, _, _ in file_versions:
        try:
            candidates = _benchmark_candidates(Path(name), platform)
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        for candidate in candidates:
            identity = (candidate["evidence_sha256"], candidate["key"], candidate["result_group"])
            if identity not in seen:
                seen.add(identity)
                records[candidate["key"]].append(candidate)
    return records


def evidence_index(experiments_root, platform):
    """Discover native reports. Missing and unreadable artifacts leave rows unverified.

    Registry references are also resolved relative to the experiment root, with a
    same-platform boundary and SHA-256 validation before they enter the index.
    """
    root = Path(experiments_root).resolve()
    platform_root = root / PLATFORMS[platform]
    paths = set(platform_root.rglob("benchmark.json"))
    for manifest in (root / "scientific_integrity_validation").rglob("provenance.json"):
        try:
            registry = json.loads(manifest.read_bytes())
            for entry in registry.get("records", []):
                if entry.get("platform") != platform or not entry.get("evidence_source"):
                    continue
                path = (root.parent / entry["evidence_source"]).resolve()
                if (path not in paths and path.is_relative_to(platform_root) and path.is_file()
                        and sha256(path.read_bytes()) == entry.get("evidence_sha256")):
                    paths.add(path)
        except (OSError, TypeError, ValueError, AttributeError):
            continue
    versions = []
    for path in sorted(paths):
        if not path.resolve().is_relative_to(platform_root) or path.is_symlink():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        versions.append((str(path), stat.st_mtime_ns, stat.st_size))
    return _index(platform, tuple(versions))


def audit_row(row, candidates, digest):
    """Return evidence metadata without editing the report's time or status."""
    key = (row.get("GPUs"), str(row.get("Decomposition", "")).upper(), row.get("N"), row.get("Code"))
    reported = row.get("Time (s)")
    compatible = row.get("MPI ranks") == key[0] and row.get("Backend") == STRATEGIES.get(key[3])
    confirmed = digest in CONFIRMED_CAMPAIGN_DIGESTS
    options = candidates.get(key, [])
    matches = []
    timing_matches = 0
    for candidate in options:
        if any(_reported_match(candidate[f"{stat}_s"], reported) for stat in ("mean", "median")):
            timing_matches += 1
        if not (compatible and candidate["eligible"] and confirmed and row.get("Status") == "PASS"
                and candidate["compute_backend"] == "cublas" and candidate["memory"] == "explicit"):
            continue
        statistics = [stat for stat in ("mean", "median") if _reported_match(candidate[f"{stat}_s"], reported)]
        if statistics:
            matches.append((candidate, statistics))
    result = {
        "provenance": "UNVERIFIED" if _positive(reported) else "UNAVAILABLE",
        "verification_status": "UNVERIFIED" if _positive(reported) else "UNAVAILABLE",
        "compute_backend": "cublas" if confirmed else None,
        "memory": "explicit" if confirmed else None,
        "configuration_source": "Operator-confirmed campaign configuration (workbook digest)" if confirmed else None,
        "candidate_count": sum(candidate["result_group"] == "results" for candidate in options),
        "matching_candidate_count": len(matches), "timing_match_count": timing_matches,
    }
    declared = str(row.get("Provenance", row.get("provenance", ""))).upper()
    if declared in {"SYNTHETIC", "PREDICTED", "EXTRAPOLATED"}:
        result.update(provenance=declared, verification_status="DECLARED", provenance_evidence="Explicit classification in the workbook.")
        return result
    if len(matches) == 1:
        candidate, statistics = matches[0]
        result.update({field: value for field, value in candidate.items()
                       if field not in {"key", "eligible", "result_group", "label", "mean_s", "median_s", "environment_id", "validated", "failure_reason"}})
        result.update(provenance="MEASURED", verification_status="VERIFIED",
                      timing_statistic="Mean" if "mean" in statistics else "Median",
                      evidence_mean_s=candidate["mean_s"], evidence_median_s=candidate["median_s"],
                      evidence_environment_id=candidate["environment_id"], numerical_validation="PASS",
                      configuration_source="Operator-confirmed campaign configuration; matched native benchmark evidence",
                      provenance_evidence="Unique same-platform validated native benchmark match at workbook time precision.")
    elif len(matches) > 1:
        result["provenance_evidence"] = "Multiple native benchmark matches; original run attribution requires campaign evidence."
    elif not options:
        result["provenance_evidence"] = "No same-platform native benchmark report found for the workbook configuration."
    else:
        result["provenance_evidence"] = "Same-configuration artifacts exist, but no uniquely attributable validated statistic matches the workbook protocol and time."
    if result["provenance"] == "UNVERIFIED":
        alternatives = [candidate for candidate in options if _positive(candidate["mean_s"])]
        if alternatives:
            nearest = min(alternatives, key=lambda candidate: abs(candidate["mean_s"] - reported))
            result.update(nearest_candidate_source=nearest["evidence_source"], nearest_candidate_sha256=nearest["evidence_sha256"],
                          nearest_candidate_mean_s=nearest["mean_s"], nearest_candidate_median_s=nearest["median_s"],
                          nearest_candidate_backend=nearest["compute_backend"], nearest_candidate_memory=nearest["memory"],
                          nearest_candidate_warmup_mode=nearest["warmup_mode"], nearest_candidate_warmups=nearest["warmups"],
                          nearest_candidate_repeats=nearest["repeats"])
        result["nonpassing_candidates"] = [
            {field: candidate[field] for field in ("evidence_source", "evidence_sha256", "campaign_id", "result_group", "failure_reason")}
            for candidate in options if candidate["result_group"] != "results"
        ]
    return result
