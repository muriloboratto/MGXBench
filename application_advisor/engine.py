"""Advisor orchestration. GEMM forecasts come from the shared MGXBench engine."""

import json
from math import isfinite
from pathlib import Path
import shlex
from typing import Any

from autotuning.predictive import load_model
from autotuning.resource_selection import ranked_candidates
from configuration.protocol import input_placement, output_placement
from dashboard.schemas.prediction import PredictionReport, PredictionRequest
from dashboard.services.prediction import calibration_locations, predict
from dashboard.services.results import load_profiles

from application_advisor.descriptor import Descriptor, Model, STRATEGIES
from application_advisor.workloads import adapter_for, analytical_stencil, fingerprint, stencil_distribution, workload_support

REASONS = {
    "time": "lowest execution time", "gpu-seconds": "lowest GPU-seconds", "energy": "lowest estimated GPU energy",
    "min-gpus": "fewest GPUs", "min-nodes": "fewest nodes", "deadline": "lowest GPU-seconds meeting the deadline",
    "pareto": "fastest point on the time/GPU-seconds frontier",
    "balanced": "lowest equal-weight normalized time and GPU-seconds on the frontier",
}


class Advice(Model):
    schema_version: str = "1.0"
    status: str
    adapter: str | None = None
    workload_support: str = "CHARACTERIZATION_ONLY"
    target_validation: str = "UNAVAILABLE"
    objective: str
    candidates: list[dict[str, Any]]
    rejected: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    forecasts: list[PredictionReport]
    calibration: list[dict[str, Any]]
    platform_availability: str = "Scheduler availability unverified"
    search: dict[str, int]


def _canonical(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"))


def _gemm_cohort(report, protocol, output, power_basis=None, *, input_distribution=None,
                 memory_contract=None, backend=None):
    return _canonical({"protocol": protocol,
                       "platform": report.platform, "input": input_distribution,
                       "memory_contract": memory_contract, "backend": backend,
                       "legacy_scope": None if protocol else (report.platform, report.request.calibration),
                       "placement": output, "power_basis": power_basis})


def _applicability(candidate, size, model):
    points = next(item["measurements"] for item in model["candidates"]
                  if all(item.get(key) == getattr(candidate, key)
                         for key in ("library", "grid_rows", "grid_cols", "summa_bk")))
    sizes = sorted({x["size"] for x in points})
    domain = ("In-domain" if size in sizes else "Interpolation" if sizes[0] < size < sizes[-1] else "Extrapolation")
    return domain, sizes


def _gemm(d, platform, source, topology, energy):
    c, r, o = d.capabilities, d.resources, d.optimization
    libraries = tuple(x for x in c.communication_backends if x in STRATEGIES)
    backends = tuple(x for x in c.compute_backends if x in {"cuda", "cublas"})
    decomps = tuple(x for x in c.decompositions if x in {"1d", "2d"})
    if not all((libraries, backends, decomps, c.memory_modes)):
        return [], [{"platform": platform, "reason": "Declare supported MGXBench strategies, backend, memory and decomposition."}]
    if c.summa_grid:
        decomps = tuple(x for x in decomps if x == "2d")
        if c.summa_grid[0] * c.summa_grid[1] not in r.gpu_candidates or not decomps:
            return [], [{"platform": platform, "reason": "SUMMA grid requires 2D and a matching GPU count."}]
    if c.summa_bk and "2d" not in decomps:
        return [], [{"platform": platform, "reason": "SUMMA panel width applies to 2D only."}]
    # Concrete input/output cohorts preserve recommendations across compatible
    # candidates even when the descriptor allows several execution contracts.
    contracts = {}
    for decomp in dict.fromkeys(decomps):
        for library in libraries:
            placement = output_placement(decomp, library)
            if c.output_distribution is None or placement == c.output_distribution:
                contracts.setdefault((decomp, placement, input_placement(decomp, library)), []).append(library)
    backends = tuple(dict.fromkeys(backends))
    memories = tuple(dict.fromkeys(c.memory_modes))
    objective = o.objective if o.objective in {"time", "energy", "pareto", "gpu-seconds"} else (
        "pareto" if o.objective == "balanced" else "gpu-seconds" if o.objective == "deadline" else "time")
    if objective == "energy" and not (energy or o.assumed_gpu_power_w):
        return [], [{"platform": platform, "reason": "Energy optimization requires compatible power evidence or a declared assumption."}]
    reports = []
    for (decomp, placement, _), compatible_libraries in contracts.items():
        for backend in backends:
            for memory in memories:
                grid = c.summa_grid if decomp != "1d" else None
                request = PredictionRequest(
                    platform=platform, size=d.problem.n, ranks=tuple(dict.fromkeys(r.gpu_candidates)),
                    nodes=r.node_candidates, gpus_per_node=r.gpus_per_node,
                    decomposition=decomp, libraries=tuple(compatible_libraries), compute_backend=backend, memory=memory,
                    grid_rows=grid[0] if grid else None, grid_cols=grid[1] if grid else None,
                    summa_bk=c.summa_bk if decomp != "1d" else None, output_distribution=placement,
                    objective=objective, pareto_policy="balanced" if o.objective == "balanced" else "fastest",
                    deadline=o.deadline_s / d.problem.steps if o.deadline_s else None,
                    deadline_policy=o.deadline_policy, prediction_model=o.prediction_model, calibration=source,
                    gpu_power_w=o.assumed_gpu_power_w, energy_metrics=energy, topology_metrics=topology,
                    max_gpus=r.max_gpus, max_nodes=r.max_nodes, gpu_memory_mib=r.hbm_budget_mib,
                    max_host_memory_mib=r.host_budget_mib, hbm_safety_margin=100 * r.memory_margin,
                    memory_preflight="auto",
                )
                report = predict(request)
                reports.append(report)
                if (not report.best and len(compatible_libraries) > 1
                        and "memory" in (report.failure_reason or "").lower()
                        and "contract" in (report.failure_reason or "").lower()):
                    reports.extend(predict(request.model_copy(update={"libraries": (library,)}))
                                   for library in compatible_libraries)
    return reports, []


def _gemm_rows(d, report, index, models):
    rows = []
    for candidate in report.ranking:
        model_path = Path(candidate.calibration_file)
        if model_path not in models:
            models[model_path] = load_model(model_path)
        domain, sizes = _applicability(candidate, d.problem.n, models[model_path])
        cap = candidate.memory_preflight_estimate
        allocation = report.calibration_provenance[candidate.calibration_file]["signature"] or {}
        maximum = cap.get("exceeds_profile_budget")
        known_hbm = d.resources.hbm_budget_mib
        peak = cap.get("estimated_peak_memory_bytes")
        known_fit = (known_hbm is not None and peak is not None
                     and peak <= int(known_hbm * 1024**2 * (1 - d.resources.memory_margin))
                     and cap.get("decision") != "skip")
        fits = cap.get("decision") != "skip" and maximum is not True
        uncertainty = candidate.prediction_interval_s
        if uncertainty:
            uncertainty = dict(uncertainty, lower=uncertainty["lower"] * d.problem.steps,
                               upper=uncertainty["upper"] * d.problem.steps)
        cohort = _gemm_cohort(report, candidate.measurement_protocol, candidate.output_distribution,
                              candidate.energy_source if d.optimization.objective == "energy"
                              and d.optimization.assumed_gpu_power_w is None else None,
                              input_distribution=input_placement(candidate.decomposition, candidate.library),
                              memory_contract=getattr(candidate, "memory_comparison_contract", None),
                              backend=candidate.compute_backend)
        confidence = ("Signed calibration" if candidate.calibration_provenance == "versioned" else "Legacy calibration")
        if uncertainty and uncertainty.get("strict_deadline_eligible"):
            confidence += " · independent uncertainty interval"
        row = {
            "platform": report.platform, "architecture": "; ".join(allocation.get("gpu_models") or []),
            "ranks": candidate.ranks, "nodes": candidate.nodes,
            "ranks_per_node": int(candidate.allocation_gpus_per_node) if getattr(candidate, "allocation_gpus_per_node", None) else None,
            "architecture_id": candidate.architecture_id, "strategy": candidate.library,
            "decomposition": candidate.decomposition, "backend": candidate.compute_backend, "memory": candidate.memory,
            "effective_memory": cap.get("memory_effective"),
            "input_distribution": input_placement(candidate.decomposition, candidate.library),
            "memory_comparison_contract": getattr(candidate, "memory_comparison_contract", None),
            "grid": [candidate.grid_rows, candidate.grid_cols] if candidate.grid_rows else None,
            "summa_bk": candidate.summa_bk, "output_distribution": candidate.output_distribution,
            "seconds": candidate.predicted_s * d.problem.steps,
            "gflops": candidate.predicted_gflops, "gpu_seconds": candidate.predicted_gpu_seconds * d.problem.steps,
            "energy_j": (candidate.predicted_gpu_energy_j * d.problem.steps if candidate.predicted_gpu_energy_j else None),
            "power_source": candidate.energy_source, "memory_gib": candidate.estimated_peak_memory_gib,
            "mean_gpu_power_w": candidate.mean_gpu_power_w, "prediction_model": candidate.prediction_model,
            "deadline_forecast_s": (candidate.deadline_forecast_s * d.problem.steps
                                    if candidate.deadline_forecast_s is not None else None),
            "memory_occupancy_pct": cap.get("profile_hbm_pressure_percent"),
            "memory_feasibility": "CONFIGURED_BUDGET" if known_fit else cap["memory_capacity_class"],
            "memory_evidence": cap, "applicability": domain, "confidence": confidence,
            "provenance": candidate.provenance, "calibration_file": candidate.calibration_file,
            "recommendation_basis": "VERSIONED_CALIBRATION" if candidate.calibration_provenance == "versioned" else "LEGACY_CALIBRATION",
            "target_validation": "PENDING_INDEPENDENT_MEASUREMENT",
            "calibration_signature": candidate.calibration_signature_id, "calibrated_sizes": sizes, "interval_s": uncertainty,
            "work_per_gpu": 2 * d.problem.n**3 * d.problem.steps / candidate.ranks,
            "local_problem": (f"Nominal C block {d.problem.n // candidate.grid_rows} × "
                              f"{d.problem.n // candidate.grid_cols}" if candidate.grid_rows
                              else f"{d.problem.n // candidate.ranks} × {d.problem.n} owned compute rows"),
            "global_problem": f"{d.problem.n} × {d.problem.n}", "cohort": cohort,
            "communication_bytes": None, "communication_s": None, "forecast": index,
        }
        if candidate.topology_metrics:
            from autotuning.topology import communication_time
            row["communication_s"] = communication_time(d.problem.n, candidate.ranks, candidate.decomposition,
                                                        candidate.model_dump(), candidate.topology_metrics) * d.problem.steps
        row["eligible"] = fits and (known_fit or d.resources.allow_unknown_memory)
        if not fits:
            row["reason"] = "Predicted memory exceeds the configured or archived upper bound."
        elif not row["eligible"]:
            row["reason"] = "Runtime memory capacity is unknown. A conditional recommendation requires explicit opt-in."
        rows.append(row)
    return rows


def _stencil_rows(d, platform, profile, known_placement):
    r, c = d.resources, d.capabilities
    rows, rejected = [], []
    if "3d" not in c.decompositions or "mpi" not in c.communication_backends or "explicit" not in c.memory_modes:
        return rows, [{"platform": platform, "reason": "The current analytical stencil contract requires 3D, MPI and explicit memory."}]
    # No assumptions about available network or allocation geometry are made for the analytical adapter.
    for ranks in dict.fromkeys(r.gpu_candidates):
        matching = [x for x in d.coefficients if x.platform.lower() == platform and x.ranks == ranks
                    and x.precision == d.application.precision and x.communication_backend == "mpi"
                    and x.memory_mode == "explicit" and x.compute_backend in c.compute_backends]
        contexts = matching or [None]
        for coeff in contexts:
            row = {"platform": platform, "architecture": profile.gpu_model, "ranks": ranks, "eligible": False,
                   "decomposition": "3d", "strategy": "mpi", "memory": "explicit", "status": "ANALYTICAL_ONLY"}
            try:
                geometry = stencil_distribution(d, ranks)
                row.update(grid=geometry["grid"], memory_gib=geometry["peak_bytes"] / 1024**3,
                           local_problem=" × ".join(map(str, geometry["local_dimensions"])),
                           communication_bytes=geometry["send_bytes_per_gpu"],
                           memory_breakdown=geometry["memory_breakdown"],
                           global_problem=" × ".join(map(str, (d.problem.nx, d.problem.ny, d.problem.nz))))
                if (r.max_gpus is not None and ranks > r.max_gpus):
                    raise ValueError("GPU count exceeds requested limits.")
                if coeff is None:
                    raise ValueError("Missing precision-, backend- and allocation-matched stencil coefficients.")
                if (coeff.nodes != (ranks + coeff.ranks_per_node - 1) // coeff.ranks_per_node
                        or coeff.ranks_per_node > ranks
                        or (r.node_candidates and coeff.nodes not in r.node_candidates)
                        or (r.gpus_per_node and coeff.ranks_per_node not in r.gpus_per_node)
                        or (r.max_nodes is not None and coeff.nodes > r.max_nodes)
                        or (known_placement and coeff.ranks_per_node > max(known_placement))):
                    raise ValueError("Allocation is outside the requested or recorded placement limits.")
                cap = r.hbm_budget_mib
                upper = cap or profile.hardware.get("GPU memory in calibration (MiB)")
                occupancy = 100 * geometry["peak_bytes"] / (upper * 1024**2) if upper else None
                if occupancy is not None and occupancy > 100 * (1 - r.memory_margin):
                    raise ValueError("Stencil resident buffers exceed the HBM upper bound after margin.")
                if r.host_budget_mib and d.memory.host_bytes_per_rank is not None and (
                        coeff.ranks_per_node * d.memory.host_bytes_per_rank > r.host_budget_mib * 1024**2):
                    raise ValueError("Stencil host buffers exceed the per-node host budget.")
                model = analytical_stencil(d, geometry, coeff)
                seconds = model["seconds"]
                if not isfinite(seconds) or seconds <= 0:
                    raise ValueError("The supplied coefficients do not yield a finite application time.")
                power = d.optimization.assumed_gpu_power_w
                missing_host = bool(r.host_budget_mib and d.memory.host_bytes_per_rank is None)
                if d.optimization.deadline_policy == "upper-bound":
                    raise ValueError("Analytical stencil estimates lack independently evaluated upper bounds.")
                deadline = d.optimization.deadline_s
                violates_deadline = deadline is not None and seconds > deadline
                work = (d.compute.flops_per_grid_point * geometry["global_points"] * d.problem.steps
                        if not d.phases else None)
                cohort = _canonical({"type": "analytical-stencil", "platform": platform,
                                     "coefficient_source": coeff.source})
                row.update(nodes=coeff.nodes, ranks_per_node=coeff.ranks_per_node, backend=coeff.compute_backend,
                           seconds=seconds, gflops=work / seconds / 1e9 if work is not None else None,
                           prediction_model="analytical stencil", mean_gpu_power_w=power,
                           deadline_forecast_s=seconds if deadline is not None else None,
                           gpu_seconds=seconds * ranks,
                           energy_j=seconds * ranks * power if power else None, power_source="assumption" if power else None,
                           memory_occupancy_pct=occupancy, memory_feasibility="CONFIGURED_BUDGET" if cap else "UNKNOWN",
                           applicability="Analytical stencil", confidence="User-supplied sustained coefficients",
                           provenance="ANALYTICAL", source=coeff.source, coefficient_id=_canonical(coeff.model_dump()),
                           recommendation_basis="APPLICATION_SPECIFIC_ANALYTICAL_COEFFICIENTS",
                           target_validation="PENDING_APPLICATION_VALIDATION",
                           eligible=bool(cap or r.allow_unknown_memory),
                           work_per_gpu=model["work_per_gpu"], cohort=cohort, breakdown=model["breakdown"],
                           critical_path_lower_s=model.get("critical_path_lower_s"),
                           roofline={"intensity": model["arithmetic_intensity"], "roofline_flops_s": model["roofline_flops_s"],
                                     "throughput": coeff.sustained_gpu_flops_s, "bandwidth": coeff.gpu_memory_bandwidth_bytes_s})
                if missing_host:
                    row["eligible"], row["reason"] = False, "Host budget requires a host footprint."
                elif not row["eligible"]:
                    row["reason"] = "Provide an HBM budget or allow conditional recommendations."
                if d.optimization.objective == "energy" and power is None:
                    row["eligible"], row["reason"] = False, "Provide a power assumption to rank analytical energy."
                if violates_deadline:
                    rejected.append(dict(row, eligible=False, reason="Analytical estimate exceeds the requested deadline."))
                else:
                    rows.append(row)
            except ValueError as exc:
                rejected.append({**row, "reason": str(exc)})
    return rows, rejected


def _rank_groups(rows, objective):
    groups = {}
    for row in rows:
        if row.get("eligible"):
            groups.setdefault(row["cohort"], []).append(row)
    recommendations = []
    for candidates in groups.values():
        projection = [{"predicted_s": r["seconds"], "predicted_gpu_seconds": r["gpu_seconds"],
                       "predicted_gpu_energy_j": r["energy_j"], "calibration_file": r.get("calibration_file", ""),
                       "row": r} for r in candidates]
        frontier = ranked_candidates(projection, "pareto", pareto_policy="balanced" if objective == "balanced" else "fastest")
        for p in frontier:
            p["row"]["pareto_optimal"] = p["pareto_optimal"]
        if objective in {"pareto", "balanced"}:
            ranked = frontier
        elif objective in {"min-gpus", "min-nodes"}:
            key = "ranks" if objective == "min-gpus" else "nodes"
            ranked = sorted(frontier, key=lambda p: (p["row"][key], p["predicted_s"]))
        else:
            metric = "gpu-seconds" if objective == "deadline" else objective
            ranked = ranked_candidates(frontier, metric)
        for index, entry in enumerate(ranked, 1):
            entry["row"]["rank"] = index
        best = ranked[0]["row"]
        best["explanation"] = (f"{best['strategy']} on {best['ranks']} GPUs and {best['nodes']} node(s) gives "
                               f"the {REASONS[objective]} among {len(ranked)} compatible eligible candidates.")
        recommendations.append(best)
    sizes = {}
    for row in rows:
        if row.get("seconds") and row.get("cohort") and row["eligible"]:
            # Only use a baseline with the same implementation and GPU memory semantics.
            key = tuple(row.get(k) for k in ("cohort", "platform", "decomposition", "strategy", "backend", "memory",
                                            "effective_memory", "summa_bk"))
            sizes.setdefault(key, []).append(row)
    for group in sizes.values():
        baseline = min((r["seconds"] for r in group if r["ranks"] == 1), default=None)
        if baseline:
            for row in group:
                row["speedup"] = baseline / row["seconds"]
                row["efficiency_pct"] = 100 * row["speedup"] / row["ranks"]
    return recommendations


def calibration_advice(d, failures=()):
    f = fingerprint(d).features
    p, r = d.problem, d.resources
    plan = []
    committed = tuple(x for x in sorted(set(r.gpu_candidates)) if not r.max_gpus or x <= r.max_gpus)
    sizes = [p.n] if p.n else ([p.nx, p.ny, p.nz] if all((p.nx, p.ny, p.nz)) else None)
    def add(feature, experiment, why):
        plan.append({"feature": feature, "experiment": experiment, "why": why, "problem_dimensions": sizes,
                     "suggested_gpu_counts": committed[:2], "coverage": "Initial workload characterization"})
    adapter, _ = adapter_for(d)
    if adapter != "mgxbench_fp64_gemm":
        add("Application-specific timing", "Profile a small validated application run",
            "Record the device placement, effective precision, scaling and per-phase measured time.")
        if f["FLOPs"].value is None or f["Memory traffic (B)"].value is None or not d.coefficients:
            add("Sustained compute and memory traffic", "Profile the kernel and measure memory bandwidth",
                "Timing estimates depend on sustained application throughput and bytes transferred.")
        if d.communication.pattern != "none":
            add("Communication coefficients", f"Measure {d.communication.pattern.replace('_', ' ')}",
                "Measure relevant payload sizes, operation, peers and topology for the application's backend.")
    if failures or adapter == "mgxbench_fp64_gemm":
        add("Coverage and validation", "Calibrate compatible configurations and reserve independent measurements",
            "Record validated repetitions, allocation, problem size and timing protocol before comparing predictions.")
    if adapter == "mgxbench_fp64_gemm" and committed:
        c = d.capabilities
        decomp = next((x for x in c.decompositions if x in ("1d", "2d")), None)
        backend = next((x for x in c.compute_backends if x in ("cuda", "cublas")), None)
        strategies = [x for x in c.communication_backends if x in STRATEGIES]
        if c.summa_grid:
            decomp, ranks = ("2d" if "2d" in c.decompositions else None), c.summa_grid[0] * c.summa_grid[1]
        else:
            ranks = committed[0]
        sizes = sorted({p.n * fraction // (8 * ranks) * ranks for fraction in (2, 3, 4, 5, 6)} - {0})
        if decomp and backend and strategies and c.memory_modes and ranks in committed and len(sizes) >= 2:
            command = ["python3", "-m", "autotuning.predictive", "calibrate", "--decomposition", decomp,
                       "--ranks", str(ranks), "--sizes", *map(str, sizes), "--compute-backend", backend,
                       "--memory", c.memory_modes[0], "--libraries", *strategies,
                       "--warmup", "2", "--repeats", "3", "--model", "results/advisor-model-v1.json",
                       "--output", "results/advisor-calibration-v1"]
            if c.summa_grid:
                command += ["--grid-rows", str(c.summa_grid[0]), "--grid-cols", str(c.summa_grid[1])]
            if decomp == "2d" and c.summa_bk:
                command += ["--bks", str(c.summa_bk)]
            plan[-1].update(calibration_sizes=sizes, held_out_size=p.n, proposed_command=shlex.join(command))
    return plan


def advise(d: Descriptor, platforms, *, calibration=None, topology=None, energy=None):
    profiles = load_profiles()
    platforms = tuple(dict.fromkeys(p.lower() for p in platforms))
    if platforms == ("auto",):
        platforms = tuple(profiles)
    if not platforms or set(platforms) - profiles.keys():
        raise ValueError("Choose a configured HPC platform or AUTO.")
    adapter, unsupported = adapter_for(d)
    records, rejected, forecasts = [], [], []
    models = {}
    counts = {"considered": 0, "ranked": 0, "memory_rejected": 0}
    for platform in platforms:
        if unsupported or d.provenance.classification == "synthetic":
            rejected.append({"platform": platform, "reason": unsupported or "Synthetic inputs support characterization only."})
            continue
        if adapter == "distributed_3d_stencil":
            from dashboard.services.prediction import calibrations
            inventory = calibrations(platform)
            placement = {int(item["signature"]["gpus_per_node"]) for item in inventory
                         if item["signature"].get("gpus_per_node")}
            rows, failures = _stencil_rows(d, platform, profiles[platform], placement)
            counts["considered"] += len(rows) + len(failures)
            records.extend(rows)
            rejected.extend(failures)
            continue
        locations = calibration_locations(platform)
        if calibration:
            if len(platforms) != 1 or str(Path(calibration).resolve()) not in locations:
                raise ValueError("Select a discovered calibration campaign for one platform.")
            locations = [str(Path(calibration).resolve())]
        if not locations:
            rejected.append({"platform": platform, "reason": "No compatible GEMM calibration is configured."})
        for source in locations:
            reports, failures = _gemm(d, platform, source, topology, energy)
            rejected.extend(failures)
            for report in reports:
                if report.failure_reason:
                    rejected.append({"platform": platform, "source": source, "reason": report.failure_reason})
                for entry in report.rejections:
                    diagnostic = dict(entry.model_dump(), platform=platform, forecast=len(forecasts))
                    if entry.predicted_s is not None or entry.memory_preflight_estimate:
                        diagnostic["cohort"] = _gemm_cohort(report, entry.measurement_protocol, entry.output_distribution,
                                                            input_distribution=input_placement(entry.decomposition, entry.library)
                                                            if entry.decomposition and entry.library else None,
                                                            memory_contract=getattr(entry, "memory_comparison_contract", None),
                                                            backend=entry.compute_backend)
                    rejected.append(diagnostic)
                counts["considered"] += report.search_space.get("initial_candidates", 0)
                counts["memory_rejected"] += report.search_space.get("memory_rejected", 0)
                records.extend(_gemm_rows(d, report, len(forecasts), models))
                forecasts.append(report)
    recommendations = _rank_groups(records, d.optimization.objective)
    counts["ranked"] = sum(bool(row.get("eligible")) for row in records)
    status = ("ANALYTICAL_ONLY" if adapter == "distributed_3d_stencil" and records else
              "OUT_OF_DISTRIBUTION" if unsupported and d.application.adapter else
              "PREDICTED" if recommendations else "CONDITIONAL_EVIDENCE" if records else "INSUFFICIENT_DATA")
    target_validation = ("PENDING_INDEPENDENT_MEASUREMENT" if adapter == "mgxbench_fp64_gemm" and records else
                         "PENDING_APPLICATION_VALIDATION" if adapter == "distributed_3d_stencil" else "UNAVAILABLE")
    return Advice(adapter=adapter, workload_support=workload_support(adapter), target_validation=target_validation,
                  objective=d.optimization.objective, status=status, candidates=records,
                  rejected=rejected, recommendations=recommendations, forecasts=forecasts, search=counts,
                  calibration=calibration_advice(d, rejected))


def execution_forecast(advice, row):
    """Register the existing GEMM command/validation/SLURM adapter through one contract."""
    if advice.adapter != "mgxbench_fp64_gemm" or not row.get("eligible"):
        raise ValueError("Execution requires an eligible candidate from the registered GEMM adapter.")
    report = advice.forecasts[row["forecast"]]
    def matches(candidate, forecast):
        return (candidate.library == forecast["strategy"] and candidate.ranks == forecast["ranks"]
                and candidate.calibration_file == forecast["calibration_file"]
                and candidate.summa_bk == forecast["summa_bk"]
                and ([candidate.grid_rows, candidate.grid_cols] if candidate.grid_rows else None) == forecast["grid"])
    comparable = [x for x in advice.candidates if x.get("forecast") == row["forecast"]
                  and x["cohort"] == row["cohort"] and x["eligible"]]
    best = next(candidate for candidate in report.ranking if matches(candidate, row))
    ranking = [best, *(candidate for candidate in report.ranking if candidate is not best
                       and any(matches(candidate, item) for item in comparable))]
    return report.model_copy(update={"best": best, "ranking": ranking})
