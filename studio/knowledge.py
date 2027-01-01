"""Benchmark evidence, compatible recommendations, and live Pareto projections."""

from __future__ import annotations

import hashlib
import json
import math
import re
from argparse import Namespace
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from autotuning.predictive import (
    LIBRARIES, PREDICTION_MODELS, SIGNATURE_SCHEMA, calibrated_candidates, key, load_model,
)
from autotuning.resource_selection import OBJECTIVES, ranked_candidates

ROOT = Path(__file__).resolve().parents[1]
CONFIGURATION_FIELDS = (
    "decomposition", "compute_backend", "memory", "ranks", "library", "grid_rows",
    "grid_cols", "summa_bk",
)
PROTOCOL_FIELDS = (
    "repeats", "warmup", "warmup_mode", "inner_loops", "device_map", "launcher",
    "launcher_args", "memory_preflight", "validation_mode", "validation_seed",
)
SOFTWARE_FIELDS = ("modules", "cuda", "mpi", "library_versions", "runtime", "binaries")
AMBIGUOUS_ORIGINS = {"SYNTHETIC", "PREDICTED", "EXTRAPOLATED", "ESTIMATED", "UNVERIFIED"}


@dataclass(frozen=True)
class PredictionRequest:
    platform: str
    size: int
    ranks: tuple[int, ...] = (1, 2, 4)
    decomposition: str = "2d"
    compute_backend: str = "cublas"
    memory: str = "explicit"
    objective: str = "pareto"
    pareto_policy: str = "balanced"
    prediction_model: str = "AUTO"
    libraries: tuple[str, ...] = ("AUTO",)
    grid_rows: int | None = None
    grid_cols: int | None = None
    summa_bk: int | None = None
    max_nodes: int | None = 1
    output_distribution: str | None = None
    calibration: str | None = None
    topology_metrics: str | None = None
    energy_metrics: str | None = None
    gpu_model: str | None = None

    def __post_init__(self):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", self.platform):
            raise ValueError("Invalid platform identifier.")
        if not self.ranks or any(type(n) is not int or n <= 0 for n in (self.size, *self.ranks)):
            raise ValueError("Matrix dimension and GPU counts must be positive integers.")
        if self.objective not in OBJECTIVES or self.pareto_policy not in ("fastest", "balanced"):
            raise ValueError("Unknown optimization policy.")
        if self.prediction_model not in PREDICTION_MODELS:
            raise ValueError("Unknown prediction model.")
        if self.libraries != ("AUTO",) and (
            not self.libraries or any(library not in LIBRARIES for library in self.libraries)
        ):
            raise ValueError("Select supported communication strategies or AUTO.")
        if (self.grid_rows is None) != (self.grid_cols is None):
            raise ValueError("Provide both process-grid dimensions.")
        if self.grid_rows is not None and (
            self.grid_rows <= 0 or self.grid_cols <= 0 or self.grid_rows * self.grid_cols not in self.ranks
        ):
            raise ValueError("Process grid must match a requested GPU count.")


def _json(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _hash(raw):
    return hashlib.sha256(raw).hexdigest()


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _benchmark_source(record, report):
    for location in record.get("result_locations") or []:
        path = Path(location)
        if path.is_dir():
            path /= "benchmark.json"
        try:
            raw = path.read_bytes()
            if json.loads(raw) == report:
                return str(path), _hash(raw)
        except (OSError, ValueError):
            continue
    return None, None


def _gpu_models(inventory):
    return sorted({gpu["name"] for gpu in inventory if isinstance(gpu.get("name"), str)})


def _node_count(allocation):
    value = allocation.get("SLURM_NNODES")
    return int(value) if isinstance(value, (str, int)) and str(value).isdigit() and int(value) > 0 else None


def _explicitly_unmeasured(document):
    return document.get("synthetic") or any(
        isinstance(document.get(field), str) and document[field].upper() in AMBIGUOUS_ORIGINS
        for field in ("provenance", "data_origin")
    )


def measurement_rows(records):
    """Index validated JSON reports already archived by the scheduler service."""
    points, seen = [], set()
    for record in records:
        report = record.get("measured")
        if (record.get("measurement_validated") is not True or not isinstance(report, dict)
                or report.get("schema_version") != 2 or _explicitly_unmeasured(report)
                or _explicitly_unmeasured(record)):
            continue
        environment = report.get("environment") or {}
        args = report.get("command_args") or {}
        allocation = environment.get("allocation") or {}
        inventory = environment.get("gpu_inventory") or []
        user = environment.get("user") or {}
        source, digest = _benchmark_source(record, report)
        for row in report.get("results") or []:
            ranks, size, seconds = row.get("ranks"), row.get("size"), row.get("median_s")
            if (row.get("validated") is not True or _explicitly_unmeasured(row)
                    or type(ranks) is not int or ranks <= 0 or type(size) is not int or size <= 0
                    or not _positive(seconds) or row.get("precision") != "FP64"
                    or row.get("operation") != "C=AB"
                    or row.get("seconds_semantics") != "mean_seconds_per_multiplication"):
                continue
            configuration = {name: row.get(name, args.get(name)) for name in CONFIGURATION_FIELDS}
            origin_id = digest or (record.get("platform"), record.get("job_id"), report.get("run_id"),
                                   record.get("id"))
            identity = origin_id, tuple(configuration.values())
            if identity in seen:
                continue
            seen.add(identity)
            points.append({
                **configuration, "platform": str(record["platform"]).lower(), "size": size,
                "data_origin": "MEASURED", "seconds": seconds, "gpu_seconds": ranks * seconds,
                "gflops": 2 * size**3 / (seconds * 1e9), "statistic": "median",
                "nodes": _node_count(allocation), "gpu_models": _gpu_models(inventory),
                "gpu_placement": {"allocation": allocation, "rank_placement": user.get("rank_placement"),
                                  "device_map": args.get("device_map"), "inventory": inventory},
                "software": {field: environment.get(field) for field in SOFTWARE_FIELDS},
                "topology": environment.get("gpu_topology"), "network": environment.get("interconnect"),
                "protocol": {**{field: args.get(field) for field in PROTOCOL_FIELDS},
                             **{field: row.get(field) for field in (
                                 "effective_memory", "timing_scope", "precision", "operation", "execution_path",
                                 "input_distribution", "output_distribution", "validation_protocol",
                                 "seconds_semantics")},
                             "measurement": report.get("measurement")},
                "gpu_compute_capabilities": (record.get("measurement_signature") or {}).get(
                    "gpu_compute_capabilities"),
                "job_energy": record.get("energy"), "validated": True,
                "memory_preflight": {"policy": args.get("memory_preflight"),
                                     "reports": [group for group in (report.get("memory_preflight") or [])
                                                 if group.get("library") == row["library"]]},
                "timestamp_utc": report.get("timestamp_utc"), "job_id": record.get("job_id"),
                "experiment_id": record.get("id"), "run_id": report.get("run_id"),
                "git_commit": record.get("remote_git_commit") or user.get("git_commit"),
                "source": source, "source_sha256": digest,
                "allocation_id": str(user.get("allocation_id") or record.get("job_id") or "") or None,
            })
    return points


def _cohort(point):
    # GPU counts and algorithm configurations vary within a comparison. Keep the
    # execution contract, hardware family, environment and timing metric fixed.
    fields = ("platform", "size", "data_origin", "statistic", "decomposition", "compute_backend",
              "memory", "gpu_models", "nodes", "topology", "network", "software", "protocol")
    return _json({field: point.get(field) for field in fields})


def _project(points):
    return [dict(point=point, predicted_s=point["seconds"], predicted_gpu_seconds=point["gpu_seconds"],
                 predicted_gpu_energy_j=point.get("gpu_energy_j"),
                 calibration_file=point.get("calibration_file") or point.get("source") or "",
                 **{field: point.get(field) for field in ("library", "grid_rows", "grid_cols", "summa_bk")})
            for point in points]


def pareto_rows(points):
    """Recompute the shared MGXBench balanced frontier by scientific cohort."""
    groups = defaultdict(list)
    for point in points:
        if _positive(point.get("seconds")) and _positive(point.get("gpu_seconds")):
            groups[_cohort(point)].append(point)
    result = []
    for cohort, group in groups.items():
        rows = ranked_candidates(_project(group), "pareto", pareto_policy="balanced")
        frontier = [row for row in rows if row["pareto_optimal"]]
        fastest = min(row["predicted_s"] for row in frontier)
        cheapest = min(row["predicted_gpu_seconds"] for row in frontier)
        for row in rows:
            labels = []
            if row is frontier[0]:
                labels.append("Pareto balanced")
            if row["pareto_optimal"] and row["predicted_s"] == fastest:
                labels.append("Time-optimal")
            if row["pareto_optimal"] and row["predicted_gpu_seconds"] == cheapest:
                labels.append("Resource-optimal")
            if not labels:
                labels.append("Other nondominated" if row["pareto_optimal"] else "Dominated")
            result.append(dict(row["point"], classification=labels[0], classifications=labels,
                               comparison_cohort=_hash(cohort.encode())[:12],
                               balanced_score=row.get("pareto_balanced_score")))
    return result


def _gpu_matches(models, requested):
    if not requested:
        return True
    # Device selectors may use the family (V100) or a complete observed model.
    name = re.sub(r"^nvidia\s+", "", requested.casefold().strip())
    pattern = r"(?<!\w)" + re.escape(name) + r"(?!\w)"
    return bool(models) and all(re.search(pattern, model.casefold()) for model in models)


def _matches_workload(point, request):
    return (point["platform"] == request.platform.lower() and point["ranks"] in request.ranks
            and _gpu_matches(point["gpu_models"], request.gpu_model)
            and (request.max_nodes is None or point["nodes"] is not None and point["nodes"] <= request.max_nodes)
            and all(getattr(request, name) in (None, "auto", point[name]) for name in (
                "decomposition", "compute_backend", "memory", "grid_rows", "grid_cols", "summa_bk"))
            and (request.libraries == ("AUTO",) or point["library"] in request.libraries)
            and (request.output_distribution is None
                 or point["protocol"]["output_distribution"] == request.output_distribution))


def _forecast_points(request):
    platform = request.platform.lower()
    model_path = Path(request.calibration).expanduser().resolve() if request.calibration else (
        ROOT / "autotuning" / "models" / platform)
    options = asdict(request)
    options.update(ranks=request.ranks[0], rank_options=request.ranks, auto_model=str(model_path),
                   offline_profile=True, auto_validate=False, node_options=(),
                   gpus_per_node_options=(), libraries=list(request.libraries), memory_preflight="auto")
    if request.objective != "pareto":
        options["pareto_policy"] = "fastest"
    try:
        candidates, rejected = calibrated_candidates(ROOT, Namespace(**options))
    except (OSError, ValueError, ImportError, KeyError, TypeError) as error:
        return [], {}, [], str(error)
    sources, points = {}, []
    for row in candidates:
        path = row["calibration_file"]
        if path not in sources:
            try:
                model = load_model(path)
                sources[path] = (model, _hash(Path(path).read_bytes()))
            except (OSError, ValueError):
                continue
        model, digest = sources[path]
        signature = model["signature"]
        if not _gpu_matches(row["gpu_models"], request.gpu_model):
            continue
        # Admit interpolation and calibrated sizes. A long extrapolation from
        # small legacy cases does not support a live recommendation.
        if row["extrapolated"]:
            continue
        candidate = next((candidate for candidate in model["candidates"] if key(candidate) == key(row)), None)
        if candidate is None:
            continue
        observations = [dict(sample) for sample in candidate["measurements"]]
        seconds = row["predicted_s"]
        points.append({
            **row, "data_origin": "PREDICTED", "platform": platform, "size": request.size,
            "seconds": seconds, "statistic": "median", "gpu_seconds": row["predicted_gpu_seconds"],
            "predicted_gflops": 2 * request.size**3 / (seconds * 1e9),
            "gpu_energy_j": row.get("predicted_gpu_energy_j"), "topology": row["local_topology_sha256"],
            "gpu_compute_capabilities": signature.get("gpu_compute_capabilities"),
            "software": {"versions": signature.get("software"), "runtime": signature.get("runtime_settings"),
                         "binary_sha256": signature.get("binary_sha256")}, "protocol": {
                "measurement_protocol": row["measurement_protocol"], "input_distribution": row["input_distribution"],
                "output_distribution": row["output_distribution"], "memory": row["memory_comparison_contract"],
                "driver_versions": signature.get("driver_versions"),
            },
            "calibration_evidence": {
                "path": path, "sha256": digest, "signature": signature,
                "measurements": observations,
            },
        })
    calibration_inputs = [
        {"path": path, "sha256": digest, "sources": [
            {field: sample.get(field) for field in ("source_sha256", "allocation_id")}
            for candidate in model["candidates"] for sample in candidate["measurements"]
        ]}
        for path, (model, digest) in sources.items()
    ]
    return points, rejected, calibration_inputs, None


def _calibration_scope(cohort_id, points):
    first = points[0]
    # Only claim the range shared by all the candidates being compared.
    lower = max(point["calibration_size_range"][0] for point in points)
    upper = min(point["calibration_size_range"][1] for point in points)
    return {
        "id": cohort_id, "platform": first["platform"], "gpu_models": first["gpu_models"],
        "ranks": sorted({point["ranks"] for point in points}), "nodes": first["nodes"],
        "decomposition": first["decomposition"], "compute_backend": first["compute_backend"],
        "memory": first["memory"], "input_distribution": first["input_distribution"],
        "output_distribution": first["output_distribution"],
        "measurement_protocol": first["measurement_protocol"],
        "calibration_size_range": [lower, upper],
        "calibration_files": sorted({point["calibration_file"] for point in points}),
    }


def recommend_similar(request: PredictionRequest, records=(), *, calibration_cohort: str | None = None):
    """Use measured equivalents, or apply the existing engine to a supported target."""
    measured = measurement_rows(records)
    related = [point for point in measured if _matches_workload(point, request)]
    base = {"schema_version": 1, "request": asdict(request), "best_measured": None, "forecast": None,
            "related_measurements": related}
    exact = [point for point in related if point["size"] == request.size]
    if exact:
        energy_available = all(point.get("gpu_energy_j") for point in exact)
        comparable = len({_cohort(point) for point in exact}) == 1
        ranked = []
        if comparable and (request.objective != "energy" or energy_available):
            ranked = ranked_candidates(_project(exact), request.objective, pareto_policy=request.pareto_policy)
        return dict(base, status="EXACT_MATCH", evidence=exact,
                    best_measured=ranked[0]["point"] if ranked else None,
                    reason=("Validated measurements match the requested workload." if ranked else
                            "Matching measurements are available. Choosing a winner requires a common protocol "
                            "and evidence for the requested objective."),
                    limitations=["Exact matches cover the configurations represented in the archived results."])
    points, rejected, calibration_inputs, failure = _forecast_points(request)
    if not points:
        return dict(base, status="INSUFFICIENT_EVIDENCE", reason=failure or
                    "The target falls outside compatible calibration coverage. "
                    "Collect additional validated measurements around the target dimension.",
                    limitations=["The live demonstration alone does not establish prediction accuracy."],
                    rejected_models=rejected)
    cohorts = defaultdict(list)
    for point in points:
        cohorts[_hash(_cohort(point).encode())].append(point)
    scopes = {cohort_id: _calibration_scope(cohort_id, group) for cohort_id, group in cohorts.items()}
    if len(cohorts) > 1:
        base["calibration_options"] = sorted(scopes.values(), key=lambda scope: (scope["ranks"], scope["id"]))
    if calibration_cohort is None and len(cohorts) == 1:
        calibration_cohort = next(iter(cohorts))
    if calibration_cohort not in cohorts:
        reason = ("Eligible forecasts use different timing, hardware, or placement contracts. "
                  "Select one calibration cohort." if calibration_cohort is None else
                  "The selected calibration cohort no longer covers this request. Run the prediction again.")
        return dict(base, status="INSUFFICIENT_EVIDENCE", reason=reason,
                    limitations=[], alternatives=points, rejected_models=rejected)
    scope = scopes[calibration_cohort]
    points = cohorts[calibration_cohort]
    calibration_inputs = [source for source in calibration_inputs if source["path"] in scope["calibration_files"]]
    ranked = ranked_candidates(_project(points), request.objective, pareto_policy=request.pareto_policy)
    points = [dict(row["point"], **{name: row.get(name) for name in ("pareto_optimal", "pareto_balanced_score")})
              for row in ranked]
    best = points[0]
    limitations = [
        "Forecasts use archived median GEMM timings. GPU memory and runtime still require allocation checks.",
    ]
    if best["calibration_provenance"] == "legacy-unverified":
        limitations.append("The selected calibration uses legacy provenance. A matching live signature is unavailable.")
    if not best.get("prediction_interval_s"):
        limitations.append("Prediction uncertainty cannot be quantified from this calibration.")
    timestamp = datetime.now(timezone.utc).isoformat()
    event = {
        "schema_version": "1.0", "stream": "prediction", "sequence": 1,
        "event_type": "prediction_generated", "timestamp": timestamp,
        "platform": request.platform.lower(), "job_id": None, "source": "MGXBench autotuning",
        "data_origin": best["data_origin"],
        "metrics": {name: best[name] for name in ("seconds", "gpu_seconds") if name in best},
    }
    return dict(base, status="SIMILAR_WORKLOAD", reason="The requested size is within eligible calibration coverage.",
                limitations=limitations, forecast={
                    "timestamp_utc": timestamp, "request": asdict(request), "event": event,
                    "platform": request.platform.lower(), "best": best, "ranking": points,
                    "rejected_models": rejected, "calibration_inputs": calibration_inputs,
                    "calibration_scope": scope,
                })


def prediction_validation(recommendation, record):
    """Compare a previously generated forecast with an independent signed measurement."""
    forecast = recommendation.get("forecast") or {}
    best = forecast.get("best")
    if not best:
        return {"status": "UNAVAILABLE", "reason": "A previously recorded forecast is required."}
    evidence = best["calibration_evidence"]
    signature = evidence["signature"]
    observed = record.get("measurement_signature") or {}
    if (signature.get("schema_version") != SIGNATURE_SCHEMA or not signature.get("id")
            or observed != signature):
        return {"status": "UNAVAILABLE", "reason": "A matching signed calibration and measured allocation are required."}
    rows = [row for row in measurement_rows([record])
            if row["platform"] == best["platform"] and row["size"] == best["size"]
            and row["protocol"]["execution_path"] == "distributed"
            and all(row[name] == best.get(name) for name in CONFIGURATION_FIELDS)]
    if len(rows) != 1:
        return {"status": "UNAVAILABLE", "reason": "One validated matching distributed measurement is required."}
    measured = rows[0]
    calibration_inputs = forecast.get("calibration_inputs") or [{"sources": evidence["measurements"]}]
    samples = [sample for model in calibration_inputs for sample in model["sources"]]
    allocations = {str(sample["allocation_id"]) for sample in samples if sample.get("allocation_id")}
    digests = {sample["source_sha256"] for sample in samples if sample.get("source_sha256")}
    if (not measured["allocation_id"] or not measured["source_sha256"]
            or any(not sample.get("allocation_id") or not sample.get("source_sha256") for sample in samples)
            or measured["allocation_id"] in allocations or measured["source_sha256"] in digests):
        return {"status": "UNAVAILABLE", "reason": "Disjoint allocations and original report hashes are required."}
    try:
        frozen_at = datetime.fromisoformat(forecast["timestamp_utc"])
        created_at = datetime.fromisoformat(record["timestamp"])
        measured_at = datetime.fromisoformat(measured["timestamp_utc"])
        if not frozen_at <= created_at <= measured_at:
            raise ValueError("Forecast was created after the job record.")
    except (KeyError, TypeError, ValueError):
        return {"status": "UNAVAILABLE", "reason": "Timestamps must show the forecast preceded the target job."}
    absolute = abs(best["seconds"] - measured["seconds"])
    return {"status": "COMPARABLE", "measured_s": measured["seconds"], "predicted_s": best["seconds"],
            "absolute_error_s": absolute, "relative_error": absolute / measured["seconds"],
            "measured_gpu_seconds": measured["gpu_seconds"], "predicted_gpu_seconds": best["gpu_seconds"],
            "measured_source": measured["source"], "measured_source_sha256": measured["source_sha256"],
            "job_id": measured["job_id"], "selection_regret": None}
