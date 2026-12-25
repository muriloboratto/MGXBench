"""Audit independent benchmark results against a Studio forecast."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from autotuning.predictive import SIGNATURE_SCHEMA, _interval_source_matches, load_model

MODULE_PATHS = {"NCCL_DIR", "NCCL_HOME", "NVSHMEM_HOME"}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _training_evidence(prediction):
    allocations, sources = set(), set()
    if not prediction.calibration_provenance:
        raise ValueError("The forecast has no calibration artifacts to audit.")
    for file, evidence in prediction.calibration_provenance.items():
        source = Path(file)
        if not evidence.get("sha256") or _sha256(source) != evidence["sha256"]:
            raise ValueError(f"Calibration artifact changed: {source}")
        model = load_model(source)
        if model["schema"] != SIGNATURE_SCHEMA:
            raise ValueError("Independent validation requires versioned calibration with traceable allocations.")
        for row in model["candidates"]:
            for record in row["measurements"] + row.get("independent_interval_measurements", []):
                if not isinstance(record, dict):
                    raise ValueError(f"Invalid calibration sample provenance: {source}")
                allocation, digest = record.get("allocation_id"), record.get("source_sha256")
                if not allocation or not digest:
                    raise ValueError(f"Calibration sample lacks allocation or source identity: {source}")
                allocations.add(str(allocation))
                sources.add(digest)
    return allocations, sources


def _match_source(prediction, path, allocated, calibration_hashes):
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest in calibration_hashes:
        raise ValueError("Benchmark report was already used in calibration or interval estimation.")
    data = json.loads(raw)
    if (data.get("schema_version") != 2 or data.get("provenance") == "SYNTHETIC"
            or data.get("synthetic") or data.get("failures") or data.get("skipped")):
        raise ValueError("Expected a successful MGXBench schema-2 benchmark report.")
    environment = data["environment"]["user"]
    if not isinstance(environment, dict):
        raise ValueError("The benchmark lacks structured validation environment metadata.")
    allocation_id = environment.get("allocation_id")
    signature_id = environment.get("calibration_signature_id")
    if not allocation_id or str(allocation_id) in allocated:
        raise ValueError("Validation requires an identified allocation disjoint from calibration and interval evidence.")
    if len(data["results"]) != 1:
        raise ValueError("Use a benchmark report containing one concrete candidate.")
    result = data["results"][0]
    if (result.get("validated") is not True or result.get("execution_path") == "local-gemm"
            or result.get("seconds_semantics") != "mean_seconds_per_multiplication"):
        raise ValueError("Report lacks a validated distributed GEMM measurement with the required timing units.")
    seconds = result["median_s"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Report has no positive finite measured median.")
    for index, candidate in enumerate(prediction.ranking):
        if candidate.calibration_signature_id != signature_id:
            continue
        signature = prediction.calibration_provenance[candidate.calibration_file]["signature"]
        benchmark = data["command_args"]
        runtime = data["environment"].get("runtime", {})
        signed_runtime = signature.get("runtime_settings", {})
        # Site modules can report installation locations beyond the signed runtime settings.
        runtime_settings = runtime.keys() - (MODULE_PATHS - signed_runtime.keys())
        if any(
            runtime.get(key) != signed_runtime.get(key)
            for key in runtime_settings | signed_runtime.keys()
            if key.startswith(("MM_PIPELINE_", "NCCL_", "NVSHMEM_", "UCX_"))
        ):
            continue
        if data["environment"].get("gpu_topology") is None or not data["environment"].get("gpu_inventory"):
            continue
        inventory_names = {device["name"] for device in data["environment"]["gpu_inventory"]}
        inventory_drivers = {device["driver_version"] for device in data["environment"]["gpu_inventory"]}
        if inventory_names != set(signature["gpu_models"]) or inventory_drivers != set(signature["driver_versions"]):
            continue
        if signature.get("rank_placement") and environment.get("rank_placement") != signature["rank_placement"]:
            continue
        if candidate.measurement_protocol["launcher"] in ("mpirun", "mpiexec", "srun"):
            observed = (data["environment"].get("mpi") if candidate.measurement_protocol["launcher"] == "mpirun"
                        else environment.get("launcher_version"))
            if observed != candidate.measurement_protocol["launcher_version"]:
                continue
        if benchmark.get("single_gpu_fast_path") not in (None, "off"):
            continue
        if result.get("nvshmem_source_slots") != getattr(candidate, "nvshmem_source_slots", None):
            continue
        sample = {"allocation_id": allocation_id, "source_sha256": digest}
        if _interval_source_matches(sample, path, candidate.model_dump(), signature, prediction.request.size, seconds):
            return index, {"path": str(path), "sha256": digest, "allocation_id": str(allocation_id),
                           "run_id": data["run_id"], "median_s": seconds, "provenance": "MEASURED"}
    raise ValueError("No candidate matches the report's signed environment, workload and measurement protocol.")


def validate_prediction(prediction, sources):
    """Compare a forecast against disjoint candidate reports, if available."""
    if not prediction or not prediction.best:
        raise ValueError("Run a prediction before validating it.")
    allocations, training_hashes = _training_evidence(prediction)
    matches, rejected, seen = {}, {}, set()
    for path in map(Path, sources):
        try:
            index, record = _match_source(prediction, path, allocations, training_hashes)
            if record["sha256"] in seen:
                continue
            matches.setdefault(index, []).append(record)
            seen.add(record["sha256"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rejected[str(path)] = str(exc)

    pairs = []
    for index, evidence in sorted(matches.items()):
        candidate = prediction.ranking[index]
        measured = median(row["median_s"] for row in evidence)
        pairs.append({
            "rank": index + 1, "strategy": candidate.library, "GPUs": candidate.ranks,
            "predicted_s": candidate.predicted_s, "forecast_provenance": candidate.provenance,
            "measured_s": measured, "measurement_provenance": "MEASURED",
            "absolute_error_s": abs(candidate.predicted_s - measured),
            "absolute_error_percent": 100 * abs(candidate.predicted_s - measured) / measured,
            "measured_gpu_seconds": measured * candidate.ranks, "evidence": evidence,
        })

    metrics = dict.fromkeys(("MAE (s)", "RMSE (s)", "MAPE (%)", "Median APE (%)", "Top-1 accuracy (%)",
                             "Top-3 accuracy (%)", "Selection regret (%)", "Calibration cost (s)"))
    if pairs:
        errors = [row["absolute_error_s"] for row in pairs]
        percentages = [row["absolute_error_percent"] for row in pairs]
        metrics.update({"MAE (s)": mean(errors), "RMSE (s)": math.sqrt(mean(value**2 for value in errors)),
                        "MAPE (%)": mean(percentages), "Median APE (%)": median(percentages)})
    contracts = {(row.input_distribution, row.output_distribution, row.memory_comparison_contract)
                 for row in prediction.ranking}
    if pairs and len(pairs) == len(prediction.ranking) and len(contracts) == 1 and None not in next(iter(contracts)):
        measured_best = min(row["measured_s"] for row in pairs)
        metrics.update({
            "Top-1 accuracy (%)": 100 * int(pairs[0]["measured_s"] == measured_best),
            "Top-3 accuracy (%)": 100 * int(any(row["measured_s"] == measured_best for row in pairs[:3])),
            "Selection regret (%)": 100 * (pairs[0]["measured_s"] - measured_best) / measured_best,
        })
    metrics.update({
        "Prediction overhead (s)": prediction.search_space.get("python_selection_and_prediction_seconds"),
        "Search-space reduction (%)": prediction.search_space.get("pre_prediction_search_reduction_percent"),
    })
    return {"metrics": metrics, "pairs": pairs, "rejected": rejected}
