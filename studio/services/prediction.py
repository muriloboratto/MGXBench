"""Bridge between Studio and the existing MGXBench autotuning engine."""

import argparse
import hashlib
import os
import re
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from autotuning.predictive import discover_models, load_model, mixed_ranking_contracts, rank_models
from autotuning.resource_selection import ranked_candidates
from autotuning.ucx import append_ucx_options, requested as ucx_requested, ucx_request
from studio.history import STUDIO_VERSION
from studio.schemas.prediction import Candidate, CandidateRejection, PredictionReport, PredictionRequest
from studio.services.results import load_profiles

ROOT = Path(__file__).resolve().parents[2]


def _platform_models(platform):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", platform):
        raise ValueError("Platform identifiers use alphanumeric characters, underscores and hyphens")
    return ROOT / "autotuning" / "models" / platform.lower()


def _resolve(path):
    return (ROOT / Path(path).expanduser()).resolve()


def _model_locations(platform):
    default = _platform_models(platform)
    profile = load_profiles().get(platform.lower())
    configured = [_resolve(path) for path in profile.calibration_paths] if profile else []
    ucx = sorted((ROOT / "experiments" / "SDUMONT-V100" / "ucx").glob("job-*/calibration.json")) if platform == "sdumont" else []
    return list(dict.fromkeys([*configured, default, *ucx]))


def calibration_locations(platform):
    """Return platform directories with discoverable models."""
    return [str(path) for path in _model_locations(platform) if path.exists() and discover_models(path)]


def _selected_model(request):
    if request.calibration:
        return _resolve(request.calibration)
    if ucx_requested(ucx_request(request)):
        for location in reversed(_model_locations(request.platform)):
            if not location.is_file():
                continue
            try:
                signature = load_model(location)["signature"]
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if ("ucx_platform" in signature and int(signature["ranks"]) in request.ranks
                    and request.decomposition in ("auto", signature["decomposition"])):
                return location
    locations = _model_locations(request.platform)
    return next((path for path in locations if path.is_file() or (path.is_dir() and discover_models(path))),
                locations[0])


def calibrations(platform):
    """Discover engine-readable models for the selected platform."""
    paths = dict.fromkeys(path for root in _model_locations(platform) if root.exists()
                          for path in discover_models(root))
    records = []
    for path in paths:
        try:
            model = load_model(path)
            signature = model["signature"]
            candidates = model["candidates"]
            records.append({
                "file": str(path),
                "schema": model["schema"],
                "signature": signature,
                "ranks": int(signature["ranks"]),
                "nodes": int(signature["slurm_nodes"]),
                "decomposition": signature["decomposition"],
                "compute_backend": model.get("compute_backend", "cuda"),
                "memory": model.get("memory", "explicit"),
                "libraries": sorted({row["library"] for row in candidates}),
                "calibrated_sizes": sorted({m["size"] for row in candidates for m in row["measurements"]}),
                "candidate_count": len(candidates),
            })
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return records


def _engine_args(request, model):
    options = request.model_dump(exclude={"platform", "precision", "calibration"})
    options.update(
        ranks=request.ranks[0],
        rank_options=list(request.ranks),
        node_options=list(request.nodes),
        gpus_per_node_options=list(request.gpus_per_node),
        libraries=list(request.libraries),
        auto_model=str(model),
        auto_validate=False,
        offline_profile=True,
        topology_metrics=str(_resolve(request.topology_metrics)) if request.topology_metrics else None,
        energy_metrics=str(_resolve(request.energy_metrics)) if request.energy_metrics else None,
    )
    return argparse.Namespace(**options)


def prediction_command(request):
    """Equivalent prediction-only CLI. Paths are shell-quoted."""
    model = _selected_model(request)
    command = [
        "python3", "benchmark.py", "--offline-profile", "--auto-model", os.path.relpath(model, ROOT),
        "--decomposition", request.decomposition, "--size", str(request.size),
        "--ranks", str(request.ranks[0]), "--libraries", *request.libraries,
        "--compute-backend", request.compute_backend, "--memory", request.memory,
        "--objective", request.objective, "--prediction-model", request.prediction_model,
        "--deadline-policy", request.deadline_policy, "--pareto-policy", request.pareto_policy,
        "--memory-preflight", request.memory_preflight,
    ]
    for name, values in (("rank-options", request.ranks), ("node-options", request.nodes),
                         ("gpus-per-node-options", request.gpus_per_node)):
        if values:
            command += [f"--{name}", *map(str, values)]
    for name in (
        "grid_rows", "grid_cols", "summa_bk", "output_distribution", "deadline",
        "gpu_power_w", "energy_metrics", "topology_metrics", "max_gpus", "max_nodes",
        "gpu_memory_mib", "max_hbm_occupancy", "max_host_memory_mib",
    ):
        value = getattr(request, name)
        if value is not None:
            if name in ("topology_metrics", "energy_metrics"):
                value = os.path.relpath(_resolve(value), ROOT)
            command += [f"--{name.replace('_', '-')}", str(value)]
    if request.hbm_safety_margin:
        command += ["--hbm-safety-margin", str(request.hbm_safety_margin)]
    if request.allow_oversubscription:
        command.append("--allow-oversubscription")
    append_ucx_options(command, ucx_request(request))
    return shlex.join(command)


def concrete_configuration(report):
    """Return the selected configuration for an authorized launcher."""
    best = report.best
    if best is None:
        raise ValueError("No candidate was selected")
    fields = {
        "library", "decomposition", "ranks", "nodes", "compute_backend", "memory",
        "grid_rows", "grid_cols", "summa_bk", "nvshmem_source_slots", "ucx",
    }
    return {"size": report.request.size, **best.model_dump(include=fields)}


def measurement_command(report):
    """Construct a concrete CLI without executing it."""
    config = concrete_configuration(report)
    command = ["python3", "benchmark.py", "--memory-preflight", report.request.memory_preflight]
    slots = config.get("nvshmem_source_slots")
    if slots is not None:
        command.insert(0, f"MGXBENCH_NVSHMEM_SOURCE_SLOTS={slots}")
    for key in ("decomposition", "size", "ranks", "library", "compute_backend",
                "memory", "grid_rows", "grid_cols", "summa_bk"):
        if config.get(key) is not None:
            option = "--libraries" if key == "library" else f"--{key.replace('_', '-')}"
            command += [option, str(config[key])]
    if report.request.max_host_memory_mib is not None:
        command += ["--max-host-memory-mib", str(report.request.max_host_memory_mib)]
    if report.request.hbm_safety_margin:
        command += ["--memory-safety-margin", str(report.request.hbm_safety_margin / 100)]
    if report.request.allow_oversubscription:
        command += ["--allow-oversubscription"]
    if config.get("ucx") is not None:
        if ucx_requested(config["ucx"]):
            append_ucx_options(command, config["ucx"])
        else:
            command.append("--ucx-baseline")
    if report.best.measurement_protocol:
        for key in ("launcher", "warmup_mode", "warmup", "repeats", "inner_loops", "device_map"):
            value = report.best.measurement_protocol.get(key)
            if value is not None:
                command += [f"--{key.replace('_', '-')}", str(value)]
    return shlex.join(command)


def _git(*args):
    try:
        result = subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True,
                                text=True, timeout=3, check=True)
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _selection(request, best):
    if request.objective == "pareto":
        rule = ("lowest equal-weight normalized time and GPU-seconds score on the Pareto frontier"
                if request.pareto_policy == "balanced" else "minimum predicted time on the time / GPU-seconds frontier")
    else:
        rule = {
            "time": "minimum predicted execution time",
            "gpu-seconds": "minimum predicted GPU-seconds",
            "energy": "minimum estimated GPU energy among candidates with power evidence",
        }[request.objective]
    return f"{best.library} / {best.decomposition.upper()} was selected for {rule} among ranked candidates."


def _calibration_evidence(rows):
    evidence = {}
    for row in rows:
        if row.calibration_file in evidence:
            continue
        path = Path(row.calibration_file)
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            signature = load_model(path)["signature"]
        except (KeyError, OSError, ValueError):
            digest, signature = None, None
        evidence[row.calibration_file] = {
            "sha256": digest,
            "signature": signature,
            "signature_id": row.calibration_signature_id,
            "verification": row.calibration_provenance,
        }
    return evidence


def predict(request: PredictionRequest) -> PredictionReport:
    """Rank actual archived calibrations without launching any executables."""
    model = _selected_model(request)
    search_space, diagnostics = {}, []
    common = dict(request=request, platform=request.platform.lower(), studio_version=STUDIO_VERSION,
                  mgxbench_version=_git("describe", "--tags", "--exact-match"),
                  git_commit=_git("rev-parse", "HEAD"), timestamp_utc=datetime.now(timezone.utc),
                  cli=prediction_command(request))
    if not model.exists() or (model.is_dir() and not discover_models(model)):
        return PredictionReport(**common, status="NO_ELIGIBLE_CANDIDATE",
                                failure_reason=f"No calibration at {model}. Select a matching calibration JSON "
                                               "or generate one with python -m autotuning.predictive calibrate --help.")
    try:
        rows, rejected = rank_models(ROOT, _engine_args(request, model), search_metrics=search_space,
                                     candidate_diagnostics=diagnostics)
    except (ValueError, OSError, ImportError, TypeError, KeyError, OverflowError) as exc:
        return PredictionReport(**common, status="NO_ELIGIBLE_CANDIDATE", failure_reason=str(exc),
                                search_space=search_space,
                                rejections=[CandidateRejection.model_validate(row) for row in diagnostics])
    ranking = [Candidate.model_validate({
        **row,
        "predicted_gflops": 2 * request.size**3 / (row["predicted_s"] * 1e9),
        "provenance": "EXTRAPOLATED" if row["extrapolated"] else "PREDICTED",
    }) for row in rows]
    return PredictionReport(
        **common, status="PREDICTED", best=ranking[0], ranking=ranking, search_space=search_space,
        rejections=[CandidateRejection.model_validate(row) for row in diagnostics],
        rejected_models=rejected, calibration_provenance=_calibration_evidence(ranking),
        environment_fingerprint=ranking[0].architecture_id,
        selection_explanation=_selection(request, ranking[0]), **mixed_ranking_contracts(rows),
    )


def pareto_points(candidates, x_metric, y_metric):
    """Reuse the engine's two-metric nondominance ranking for each displayed plane."""
    projected = []
    for candidate in candidates:
        x, y = getattr(candidate, x_metric, None), getattr(candidate, y_metric, None)
        if x is not None and y is not None:
            projected.append({"predicted_s": x, "predicted_gpu_seconds": y,
                              "calibration_file": candidate.calibration_file, "candidate": candidate})
    return ranked_candidates(projected, "pareto")
