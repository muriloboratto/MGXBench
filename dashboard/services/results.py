"""Read-only adapters for MGXBench benchmark and archive analysis records."""

from __future__ import annotations

import hashlib
import io
import json
import math
from pathlib import Path
import re
from typing import Iterable, Literal
from zipfile import BadZipFile

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from configuration.grid import resolve_grid
from configuration.protocol import output_placement
from configuration.provenance import audit_row, evidence_index, PLATFORMS

ROOT = Path(__file__).resolve().parents[2]
PROFILES = ROOT / "dashboard" / "profiles"
PROVENANCE = ("MEASURED", "PREDICTED", "EXTRAPOLATED", "SYNTHETIC", "UNVERIFIED", "UNAVAILABLE")
STATUSES = ("COMPLETE", "FAILED", "SKIPPED", "INCOMPLETE")
STRATEGY_COLORS = {
    "MMM": "#1f77b4", "YYY": "#ff7f0e", "CCC": "#2ca02c", "XXX": "#d62728",
    "NNN": "#9467bd", "WWW": "#8c564b", "SSS": "#e377c2",
}
DIMENSIONS = {
    "platform": "HPC platform", "size": "Matrix dimension", "ranks": "GPUs / ranks",
    "nodes": "Nodes", "decomposition": "Decomposition", "library": "Strategy",
    "compute_backend": "Computational backend", "memory": "Requested memory",
    "output_distribution": "Distribution of C",
    "grid": "Process grid", "summa_bk": "SUMMA panel size", "date": "Experimental date",
    "provenance": "Provenance", "status": "Status", "environment_id": "Environment",
    "label": "Campaign",
}
COLUMNS = (
    *DIMENSIONS, "grid_rows", "grid_cols", "effective_memory", "timestamp_utc",
    "operation", "precision", "input_distribution", "output_distribution_source", "validation_protocol",
    "source", "source_sha256", "source_sheet", "source_row", "environment_basis", "run_id",
    "mean_s", "median_s", "time_s", "timing_statistic", "timing_scope", "seconds_semantics",
    "gflops", "gpu_seconds", "original_inner_loops", "samples_s", "stddev_s",
    "ci95_low_s", "ci95_high_s", "predicted_s", "prediction_provenance",
    "independent_validation", "failure_reason", "execution_path", "estimated_peak_memory_bytes",
    "estimated_gpu_memory_bytes", "estimated_host_memory_bytes", "gpu_memory_total_bytes",
    "binary_sha256", "device_map", "warmup_mode", "warmups", "repeats", "record_type",
    "memory_capacity_class", "memory_decision", "memory_source", "communication_backend",
    "reported_speedup", "reported_speedup_label", "provenance_evidence", "verification_status", "evidence_source",
    "evidence_sha256", "evidence_row", "evidence_sheet", "job_id", "configuration_source",
)
COMPARISON = (
    "platform", "environment_basis", "environment_id", "label", "provenance",
    "decomposition", "compute_backend", "memory", "effective_memory", "execution_path",
    "operation", "precision", "input_distribution", "output_distribution", "validation_protocol",
    "timing_statistic", "timing_scope", "seconds_semantics", "original_inner_loops",
    "binary_sha256", "device_map", "warmup_mode", "warmups", "repeats", "summa_bk",
)
NUMERIC = (
    "size", "ranks", "nodes", "grid_rows", "grid_cols", "summa_bk", "mean_s", "median_s",
    "stddev_s", "ci95_low_s", "ci95_high_s", "predicted_s", "gflops", "gpu_seconds",
    "original_inner_loops", "estimated_peak_memory_bytes", "estimated_gpu_memory_bytes",
    "estimated_host_memory_bytes", "gpu_memory_total_bytes", "estimated_symmetric_heap_bytes",
)
ARCHIVE_FILES = (
    "historical-observations", "historical-samples", "historical-matched-predictions",
    "historical-scores",
)
CAMPAIGN_WORKBOOKS = {
    "MGXBench_SDUMONT_results.xlsx": "sdumont",
    "MGXBench_JURECA_results.xlsx": "jureca",
    "MGXBench_JUPITER_results.xlsx": "jupiter",
}
CAMPAIGN_COLUMNS = {
    "GPUs", "Decomposition", "N", "Code", "Backend", "Time (s)", "GFLOP/s", "Status", "MPI ranks",
}


class PlatformProfile(BaseModel):
    """Configured platform facts and sample site settings."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[a-z][a-z0-9_-]*$")
    name: str = Field(min_length=1)
    institution: str = Field(min_length=1)
    location: str = Field(min_length=1)
    gpu_model: str | None = None
    hardware: dict[str, str | int | float] = Field(default_factory=dict)
    software_examples: dict[str, str] = Field(default_factory=dict)
    partitions: list[str] = Field(default_factory=list)
    calibration_paths: list[str] = Field(default_factory=list)
    references: list[str] = Field(min_length=1)


def load_profiles(path: str | Path = PROFILES) -> dict[str, PlatformProfile]:
    """Load JSON platform profiles, rejecting invalid or duplicate IDs."""
    profiles = {}
    directory = Path(path)
    for file in sorted(directory.glob("*.json")):
        if file.name.endswith(".example.json"):
            continue
        try:
            profile = PlatformProfile.model_validate_json(file.read_text(encoding="utf-8"))
        except (OSError, ValidationError) as exc:
            raise ValueError(f"{file}: {exc}") from exc
        if profile.id in profiles:
            raise ValueError(f"{file}: duplicate platform ID {profile.id}")
        profiles[profile.id] = profile
    return profiles


def site_allocations(experiments: Path, category: str, platform: str):
    """Find explicitly attributed SLURM allocations bundled with experiment evidence."""
    for source in sorted(experiments.glob(f"*/{category}/*/allocation.json"), reverse=True):
        allocation = json.loads(source.read_bytes())
        if not isinstance(allocation, dict):
            raise ValueError(f"Invalid allocation metadata in {source}")
        if allocation.get("platform") == platform:
            yield source.parent, allocation


def calibration_inventory(path: str | Path = ROOT / "autotuning" / "models") -> list[dict]:
    """Identify saved model metadata without running prediction."""
    root = Path(path)
    files = [root] if root.is_file() else sorted(root.rglob("*.json"))
    records = []
    for file in files:
        try:
            raw = file.read_bytes()
            doc = json.loads(raw)
        except (OSError, UnicodeError, json.JSONDecodeError):
            continue
        if not isinstance(doc, dict) or not isinstance(doc.get("signature"), dict):
            continue
        signature = doc["signature"]
        candidates = doc.get("candidates", [])
        if not signature.get("id") or not isinstance(candidates, list) or not candidates:
            continue
        records.append({
            "source": str(file.resolve()), "source_sha256": hashlib.sha256(raw).hexdigest(),
            "schema_version": doc.get("schema"), "environment_id": signature.get("id"),
            "decomposition": signature.get("decomposition"), "ranks": signature.get("ranks"),
            "gpu_models": signature.get("gpu_models"), "memory_mib": signature.get("memory_mib"),
            "compute_backend": doc.get("compute_backend"), "memory": doc.get("memory"),
            "candidates": len(candidates), "provenance": "MEASURED",
        })
    return records


def _number(value):
    try:
        if isinstance(value, bool):
            return None
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return int(number) if number.is_integer() else number


def _positive(value):
    number = _number(value)
    return number if number is not None and number > 0 else None


def _first(*values):
    for value in values:
        if value is None:
            continue
        if isinstance(value, str) and not value.strip():
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        return value
    return None


def _present(data, *keys):
    return _first(*(data.get(key) for key in keys))


def _samples(value):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return []
    if not isinstance(value, (list, tuple)):
        return []
    samples = [_positive(item) for item in value]
    return samples if None not in samples else []


def _truth(value):
    return str(value).strip().lower() in {"true", "1", "1.0", "yes"}


def _source_class(row, meta, source, kind):
    declared = [str(value).strip().upper() for value in (
        row.get("provenance"), row.get("data_provenance"), meta.get("provenance"),
        meta.get("data_provenance"), row.get("label"), meta.get("label"), source,
    ) if value is not None]
    if any("SYNTHETIC" in value for value in declared) or _truth(meta.get("synthetic")) or _truth(row.get("synthetic")):
        return "SYNTHETIC"
    if _truth(row.get("extrapolated")):
        return "EXTRAPOLATED"
    for value in declared:
        if value in PROVENANCE:
            return value
    if kind in {"benchmark", "observations", "samples", "matched", "scores"}:
        return "MEASURED"
    return "UNAVAILABLE"


def _kind(name, doc=None):
    stem = Path(name).stem.lower()
    if stem == "historical-matched-predictions":
        return "matched"
    if stem == "historical-scores":
        return "scores"
    if stem == "historical-observations":
        return "observations"
    if stem == "historical-samples":
        return "samples"
    if stem == "outcomes":
        return "outcomes"
    if stem == "benchmark" or (
        isinstance(doc, dict) and isinstance(doc.get("results"), list)
        and ("command_args" in doc or "environment" in doc)
    ):
        return "benchmark"
    return "generic"


def _scaling_signature(environment, campaign, binary):
    """Identify the controlled conditions that must agree across scaling allocations."""
    inventory = environment.get("gpu_inventory")
    if not isinstance(campaign, str) or not campaign.strip() or not binary or not inventory:
        return None
    devices = [tuple(device.get(field) for field in ("name", "driver_version", "memory_mib"))
               for device in inventory if isinstance(device, dict)]
    if len(inventory) != len(devices) or not devices or any(not all(device) for device in devices):
        return None
    conditions = {
        "campaign": campaign, "binary": binary, "devices": sorted(set(devices)),
        "software": {field: environment.get(field) for field in
                     ("platform", "cuda", "mpi", "library_versions", "modules", "runtime")},
    }
    return hashlib.sha256(json.dumps(conditions, sort_keys=True).encode()).hexdigest()


def _normalized(raw, meta, source, digest, index, kind, declared_status=None):
    args = meta.get("command_args") or {}
    env = meta.get("environment") or {}
    user = env.get("user") or {}
    allocation = env.get("allocation") or {}
    protocol = raw.get("protocol") or {}
    if not isinstance(protocol, dict):
        protocol = {}
    row = dict(raw)
    row["decomposition"] = _first(row.get("decomposition"), args.get("decomposition"))
    if kind == "benchmark":
        speedup = _positive(raw.get("speedup_vs_MMM"))
        if speedup is not None and _first(row.get("reported_speedup")) is None:
            row["reported_speedup"] = speedup
            row["reported_speedup_label"] = "vs. MPI MMM in the same benchmark"
        runtime = next((report for group in reversed(meta.get("memory_preflight") or [])
                        if group.get("library") == raw.get("library")
                        for report in reversed(group.get("reports") or [])
                        if report.get("scope") == "global"), {})
        offline = next((group["estimate"] for group in meta.get("offline_memory_estimates") or []
                        if group.get("library") == raw.get("library") and isinstance(group.get("estimate"), dict)), {})
        chosen = runtime or offline
        row["memory_source"] = "runtime preflight" if runtime else "offline memory preflight" if offline else None
        row["memory_decision"] = chosen.get("decision")
        for key in ("estimated_peak_memory_bytes", "estimated_gpu_memory_bytes", "estimated_host_memory_bytes",
                    "gpu_memory_total_bytes", "estimated_symmetric_heap_bytes", "memory_capacity_class"):
            row[key] = _first(raw.get(key), chosen.get(key))
    for key, aliases in {
        "size": ("size", "matrix_dimension", "matrix_size", "N"),
        "ranks": ("ranks", "gpus", "gpu_count"),
        "nodes": ("nodes", "node_count"),
        "library": ("library", "strategy", "communication_strategy"),
        "memory": ("memory", "memory_requested", "memory_mode"),
        "decomposition": ("decomposition",),
        "compute_backend": ("compute_backend", "backend"),
        "grid_rows": ("grid_rows",),
        "grid_cols": ("grid_cols",),
        "summa_bk": ("summa_bk", "panel_size"),
        "mean_s": ("mean_s",),
        "median_s": ("median_s",),
        "gflops": ("gflops", "effective_gflop_s", "gflop_s"),
        "gpu_seconds": ("gpu_seconds", "predicted_gpu_seconds"),
        "effective_memory": ("effective_memory", "memory_effective"),
        "original_inner_loops": ("original_inner_loops", "inner_loops"),
        "seconds_semantics": ("seconds_semantics",),
        "timing_scope": ("timing_scope", "measurement"),
        "device_map": ("device_map",),
        "warmup_mode": ("warmup_mode",),
        "warmups": ("warmups", "warmup"),
        "repeats": ("repeats",),
        "label": ("label",),
    }.items():
        row[key] = _first(_present(raw, *aliases), _present(protocol, *aliases),
                          _present(meta, *aliases), _present(args, *aliases))
    row["nodes"] = _first(row["nodes"], allocation.get("SLURM_NNODES"), user.get("nodes"))
    row["binary_sha256"] = _first(row.get("binary_sha256"),
        (env.get("binaries") or {}).get(f'mm_{row["decomposition"]}'))
    for key in NUMERIC:
        row[key] = _number(row.get(key))
    for key in ("baseline_time_s", "global_speedup", "semantic_speedup", "global_rank", "semantic_rank",
                "semantic_class_size"):
        if key in row:
            row[key] = _positive(row[key])
    if row.get("baseline_compatible") is not None:
        row["baseline_compatible"] = _truth(row["baseline_compatible"])
    for key in ("size", "ranks", "nodes", "grid_rows", "grid_cols", "summa_bk", "original_inner_loops"):
        if not isinstance(row[key], int) or row[key] <= 0:
            row[key] = None
    row["decomposition"] = str(row["decomposition"]).lower() if row["decomposition"] is not None else None
    if row["decomposition"] == "2d" and row["ranks"] and kind == "benchmark" and args:
        try:
            row["grid_rows"], row["grid_cols"] = resolve_grid(row["ranks"], row["grid_rows"], row["grid_cols"])
        except ValueError:
            pass
    elif row["decomposition"] == "1d":
        row["summa_bk"] = None
    for key in ("mean_s", "median_s", "predicted_s"):
        row[key] = _positive(row[key])
    row["time_s"] = _first(row["mean_s"], row["median_s"],
                           _positive(_present(raw, "seconds", "time_s", "execution_time_s")))
    if row.get("mean_s") is not None:
        row["timing_statistic"] = "Mean"
    elif row.get("median_s") is not None:
        row["timing_statistic"] = "Median"
    elif row["time_s"] is not None:
        row["timing_statistic"] = _first(raw.get("timing_statistic"), "Sample" if kind == "samples" else "Reported")
    elif row["predicted_s"] is not None:
        row["time_s"] = row["predicted_s"]
        row["timing_statistic"] = "Predicted"
    if row["gflops"] is None and row["time_s"] and row["size"] and kind in {"benchmark", "observations", "samples", "matched"}:
        row["gflops"] = 2.0 * float(row["size"]) ** 3 / (row["time_s"] * 1e9)
    if row["gpu_seconds"] is None and row["ranks"] and row["time_s"]:
        row["gpu_seconds"] = row["ranks"] * row["time_s"]
    platform = next((value for value in (
        raw.get("platform"), raw.get("hpc_platform"),
        user.get("platform"), user.get("hpc_platform"), user.get("cluster"), user.get("system"),
        env.get("platform"), env.get("hpc_platform"),
        meta.get("platform"), meta.get("hpc_platform"),
    ) if value and str(value).strip().lower().split("-")[0] not in {
        "", "darwin", "linux", "windows", "macos", "freebsd",
    }), None)
    if (platform is None and kind == "benchmark"
            and str(env.get("platform", "")).startswith("Linux-")
            and re.fullmatch(r"sdumont[0-9]+", str(env.get("hostname", "")))
            and re.fullmatch(r"sdumont(?:[0-9]+|\[[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*\])",
                             str(allocation.get("SLURM_JOB_NODELIST", "")))):
        platform = "sdumont"
    if platform:
        platform = str(platform).strip()
        compact = re.sub(r"[^a-z0-9]", "", platform.lower())
        platform = {"santosdumont": "sdumont", "sdumont": "sdumont", "jureca": "jureca",
                    "jupiter": "jupiter", "jupiterbooster": "jupiter"}.get(compact, platform)
    row["platform"] = platform
    row["grid"] = (
        f'{row["grid_rows"]} × {row["grid_cols"]}' if row["grid_rows"] and row["grid_cols"]
        else _first(row.get("grid"), row.get("process_grid"))
    )
    row["source"] = source
    row["record_type"] = _first(raw.get("record_type"), kind)
    if env:
        row["environment_metadata"] = env
    if kind == "benchmark":
        series = _scaling_signature(env, user.get("scaling_campaign"), row["binary_sha256"])
        if series is not None:
            row["scaling_series_id"] = series
    if kind == "prediction":
        row["gflops"] = _positive(_first(row["gflops"], raw.get("predicted_gflops")))
    for key in ("source", "source_sha256"):
        if _present(raw, key):
            row[f"record_{key}"] = raw[key]
    row["source_sha256"] = digest
    row["source_row"] = index
    row["environment_id"] = _first(raw.get("environment_id"), env.get("id"), meta.get("environment_id"))
    row["environment_basis"] = (
        "recorded" if row["environment_id"] and not str(row["environment_id"]).startswith("file:") else "file-only"
    )
    row["environment_id"] = row["environment_id"] or f"file:{digest[:16]}"
    row["run_id"] = _first(raw.get("run_id"), meta.get("run_id"))
    row["timestamp_utc"] = _first(_present(raw, "timestamp_utc", "timestamp"), meta.get("timestamp_utc"))
    timestamp = pd.to_datetime(row["timestamp_utc"], utc=True, errors="coerce")
    row["date"] = timestamp.date().isoformat() if not pd.isna(timestamp) else None
    row["provenance"] = _source_class(raw, meta, source, kind)
    independent = kind == "matched" and all(raw.get(field) for field in (
        "calibration_sha256", "prediction_sha256", "source_sha256s",
    ))
    independent = independent and row["provenance"] == "MEASURED"
    row["independent_validation"] = independent or (
        _truth(raw.get("independent_validation")) and row["provenance"] == "MEASURED"
        and bool(raw.get("record_source_sha256")) and bool(raw.get("calibration_sha256"))
        and bool(raw.get("prediction_sha256"))
    )
    row["prediction_provenance"] = _first(
        raw.get("prediction_provenance"),
        "PREDICTED" if independent else None,
    )
    raw_status = str(_first(row.get("status"), row.get("failure_category"), "") or "").upper()
    if declared_status:
        status = declared_status
    elif raw_status in {"PASS", "COMPLETE", "VALID", "SUCCESS", "MEASURED"} or _truth(raw.get("validated")):
        status = "COMPLETE"
    elif raw_status.startswith(("SKIP", "MEMORY_INFEASIBLE")):
        status = "SKIPPED"
    elif raw_status.startswith(("FAIL", "ERROR")) or (raw.get("validated") is not None and not _truth(raw.get("validated"))):
        status = "FAILED"
    elif kind in {"observations", "matched"} and row["time_s"]:
        status = "COMPLETE"
    elif row["provenance"] == "MEASURED" and row["time_s"] and not raw_status and kind == "generic":
        status = "COMPLETE"
    elif row["provenance"] in {"PREDICTED", "EXTRAPOLATED", "SYNTHETIC"} and row["time_s"]:
        status = "COMPLETE"
    elif kind == "outcomes":
        status = "FAILED"
    else:
        status = "INCOMPLETE"
    if status == "COMPLETE" and not row["time_s"]:
        status = "INCOMPLETE"
    row["status"] = status
    if kind == "benchmark" and status == "COMPLETE" and row["provenance"] == "MEASURED" and _truth(raw.get("validated")):
        row["provenance_evidence"] = _first(row.get("provenance_evidence"), "Validated benchmark report")
    row["failure_reason"] = _present(raw, "failure_reason", "failure_message", "error")
    row["samples_s"] = _samples(raw.get("samples_s"))
    row["library"] = str(row["library"]).upper() if row["library"] is not None else None
    # Native benchmark and known archived campaign records have a documented
    # distributed GEMM contract. Preserve explicitly reported metadata and label
    # inferred historical placement as a contract, not as an observed transfer.
    if kind in {"benchmark", "campaign", "prediction"} and row["library"] in STRATEGY_COLORS and row["decomposition"] in {"1d", "2d"}:
        local = row.get("execution_path") == "local-gemm"
        row["operation"] = _first(row.get("operation"), "C=AB")
        row["precision"] = _first(row.get("precision"), "FP64")
        if local:
            inputs = "local"
            placement = "local"
        elif row["decomposition"] == "2d":
            inputs = "SUMMA panel roots"
            placement = output_placement(row["decomposition"], row["library"])
        else:
            inputs = "row-block A; root B" if row["library"] == "SSS" else "root A and B"
            placement = output_placement(row["decomposition"], row["library"])
        row["input_distribution"] = _first(row.get("input_distribution"), inputs)
        row["output_distribution_source"] = "Reported" if row.get("output_distribution") else "Documented strategy contract"
        row["output_distribution"] = _first(row.get("output_distribution"), placement)
        row["validation_protocol"] = _first(row.get("validation_protocol"), "legacy-unspecified")
    return row


def empty_results() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def _table_records(table):
    return table.astype(object).where(table.notna(), None).to_dict(orient="records")


def _campaign_rows(table, platform, sheet, digest, source_name):
    # Only the exact original workbook can inherit an attribution from the
    # platform archive. Uploaded modifications retain their own classification.
    source_path = Path(source_name)
    experiments = ROOT / "experiments"
    if source_path.is_file() and source_path.parent.name == PLATFORMS[platform]:
        experiments = source_path.parent.parent
    workbook = experiments / PLATFORMS[platform] / f"MGXBench_{platform.upper()}_results.xlsx"
    candidates = {}
    try:
        original_matches = hashlib.sha256(workbook.read_bytes()).hexdigest() == digest
    except OSError:
        original_matches = False
    if original_matches:
        candidates = evidence_index(experiments, platform)
    rows = []
    for index, raw in enumerate(_table_records(table), 2):
        if all(raw.get(field) is None for field in CAMPAIGN_COLUMNS):
            continue
        time = _positive(raw["Time (s)"])
        audit = audit_row(raw, candidates, digest)
        measured = audit["provenance"] == "MEASURED"
        if measured:
            # Even a verified timing does not establish equivalent hardware and
            # runtime conditions across different allocations.
            try:
                contents = Path(audit["evidence_source"]).read_bytes()
                if hashlib.sha256(contents).hexdigest() == audit["evidence_sha256"]:
                    environment = json.loads(contents).get("environment") or {}
                    signature = _scaling_signature(environment, audit.get("campaign_id"), audit.get("binary_sha256"))
                    if signature:
                        audit["scaling_series_id"] = signature
            except (OSError, TypeError, ValueError):
                pass
        speedup_label = "Speedup vs MPI MMM" if "Speedup vs MPI MMM" in raw else "Speedup"
        rows.append({
            **raw, **audit, "source_sheet": sheet, "worksheet_row": index,
            "platform": platform, "label": f"{platform} consolidated workbook", "size": raw["N"],
            "ranks": raw["GPUs"], "mpi_ranks": raw["MPI ranks"], "library": raw["Code"],
            "communication_backend": raw["Backend"], "decomposition": raw["Decomposition"],
            "mean_s": time if measured and audit["timing_statistic"] == "Mean" else None,
            "median_s": time if measured and audit["timing_statistic"] == "Median" else None,
            "time_s": time, "gflops": raw["GFLOP/s"],
            "timing_scope": audit.get("timing_scope", "Workbook execution time"),
            "seconds_semantics": audit.get("seconds_semantics", "reported_workbook_execution_time"),
            "reported_speedup": _number(raw.get(speedup_label)), "reported_speedup_label": speedup_label,
            "status": raw["Status"],
        })
    return rows


def load_upload(data: bytes, name: str) -> pd.DataFrame:
    """Normalize supported scientific records, retaining unrecognized evidence as unavailable."""
    suffix = Path(name).suffix.lower()
    kind = _kind(name)
    digest = hashlib.sha256(data).hexdigest()
    batches = []
    try:
        if suffix == ".json":
            doc = json.loads(data)
            kind = _kind(name, doc)
            if isinstance(doc, dict) and isinstance(doc.get("ranking"), list):
                meta = {**(doc.get("request") or {}), "size": doc.get("size") or (doc.get("request") or {}).get("size"),
                        "timestamp_utc": doc.get("timestamp_utc"), "platform": doc.get("platform"),
                        "provenance": doc.get("provenance")}
                entries = []
                for candidate in doc["ranking"]:
                    entries.append({
                        **candidate, "environment_id": candidate.get("architecture_id"),
                        "provenance": candidate.get("provenance") or (
                            "EXTRAPOLATED" if candidate.get("extrapolated") else "PREDICTED"
                        ),
                    })
                batches.append((entries, meta, None, "prediction", name))
            elif isinstance(doc, dict) and any(key in doc for key in ("results", "failures", "skipped")):
                for group, status in (("results", None), ("failures", "FAILED"), ("skipped", "SKIPPED")):
                    entries = doc.get(group, [])
                    if not isinstance(entries, list):
                        raise ValueError(f"expected a list in {group}")
                    batches.append((entries, doc, status, kind, name))
                if kind == "benchmark":
                    outcomes = {
                        row.get("library") for rows, _, _, _, _ in batches for row in rows
                        if isinstance(row, dict)
                    }
                    requested = (doc.get("command_args") or {}).get("libraries", [])
                    missing = [
                        {"library": library, "failure_reason": "No recorded outcome for requested strategy"}
                        for library in requested if library not in outcomes and library != "AUTO"
                    ] if isinstance(requested, list) else []
                    batches.append((missing, doc, "INCOMPLETE", kind, name))
            elif isinstance(doc, list):
                batches.append((doc, {}, None, kind, name))
            elif isinstance(doc, dict) and any(key in doc for key in ("size", "N", "matrix_size", "matrix_dimension")):
                batches.append(([doc], {}, None, kind, name))
            else:
                raise ValueError("expected benchmark JSON or a JSON array of data records")
        elif suffix == ".csv":
            table = pd.read_csv(io.BytesIO(data), keep_default_na=False, na_values=[""])
            batches.append((_table_records(table), {}, None, kind, name))
        elif suffix == ".xlsx":
            sheets = pd.read_excel(io.BytesIO(data), sheet_name=None, engine="openpyxl",
                                   keep_default_na=False, na_values=[""])
            platform = CAMPAIGN_WORKBOOKS.get(Path(name).name)
            for sheet, table in sheets.items():
                if platform:
                    if sheet.casefold() == platform and CAMPAIGN_COLUMNS.issubset(table.columns):
                        batches.append((_campaign_rows(table, platform, sheet, digest, name), {}, None, "campaign", name))
                else:
                    records = [{"source_sheet": sheet, "worksheet_row": index, **row}
                               for index, row in enumerate(_table_records(table), 2)]
                    batches.append((records, {}, None, kind, name))
            if platform and not batches:
                raise ValueError("expected campaign result worksheet and headers")
        else:
            raise ValueError("supported formats are JSON, CSV and XLSX")

        rows = []
        for entries, meta, status, group_kind, source in batches:
            for raw in entries:
                if not isinstance(raw, dict):
                    raise ValueError("all rows must be objects with named fields")
                index = raw.pop("worksheet_row", len(rows) + 1)
                rows.append(_normalized(raw, meta, source, digest, index, group_kind, status))
    except (AttributeError, BadZipFile, KeyError, OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{name}: {exc}") from exc
    if not rows:
        return empty_results()
    frame = pd.DataFrame.from_records(rows)
    return frame.reindex(columns=list(dict.fromkeys([*COLUMNS, *frame.columns])))


def _directory_files(directory):
    for stem in ("benchmark", "outcomes", "autotuning_prediction", *ARCHIVE_FILES):
        json_files = sorted(file for file in directory.rglob(f"{stem}.json")
                            if not {"reciclage", "figures"}.intersection(file.relative_to(directory).parts))
        yield from json_files
        for file in sorted(directory.rglob(f"{stem}.csv")):
            if {"reciclage", "figures"}.intersection(file.relative_to(directory).parts):
                continue
            if file.with_suffix(".json").is_file():
                continue
            if stem == "outcomes" and file.with_name("benchmark.json").is_file():
                continue
            yield file
    for filename in CAMPAIGN_WORKBOOKS:
        for file in sorted(directory.rglob(filename)):
            if not {"reciclage", "figures"}.intersection(file.relative_to(directory).parts):
                yield file


def combine_results(*frames: pd.DataFrame) -> pd.DataFrame:
    present = [frame for frame in frames if not frame.empty]
    if not present:
        return empty_results()
    columns = list(dict.fromkeys(key for frame in present for key in frame.columns))
    populated = [frame.dropna(axis=1, how="all") for frame in present]
    return pd.concat(populated, ignore_index=True).reindex(columns=columns).drop_duplicates(
        subset=["source_sha256", "source_sheet", "source_row"], ignore_index=True,
    )


def load_results(inputs: Iterable[str | Path] | str | Path) -> pd.DataFrame:
    """Read explicit files or discover known reports recursively in result directories."""
    if isinstance(inputs, (str, Path)):
        inputs = [inputs]
    frames, seen = [], set()
    for item in inputs:
        path = Path(item).expanduser()
        files = _directory_files(path) if path.is_dir() else [path]
        for file in files:
            key = file.resolve()
            if key not in seen:
                frames.append(load_upload(file.read_bytes(), str(key)))
                seen.add(key)
    return combine_results(*frames)


def filter_results(frame: pd.DataFrame, selections: dict[str, list]) -> pd.DataFrame:
    result = frame
    for key, values in selections.items():
        if values:
            has_missing = "UNAVAILABLE" in values
            selected = result[key].isin(values)
            if has_missing:
                selected |= result[key].isna()
            result = result[selected]
    return result.copy()


def usable_results(frame: pd.DataFrame, *, measured_only=False, include_evidence=False) -> pd.DataFrame:
    classifications = {"MEASURED"} if measured_only else set(PROVENANCE) - {"UNAVAILABLE", "UNVERIFIED"}
    result = frame[
        frame["status"].eq("COMPLETE") & frame["provenance"].isin(classifications)
        & pd.to_numeric(frame["time_s"], errors="coerce").gt(0)
    ].copy()
    if include_evidence:
        return result
    source_dirs = result["source"].map(lambda value: str(Path(value).parent))
    observed_dirs = source_dirs[result["record_type"].eq("observations")]
    repeated_evidence = result["record_type"].isin(["samples", "matched"]) & source_dirs.isin(observed_dirs)
    benchmark_hashes = set(result.loc[result["record_type"].eq("benchmark"), "source_sha256"])
    repeated_evidence |= result["record_type"].eq("campaign") & result["evidence_sha256"].isin(benchmark_hashes)
    if "source_sha256s" in result:
        repeated_evidence |= result["record_type"].eq("matched") & result["source_sha256s"].map(
            lambda hashes: isinstance(hashes, list) and bool(hashes)
            and all(isinstance(digest, str) and digest in benchmark_hashes for digest in hashes)
        )
    result = result[~repeated_evidence]
    return result


def _scaling_groups(frame, mode, allow_campaign=False):
    measured = usable_results(frame, measured_only=True)
    comparable_environment = measured["environment_basis"].eq("recorded")
    if mode == "strong" and allow_campaign and "scaling_series_id" in measured:
        comparable_environment |= measured["record_type"].eq("campaign") & measured["scaling_series_id"].notna()
    measured = measured[
        comparable_environment & measured["execution_path"].ne("local-gemm")
        & measured["timing_scope"].notna() & measured["seconds_semantics"].notna()
        & measured["size"].notna() & measured["ranks"].notna()
        & measured["output_distribution"].notna() & measured["input_distribution"].notna()
        & measured["effective_memory"].notna() & measured["operation"].notna() & measured["precision"].notna()
    ]
    weak = measured["label"].fillna("").str.startswith("weak:")
    measured = measured[weak] if mode == "weak" else measured[~weak]
    if "scaling_series_id" in measured:
        measured = measured.assign(_scaling_environment=measured["scaling_series_id"].fillna(measured["environment_id"]))
        keys = ["_scaling_environment" if field == "environment_id" else field for field in COMPARISON]
    else:
        keys = list(COMPARISON)
    keys.append("library")
    if mode == "strong":
        keys.append("size")
    yield from measured.groupby(keys, dropna=False, sort=False)


def scaling_metrics(frame: pd.DataFrame, mode: Literal["strong", "weak"], *, allow_campaign=False) -> pd.DataFrame:
    """Require one recorded comparable configuration per rank count and a one-GPU baseline."""
    curves = []
    for _, group in _scaling_groups(frame, mode, allow_campaign):
        if len(group) < 2 or group["ranks"].duplicated().any():
            continue
        baseline = group[group["ranks"].eq(1)]
        if baseline.empty:
            continue
        group = group.sort_values("ranks").copy()
        group["work_per_gpu"] = group["size"].astype(float).pow(3).div(group["ranks"])
        if mode == "weak" and group["work_per_gpu"].max() / group["work_per_gpu"].min() > 1.05:
            continue
        group["speedup"] = baseline.iloc[0]["time_s"] / group["time_s"]
        group["efficiency_pct"] = 100 * group["speedup"]
        if mode == "strong":
            group["efficiency_pct"] /= group["ranks"]
        group["curve"] = f'{group.iloc[0]["library"]} · series {len(curves) + 1}'
        curves.append(group)
    if not curves:
        return frame.iloc[0:0].assign(speedup=None, efficiency_pct=None, work_per_gpu=None, curve=None)
    return pd.concat(curves, ignore_index=True)


def validation_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    observed = usable_results(frame, measured_only=True, include_evidence=True)
    matched = observed[
        observed["independent_validation"].eq(True)
        & pd.to_numeric(observed["predicted_s"], errors="coerce").gt(0)
    ].copy()
    matched["residual_s"] = matched["predicted_s"] - matched["time_s"]
    matched["absolute_percentage_error"] = 100 * matched["residual_s"].abs() / matched["time_s"]
    return matched


def validation_metrics(frame: pd.DataFrame) -> dict[str, float]:
    matched = validation_pairs(frame)
    if len(matched) < 2:
        return {}
    residual = matched["residual_s"]
    percentage = matched["absolute_percentage_error"]
    return {
        "MAE (s)": residual.abs().mean(), "RMSE (s)": math.sqrt(residual.pow(2).mean()),
        "MAPE (%)": percentage.mean(), "MdAPE (%)": percentage.median(),
    }


def csv_export(frame: pd.DataFrame) -> bytes:
    return _exportable(frame).to_csv(index=False).encode("utf-8")


def excel_export(frame: pd.DataFrame) -> bytes:
    output = io.BytesIO()
    export = _exportable(frame)
    # Excel interprets leading '=' as a formula; keep imported cells literal.
    export = export.map(lambda value: "'" + value if isinstance(value, str) and value.startswith("=") else value)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        export.to_excel(writer, index=False)
        sheet = writer.sheets["Sheet1"]
        for field in ("global_speedup", "semantic_speedup"):
            if field in export:
                column = export.columns.get_loc(field) + 1
                for row in sheet.iter_rows(min_row=2, min_col=column, max_col=column):
                    if row[0].data_type == "n" and row[0].value is not None:
                        row[0].number_format = '0.00"x"'
    return output.getvalue()


def _exportable(frame):
    return frame.map(
        lambda value: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list, tuple)) else value
    )
