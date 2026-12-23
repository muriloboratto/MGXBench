"""Repository knowledge and archived, hash-checked independent execution feedback."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

import pandas as pd

from autotuning.topology import load_topology_metrics
from dashboard.services.history import HistoryStore, studio_home
from dashboard.services.memory import load_memory_campaigns
from dashboard.services.prediction import ROOT, calibrations
from dashboard.services.prediction_validation import validate_prediction
from dashboard.services.results import load_profiles, load_upload, scaling_metrics, site_allocations, usable_results
from dashboard.services.telemetry import load_energy_campaigns

from application_advisor.descriptor import WORKLOADS
from application_advisor.workloads import Feature, fingerprint


def profile_features(raw, name, *, synthetic=False):
    """Import reported kernel shares or concrete MGXBench experiment metadata."""
    if len(raw) > 5 * 1024**2:
        raise ValueError("Profiling evidence exceeds 5 MiB.")
    source = f"{Path(name).name} · SHA-256 {hashlib.sha256(raw).hexdigest()}"
    synthetic = synthetic or "synthetic" in name.casefold()
    if name.lower().endswith(".csv"):
        from configuration.plot_nsys_stats import read_summary

        with tempfile.TemporaryDirectory(prefix="mgxbench-advisor-profile-") as folder:
            path = Path(folder) / "profile.csv"
            path.write_bytes(raw)
            frame, kernel, share, _ = read_summary(path)
        largest = frame.nlargest(20, share)[[kernel, share]]
        return {"Reported GPU kernel shares (%)": Feature(value=largest.to_dict("records"),
                    provenance="SYNTHETIC" if synthetic else "USER_PROVIDED", source=source,
                    assumptions="Accumulated kernel samples. Application wall time and overlap are unavailable.")}
    document = json.loads(raw)
    if not isinstance(document, dict) or "command_args" not in document or not isinstance(document.get("results"), list):
        raise ValueError("Choose a concrete MGXBench benchmark JSON or an Nsight kernel summary CSV.")
    frame = load_upload(raw, name)
    rows = frame.loc[frame["status"].eq("COMPLETE") & frame["time_s"].notna()]
    if rows.empty:
        raise ValueError("This benchmark report contains no validated observations.")
    classification = ("SYNTHETIC" if synthetic or rows["provenance"].eq("SYNTHETIC").any() else "USER_PROVIDED")
    fields = ["platform", "size", "ranks", "library", "decomposition", "compute_backend", "memory",
              "time_s", "timing_scope", "provenance"]
    records = rows[fields].head(32).astype(object).where(rows[fields].head(32).notna(), None)
    return {"Imported benchmark context": Feature(value=records.to_dict("records"), provenance=classification,
                 source=source, assumptions="Reported workload and timing metadata. Advisor calibration is unchanged.")}


def _gemm_evidence(frame):
    # These are ingestion contracts for MGXBench, whose executed workload is FP64 GEMM.
    return frame.loc[frame["record_type"].isin(["benchmark", "campaign", "observations", "matched"])]


def coverage(frame, feedback=()):
    measurements = usable_results(_gemm_evidence(frame), measured_only=True, include_evidence=True)
    records = []
    for platform, profile in load_profiles().items():
        rows = measurements.loc[measurements["platform"].eq(platform)]
        models = calibrations(platform)
        signed = sum(model["schema"] == 2 for model in models)
        gemm_status = ("INDEPENDENT_FEEDBACK_AVAILABLE" if any(r["platform"] == platform for r in feedback) else
                       "CALIBRATED" if signed else "PARTIALLY_CALIBRATED" if models or not rows.empty
                       else "INSUFFICIENT_DATA")
        for workload, label in WORKLOADS.items():
            status = (gemm_status if workload == "W01" else "ANALYTICAL_ONLY" if workload == "W03"
                      else "INSUFFICIENT_DATA")
            records.append({"Platform": profile.name, "ID": platform, "Workload": label, "Status": status,
                            "Measured records": len(rows) if workload == "W01" else 0,
                            "Signed models": signed if workload == "W01" else 0,
                            "Legacy models": len(models) - signed if workload == "W01" else 0})
    return pd.DataFrame(records)


def observations(frame, platform):
    """Provide the original row identity, environment and metric provenance."""
    known = _gemm_evidence(frame)
    rows = known.loc[known["platform"].eq(platform)].copy()
    columns = ["platform", "workload_class", "precision", "gpu_architecture", "software_environment",
               "git_commit", "size", "ranks", "nodes", "library", "compute_backend", "memory",
               "decomposition", "grid", "status", "time_s", "predicted_s", "gflops",
               "timestamp_utc", "timing_scope", "provenance", "environment_id", "source",
               "source_sha256", "source_sheet", "source_row"]
    def environment(field):
        value = rows.get("environment_metadata")
        if value is None:
            return None
        return value.map(lambda item: item.get(field) if isinstance(item, dict) else None)
    rows = rows.assign(workload_class="W01", precision="FP64", software_environment=environment("modules"),
                       git_commit=environment("git_commit"))
    # Prefer recorded inventory. Static architecture remains labeled as a site profile.
    rows["gpu_architecture"] = load_profiles()[platform].gpu_model
    inventory = environment("gpu_inventory")
    if inventory is not None:
        observed = inventory.map(lambda value: ", ".join(sorted({gpu["name"] for gpu in value if gpu.get("name")}))
                                 if isinstance(value, list) else None)
        rows["gpu_architecture"] = observed.where(observed.fillna("").ne(""), rows["gpu_architecture"])
    return rows.reindex(columns=columns)


def platform_profiles(frame, platform, experiments=ROOT / "experiments"):
    profile = load_profiles()[platform]
    scoped = _gemm_evidence(frame)
    scoped = scoped.loc[scoped["platform"].eq(platform)]
    models = calibrations(platform)
    peaks, preflight = load_memory_campaigns(experiments, platform)
    power = [dict(row, job=allocation.get("job_id")) for allocation, rows
             in load_energy_campaigns(experiments, platform) for row in rows]
    measured_topology = []
    for directory, allocation in site_allocations(experiments, "topology", platform):
        for signature, libraries in load_topology_metrics(directory / "metrics.json").items():
            for library, coefficients in libraries.items():
                axes = coefficients.get("summa_sequential", {})
                for axis in ("row", "column"):
                    if axis in axes:
                        measured_topology.append({"Job": allocation["job_id"], "GPUs": allocation["ranks"],
                                                  "Nodes": allocation["nodes"], "Axis": axis, "Strategy": library,
                                                  "Latency (µs)": axes[axis]["latency_us"],
                                                  "Bandwidth (GB/s)": axes[axis]["bandwidth_gb_s"],
                                                  "Source": axes[axis]["source"], "Signature": signature})
    return {
        "platform": profile.model_dump(), "calibrations": models, "compute": observations(frame, platform),
        "memory": peaks, "preflight": preflight, "topology": measured_topology, "energy": power,
        "strong": scaling_metrics(scoped, "strong", allow_campaign=True),
        "weak": scaling_metrics(scoped, "weak"),
    }


def _named_uploads(uploaded):
    if not uploaded or len(uploaded) > 32 or sum(len(raw) for _, raw in uploaded) > 20 * 1024**2:
        raise ValueError("Provide between one and 32 reports totaling at most 20 MiB.")
    return [(name, raw, hashlib.sha256(raw).hexdigest()) for name, raw in uploaded]


def review_reports(forecast, uploaded):
    """Audit reports without persisting rejected bytes or taking paths from uploads."""
    entries = _named_uploads(uploaded)
    with tempfile.TemporaryDirectory(prefix="mgxbench-advisor-") as temporary:
        by_path = {}
        for index, (name, raw, _) in enumerate(entries):
            path = Path(temporary) / f"report-{index}.json"
            path.write_bytes(raw)
            by_path[str(path)] = name
        review = validate_prediction(forecast, by_path)
    for pair in review["pairs"]:
        for evidence in pair["evidence"]:
            evidence["name"] = by_path[evidence.pop("path")]
    review["rejected"] = [{"name": by_path[path], "reason": message}
                          for path, message in review["rejected"].items()]
    return review


def save_feedback(descriptor, forecast, uploaded, selected, *, store=None):
    """Audit again at write time and persist only hash-verified benchmark evidence."""
    from application_advisor.workloads import adapter_for
    if adapter_for(descriptor)[0] != "mgxbench_fp64_gemm" or descriptor.problem.n != forecast.request.size:
        raise ValueError("Feedback descriptor does not match the GEMM forecast workload.")
    if (not forecast.best or selected.get("ranks") != forecast.best.ranks
            or selected.get("strategy") != forecast.best.library
            or (selected.get("platform") and selected["platform"] != forecast.platform)):
        raise ValueError("Feedback configuration does not match the selected forecast.")
    audit = review_reports(forecast, uploaded)
    hashes = {e["sha256"] for pair in audit["pairs"] for e in pair["evidence"]}
    if not hashes:
        raise ValueError("No independently validated evidence was accepted.")
    target = store or HistoryStore()
    folder = target.path.parent / "advisor-evidence"
    folder.mkdir(parents=True, mode=0o700, exist_ok=True)
    locations, environments = [], {}
    for _, raw, digest in _named_uploads(uploaded):
        if digest in hashes and digest not in environments:
            destination = folder / f"{digest}.json"
            if not destination.exists():
                with tempfile.NamedTemporaryFile(dir=folder, delete=False) as output:
                    output.write(raw)
                os.replace(output.name, destination)
            if hashlib.sha256(destination.read_bytes()).hexdigest() != digest:
                raise ValueError("Existing feedback artifact has an invalid fingerprint.")
            locations.append(str(destination))
            job = json.loads(raw)
            metadata = job["environment"]
            environments[digest] = {key: metadata.get(key) for key in (
                "id", "modules", "hostname", "allocation", "binaries", "git_commit")}
    configuration = {"source": "application-advisor-v1", "size": descriptor.problem.n,
                     "ranks": selected["ranks"], "library": selected["strategy"],
                     "descriptor": descriptor.model_dump(mode="json"),
                     "fingerprint": fingerprint(descriptor).model_dump(mode="json"), "selected": selected}
    return target.save_experiment(configuration=configuration, platform=forecast.platform,
                                  predicted=forecast.model_dump(mode="json"),
                                  measured={**audit, "numerical_validation": "PASS", "execution_status": "COMPLETE",
                                            "software_environments": environments},
                                  calibration_provenance=forecast.calibration_provenance,
                                  memory_feasibility=selected.get("memory_feasibility"), result_locations=locations)


def feedback_records(store=None):
    database = store.path if store else studio_home() / "history.sqlite3"
    if not database.is_file():
        return []
    rows = (store or HistoryStore(database)).search()
    return [row for row in rows if row["configuration"].get("source") == "application-advisor-v1"
            and row["measured"].get("numerical_validation") == "PASS"
            and row.get("result_locations")
            and all(Path(file).is_file() and hashlib.sha256(Path(file).read_bytes()).hexdigest() == Path(file).stem
                    for file in row["result_locations"])]
