"""Live job operations and local experiment history."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from collections.abc import Mapping
from dataclasses import asdict

import streamlit as st

from benchmark import LIBRARY_NAMES
from configuration.grid import resolve_grid
from dashboard.services.history import HistoryStore
from dashboard.services.results import combine_results, load_results
from dashboard.services.slurm import (
    CANCEL_STATES,
    SITE_RUNTIMES,
    TERMINAL_STATES,
    JobRequest,
    SlurmService,
    render_script,
)
from dashboard.services.ssh import OpenSSH, SSHError

ERRORS = (OSError, ValueError, SSHError, sqlite3.Error)
CONFIGURATION_KEY = "studio_execution_configuration"
PREDICTION_KEY = "studio_execution_prediction"
DRAFT_KEY = "studio_slurm_draft"


def _number(values, key, default, minimum=1):
    try:
        return max(minimum, int(values.get(key, default)))
    except (TypeError, ValueError):
        return default


def _choose_column(options, default):
    return options.index(default) if default in options else 0


def _linked_prediction(request: JobRequest, prediction: dict | None) -> dict | None:
    if not prediction or prediction.get("platform") != request.platform or not prediction.get("best"):
        return None
    best = prediction["best"]
    keys = ("decomposition", "ranks", "nodes", "compute_backend", "memory", "ucx")
    if any(best.get(key) != getattr(request, key) for key in keys):
        return None
    if prediction.get("request", {}).get("size") != request.size or tuple(request.libraries) != (best["library"],):
        return None
    if request.decomposition == "2d":
        grid = resolve_grid(request.ranks, request.grid_rows, request.grid_cols)
        if grid != (best.get("grid_rows"), best.get("grid_cols")) or (request.summa_bk or 256) != best.get("summa_bk"):
            return None
        slots = best.get("nvshmem_source_slots")
        if slots is not None and request.nvshmem_source_slots != int(slots):
            return None
    # Final comparability depends on the live calibration signature after execution.
    return prediction


def _draft_form(platform: str) -> None:
    runtime = SITE_RUNTIMES[platform]
    initial = st.session_state.get(CONFIGURATION_KEY, {})
    initial_platform = initial.get("platform") or (st.session_state.get(PREDICTION_KEY) or {}).get("platform")
    fields = initial if initial_platform in (None, platform) else {}
    prediction = st.session_state.get(PREDICTION_KEY) if initial_platform == platform else None
    predicted_request = (prediction or {}).get("request") or {}
    protocol = fields.get("measurement_protocol") or ((prediction or {}).get("best") or {}).get("measurement_protocol") or {}
    session_key = hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode()).hexdigest()[:12]
    default_libraries = fields.get("libraries") or [fields.get("library", "MMM")]
    default_libraries = [value for value in default_libraries if value in LIBRARY_NAMES]
    st.caption(f"Site recipe from {runtime.example}")

    with st.form(f"studio-job-{platform}-{session_key}"):
        if fields.get("ucx") is not None:
            st.caption("Selected UCX policy")
            st.json(fields["ucx"])
        connection, allocation = st.columns(2)
        with connection:
            ssh_alias = st.text_input("OpenSSH alias", value=fields.get("ssh_alias", ""), placeholder=platform)
            remote_repository = st.text_input("Remote MGXBench checkout", value=fields.get("remote_repository", ""),
                                              placeholder="/absolute/path/to/MGXBench")
            account = st.text_input("SLURM account", value=fields.get("account", ""))
        with allocation:
            partition = st.text_input("Partition", value=fields.get("partition", ""), placeholder=runtime.partition_example)
            qos = st.text_input("QoS (optional)", value=fields.get("qos", ""))
            walltime = st.text_input("Walltime (HH:MM:SS)", value=fields.get("walltime", "00:20:00"))
        a, b, c = st.columns(3)
        with a:
            size = st.number_input("Matrix dimension N", min_value=1, step=1, value=_number(fields, "size", 4096))
            ranks = st.number_input("GPU count / MPI ranks", min_value=1, step=1, value=_number(fields, "ranks", 1))
            nodes = st.number_input("Nodes", min_value=1, step=1, value=_number(fields, "nodes", 1))
        with b:
            decompositions = ["1d", "2d"]
            decomposition = st.selectbox("Decomposition", decompositions,
                                         index=_choose_column(decompositions, fields.get("decomposition")))
            libraries = st.multiselect("Communication strategies", list(LIBRARY_NAMES), default=default_libraries)
            backends = ["cuda", "cublas"]
            backend = st.selectbox("Compute backend", backends,
                                   index=_choose_column(backends, fields.get("compute_backend")))
            modes = ["explicit", "managed", "unified"]
            memory = st.selectbox("Memory mode", modes, index=_choose_column(modes, fields.get("memory")))
        with c:
            grid_rows = st.number_input("2D grid rows (0 = auto)", min_value=0, step=1,
                                        value=_number(fields, "grid_rows", 0, 0))
            grid_cols = st.number_input("2D grid columns (0 = auto)", min_value=0, step=1,
                                        value=_number(fields, "grid_cols", 0, 0))
            summa_bk = st.number_input("SUMMA panel width (0 = default)", min_value=0, step=1,
                                       value=_number(fields, "summa_bk", 0, 0))
            slots = ["Runtime default", "1", "2"]
            source_slots = st.selectbox("2D NVSHMEM source slots", slots,
                                        index=_choose_column(slots, str(fields.get("nvshmem_source_slots"))))
        with st.expander("Measurement protocol"):
            defaults = {**protocol, **fields}
            a, b = st.columns(2)
            with a:
                warmup = st.number_input("Warmups", min_value=0, step=1, value=_number(defaults, "warmup", 1, 0))
                repeats = st.number_input("Repeats", min_value=1, step=1, value=_number(defaults, "repeats", 3))
                loops = st.number_input("Inner loops", min_value=1, step=1, value=_number(defaults, "inner_loops", 1))
            with b:
                warmup_modes = ["external", "internal"]
                warmup_mode = st.selectbox("Warmup mode", warmup_modes,
                                           index=_choose_column(warmup_modes, defaults.get("warmup_mode")))
                device_modes = ["local", "explicit"] if platform == "sdumont" else ["local"]
                device_map = st.selectbox("Device mapping", device_modes,
                                          index=_choose_column(device_modes, defaults.get("device_map")))
        with st.expander("Runtime memory preflight"):
            policies = ["Runtime default", "auto", "strict", "warn", "off"]
            policy = st.selectbox("Preflight policy", policies, index=_choose_column(
                policies, fields.get("memory_preflight", predicted_request.get("memory_preflight"))
            ))
            default_margin = fields.get("memory_safety_margin")
            margin_pct = float(default_margin * 100) if default_margin is not None else (
                float(predicted_request["hbm_safety_margin"]) if predicted_request.get("hbm_safety_margin") else None
            )
            margin = st.number_input("Safety margin override (%)", min_value=0.0, max_value=100.0, step=1.0,
                                     value=margin_pct)
            host_limit = st.number_input("Host memory budget (MiB, 0 = unspecified)", min_value=0, step=1,
                                         value=_number({**predicted_request, **fields}, "max_host_memory_mib", 0, 0))
            oversubscription = st.checkbox("Allow oversubscription", value=bool(
                fields.get("allow_oversubscription", predicted_request.get("allow_oversubscription", False))
            ))
        check = st.form_submit_button("Validate SSH connection")
        review = st.form_submit_button("Review SLURM script", type="primary")

    if check:
        try:
            st.success(f"Connected to {ssh_alias}. {OpenSSH(ssh_alias).validate()}")
        except ERRORS as error:
            st.error(str(error))

    if review:
        try:
            request = JobRequest(
                platform=platform, ssh_alias=ssh_alias, remote_repository=remote_repository,
                partition=partition, account=account, qos=qos, walltime=walltime,
                size=size, ranks=ranks, nodes=nodes, decomposition=decomposition, libraries=tuple(libraries),
                compute_backend=backend, memory=memory, grid_rows=(grid_rows or None) if decomposition == "2d" else None,
                grid_cols=(grid_cols or None) if decomposition == "2d" else None,
                summa_bk=(summa_bk or None) if decomposition == "2d" else None,
                nvshmem_source_slots=int(source_slots) if decomposition == "2d" and source_slots in {"1", "2"} else None,
                warmup=warmup, repeats=repeats, warmup_mode=warmup_mode, inner_loops=loops, device_map=device_map,
                memory_preflight=policy if policy != policies[0] else None,
                memory_safety_margin=margin / 100 if margin is not None else None,
                max_host_memory_mib=host_limit or None, allow_oversubscription=oversubscription,
                ucx=fields.get("ucx"),
            )
        except ValueError as error:
            st.error(str(error))
            return
        prediction = _linked_prediction(request, st.session_state.get(PREDICTION_KEY))
        previous = st.session_state.get(DRAFT_KEY)
        if previous is None or previous["request"] != asdict(request) or previous["prediction"] != prediction:
            st.session_state[DRAFT_KEY] = {
                "request": asdict(request), "id": uuid.uuid4().hex, "prediction": prediction,
            }


def _render_draft(store: HistoryStore, draft: dict) -> None:
    request = JobRequest(**draft["request"])
    experiment_id = draft["id"]
    prediction = draft["prediction"]
    script = render_script(request, experiment_id)
    st.subheader("Reviewed submission")
    st.caption(f"{request.ssh_alias} · {request.remote_repository} · {request.nodes} nodes · {request.ranks} GPUs")
    if prediction:
        st.caption("Linked to the selected calibrated prediction. Comparison requires a matching live measurement signature.")
    st.code(script, language="bash")
    st.download_button("Download SLURM script", script, f"mgx-{experiment_id}.slurm", "text/plain")
    record = store.get(experiment_id)
    if record is None:
        confirmed = st.checkbox("I authorize this exact submission under my SLURM account.",
                                key=f"studio-submit-confirm-{experiment_id}")
        if st.button("Submit job", type="primary", disabled=not confirmed, key=f"studio-submit-{experiment_id}"):
            best = (prediction or {}).get("best") or {}
            memory = best.get("memory_preflight_estimate") or {}
            try:
                result = SlurmService(store, OpenSSH(request.ssh_alias)).submit(
                    request, experiment_id, confirmed=confirmed, predicted=prediction,
                    prediction_model=best.get("prediction_model"),
                    calibration_provenance=(prediction or {}).get("calibration_provenance"),
                    memory_feasibility=memory.get("memory_capacity_class") or memory.get("status"),
                )
                st.success(f"Job {result['job_id']} submitted to {SITE_RUNTIMES[request.platform].name}.")
            except ERRORS as error:
                st.error(f"Submission outcome requires reconciliation. {error}")
    else:
        st.caption(f"Existing submission · {record['status']}")
        if st.button("Create a separate submission draft", key=f"studio-new-draft-{experiment_id}"):
            st.session_state[DRAFT_KEY] = {**draft, "id": uuid.uuid4().hex}
            st.rerun()


def _import_measurement(record: dict) -> None:
    archive = load_results(record["result_locations"])
    current = st.session_state.get("studio_results")
    st.session_state["studio_results"] = combine_results(*(frame for frame in (current, archive) if frame is not None))


def _render_job_tracker(store: HistoryStore, platform: str) -> None:
    jobs = {record["id"]: record for record in store.search(platform=platform) if record.get("job_name")}
    st.subheader("Tracked jobs")
    if not jobs:
        st.info("Submit an experiment to track its job and retrieve results here.")
        return
    selected = st.selectbox("Tracked job", list(jobs),
                            format_func=lambda item: f"{jobs[item].get('job_id') or 'Pending receipt'} · {item[:8]}")
    record = jobs[selected]
    config = record["configuration"]
    service = SlurmService(store, OpenSSH(config["ssh_alias"]))
    actions = st.columns(3)
    with actions[0]:
        if st.button("Refresh job status"):
            try:
                status = service.status(selected)
                if status is None:
                    st.info("The scheduler has no visible matching record yet.")
                record = store.get(selected)
            except ERRORS as error:
                st.error(str(error))
    with actions[1]:
        if st.button("Read job logs", disabled=not record.get("job_id")):
            try:
                st.session_state[f"studio-logs-{selected}"] = service.logs(selected)
            except ERRORS as error:
                st.error(str(error))
    with actions[2]:
        if st.button("Retrieve results", disabled=record["status"] not in TERMINAL_STATES):
            try:
                record = service.retrieve(selected)
                st.success("Benchmark files saved to the local result archive.")
            except ERRORS as error:
                st.error(f"Results could not be retrieved. {error}")
                st.caption("Open the job's logs for the application and scheduler output.")

    scheduler = record.get("scheduler") or {}
    st.dataframe([{
        "Job ID": record.get("job_id"), "Platform": SITE_RUNTIMES[platform].name,
        "State": record["status"], "Partition": scheduler.get("partition") or config["partition"],
        "Account": scheduler.get("account") or config["account"], "Nodes": scheduler.get("nodes") or config["nodes"],
        "GPUs requested": config["ranks"], "Elapsed": scheduler.get("elapsed"),
        "Submitted": scheduler.get("submit_time"), "Recorded (UTC)": record["timestamp"],
    }], hide_index=True, width="stretch")
    if record["status"] in {"SUBMITTING", "SUBMISSION_UNKNOWN"}:
        st.warning("Refresh job status to reconcile the original submission before considering another job.")
    if record.get("execution_error"):
        st.caption(record["execution_error"])
    if record.get("job_id") and record["status"] in CANCEL_STATES:
        job_id = record["job_id"]
        confirmed = st.checkbox(f"I authorize cancellation of job {job_id}.", key=f"studio-cancel-confirm-{selected}")
        if st.button("Request cancellation", disabled=not confirmed, key=f"studio-cancel-{selected}"):
            try:
                service.cancel(selected, job_id, confirmed=confirmed)
                st.rerun()
            except ERRORS as error:
                st.error(str(error))

    logs = st.session_state.get(f"studio-logs-{selected}")
    if logs is not None:
        for label, contents in logs.items():
            with st.expander(f"Job {label}"):
                if contents is None:
                    st.caption("Log unavailable.")
                else:
                    st.caption("Most recent 64 KiB")
                    st.code(contents or "(empty)", language="text")
    if record.get("result_locations"):
        if record.get("measurement_validated"):
            st.caption("MEASURED · numerical validation passed.")
        else:
            st.warning(f"Result validation incomplete. {record.get('measurement_validation_error') or ''}")
        comparison = record.get("measured_validation")
        if comparison and comparison["status"] == "COMPARABLE":
            a, b, c = st.columns(3)
            a.metric("Measured time (s)", f"{comparison['measured_s']:.5g}")
            b.metric(f"{comparison['prediction_provenance'].capitalize()} time (s)", f"{comparison['predicted_s']:.5g}")
            c.metric("Absolute prediction error", f"{comparison['absolute_percentage_error']:.2f}%")
        elif comparison:
            st.caption(f"Prediction validation unavailable. {comparison['reason']}")
        if st.button("Add retrieved results to Analytics"):
            try:
                _import_measurement(record)
                st.success("Retrieved records are available in Performance Analytics.")
            except ERRORS as error:
                st.error(str(error))


def render_jobs(mode: str, platform: str | None = None) -> None:
    st.title("SLURM Job Management")
    if mode != "Live Execution":
        st.info("Select Live Execution in the sidebar to prepare or track remote jobs.")
        return
    if platform not in SITE_RUNTIMES:
        st.info("Select an HPC platform with a configured execution recipe.")
        return
    st.caption("Use your OpenSSH configuration alias and authorized SSH Agent or authenticated connection.")
    try:
        store = HistoryStore()
        _draft_form(platform)
        draft = st.session_state.get(DRAFT_KEY)
        if draft and draft["request"]["platform"] == platform:
            _render_draft(store, draft)
        _render_job_tracker(store, platform)
    except ERRORS as error:
        st.error(str(error))


def _summary(record: Mapping) -> dict:
    config = record.get("configuration") or {}
    best = (record.get("predicted") or {}).get("best") or {}
    measured = (record.get("measured") or {}).get("results") or []
    return {
        "ID": record["id"], "Recorded (UTC)": record["timestamp"], "Platform": record["platform"],
        "State": record["status"], "Job ID": record.get("job_id"), "N": config.get("size"),
        "GPUs": config.get("ranks"), "Nodes": config.get("nodes"), "Decomposition": config.get("decomposition"),
        "Prediction provenance": best.get("provenance"), "Predicted (s)": best.get("predicted_s"),
        "Measured (s)": measured[0].get("mean_s") if len(measured) == 1 else None,
        "Comparison status": (record.get("measured_validation") or {}).get("status"),
    }


def render_history() -> None:
    st.title("Experimental History")
    try:
        store = HistoryStore()
        records = store.search()
    except ERRORS as error:
        st.error(str(error))
        return
    if not records:
        st.info("Saved predictions and tracked jobs will appear here.")
        return
    a, b, c = st.columns(3)
    query = a.text_input("Search experiment records")
    selected_platform = b.selectbox("Platform filter", [""] + sorted({record["platform"] for record in records}),
                                    format_func=lambda value: value or "All platforms")
    selected_status = c.selectbox("Status filter", [""] + sorted({record["status"] for record in records}),
                                  format_func=lambda value: value or "All statuses")
    records = store.search(query=query, platform=selected_platform, status=selected_status)
    if not records:
        st.info("No experiments match these filters.")
        return
    st.dataframe([_summary(record) for record in records], hide_index=True, width="stretch")
    st.download_button("Export filtered history", json.dumps(records, ensure_ascii=False, indent=2),
                       "mgxbench-studio-history.json", "application/json")
    matches = {record["id"]: record for record in records}
    comparison = st.multiselect("Compare experiment records", list(matches),
                                format_func=lambda item: f"{matches[item]['platform']} · {item[:8]}")
    if comparison:
        st.dataframe([_summary(matches[item]) for item in comparison], hide_index=True, width="stretch")
        st.caption("Timing comparisons require compatible workloads, environments and measurement protocols.")
    selected = st.selectbox("Inspect an experiment", list(matches),
                            format_func=lambda item: f"{matches[item]['platform']} · {item[:8]}")
    record = matches[selected]
    st.json(record, expanded=False)
    if record.get("cli"):
        st.code(record["cli"], language="bash")
    if st.button("Load this configuration into SLURM Job Management"):
        st.session_state[CONFIGURATION_KEY] = {**record["configuration"], "platform": record["platform"]}
        st.session_state[PREDICTION_KEY] = record.get("predicted")
        st.session_state.pop(DRAFT_KEY, None)
        st.success("Configuration loaded. Open SLURM Job Management and select its platform in Live Execution mode.")
