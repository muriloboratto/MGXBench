"""Remote configuration, script review, and authenticated job actions."""

from __future__ import annotations

from dataclasses import asdict
import sqlite3
import uuid

import streamlit as st

from benchmark import LIBRARY_NAMES
from studio.history import HistoryStore
from studio.platforms import CUSTOM_LAUNCHERS, CUSTOM_PLATFORM
from studio.remote import discover, validate_configuration
from studio.slurm import CANCEL_STATES, TERMINAL_STATES, JobRequest, SlurmService, render_script
from studio.ssh import OpenSSH, SSHError

ERRORS = (ValueError, OSError, SSHError, sqlite3.Error)


def profile_ssh(profile: dict) -> OpenSSH:
    return OpenSSH(profile.get("ssh_alias") or profile.get("hostname", ""),
                   username=profile.get("username", ""), port=profile.get("port"),
                   control_path=profile.get("ssh_control_path"))


def profile_editor(platform: str, profile: dict) -> dict:
    custom = bool(CUSTOM_PLATFORM.fullmatch(platform))
    with st.form(f"v2_profile_{platform}"):
        ssh, cluster = st.columns(2)
        with ssh:
            hostname = st.text_input("Hostname", profile.get("hostname", ""))
            alias = st.text_input("OpenSSH alias", profile.get("ssh_alias", ""))
            username = st.text_input("SSH username", profile.get("username", ""))
            port = st.number_input("SSH port", min_value=1, max_value=65535, value=profile.get("port"),
                                   placeholder="Default from OpenSSH")
            control_path = st.text_input("Authenticated SSH control socket", profile.get("ssh_control_path") or "",
                                         help="Optional path to a control socket established in your terminal.")
        with cluster:
            repository = st.text_input("Remote MGXBench checkout", profile.get("remote_repository", ""))
            working = st.text_input("Remote working directory", profile.get("remote_working_directory") or "")
            account = st.text_input("SLURM account", profile.get("account", ""))
            partition = st.text_input("SLURM partition", profile.get("partition", ""))
            qos = st.text_input("SLURM QoS", profile.get("qos", ""))
            walltime = st.text_input("Walltime", profile.get("walltime", "00:20:00"), help="HH:MM:SS")
            gpus = st.number_input("Default GPU allocation", min_value=1, max_value=64,
                                   value=int(profile.get("gpus", 4)), step=1)
        with st.expander("Software environment and sampling"):
            launcher = None
            gpu_model = profile.get("gpu_model", "")
            if custom:
                launchers = list(CUSTOM_LAUNCHERS)
                launcher = st.selectbox("MPI launcher", launchers, index=launchers.index(profile.get("launcher", "mpirun")),
                                        format_func=lambda value: "srun --mpi=pmix" if value == "srun-pmix" else value)
                gpu_model = st.text_input("Expected GPU model (optional)", gpu_model, max_chars=60)
            modules = st.text_input("Module names", ", ".join(profile.get("modules") or ()),
                                    help="Comma-separated module names verified on the cluster.")
            environment = st.text_input("Remote environment initialization file", profile.get("environment_file") or "")
            python = st.text_input("Python executable", profile.get("python_executable", "python3"))
            interval = st.number_input("GPU sampling interval (s)", min_value=0.5, max_value=1.0,
                                       step=0.1, value=float(profile.get("sampling_interval", 1.0)))
        submitted = st.form_submit_button("Save platform settings" if custom else "Apply settings for this session",
                                          type="primary")
    if not submitted:
        return profile
    return {
        **profile,
        "hostname": hostname.strip(), "ssh_alias": alias.strip(), "username": username.strip(), "port": port,
        "ssh_control_path": control_path.strip() or None, "remote_repository": repository.strip(),
        "remote_working_directory": working.strip() or None, "account": account.strip(),
        "partition": partition.strip(), "qos": qos.strip(), "walltime": walltime.strip(), "gpus": gpus,
        "modules": tuple(name.strip() for name in modules.split(",") if name.strip()),
        "environment_file": environment.strip() or None, "python_executable": python.strip(),
        "sampling_interval": interval,
        "launcher": launcher,
        "gpu_model": gpu_model.strip(),
    }


def connect(profile: dict) -> dict:
    try:
        return {"state": "CONNECTED", "details": discover(profile_ssh(profile), profile.get("remote_repository", ""))}
    except ERRORS as error:
        return {"state": "DISCONNECTED", "error": str(error)}


def make_request(experiment, profile: dict, candidate: dict | None = None) -> JobRequest:
    selection = candidate or {}
    protocol = selection.get("measurement_protocol") or {}
    decomp = selection.get("decomposition", "2d")
    ranks = int(selection.get("ranks", experiment.ranks))
    return JobRequest(
        platform=experiment.platform, ssh_alias=profile.get("ssh_alias") or profile.get("hostname", ""),
        ssh_username=profile.get("username", ""), ssh_port=profile.get("port"),
        ssh_control_path=profile.get("ssh_control_path"), remote_repository=profile.get("remote_repository", ""),
        remote_working_directory=profile.get("remote_working_directory"), partition=profile.get("partition", ""),
        account=profile.get("account", ""), qos=profile.get("qos", ""), walltime=profile.get("walltime", "00:20:00"),
        size=experiment.size, ranks=ranks, nodes=int(selection.get("nodes") or 1), decomposition=decomp,
        libraries=(selection.get("library") or "MMM",), compute_backend=selection.get("compute_backend", "cublas"),
        memory=selection.get("memory", "explicit"), grid_rows=selection.get("grid_rows"),
        grid_cols=selection.get("grid_cols"), summa_bk=selection.get("summa_bk"),
        warmup=protocol.get("warmup", 2), repeats=protocol.get("repeats", 10),
        warmup_mode=protocol.get("warmup_mode", "external"), inner_loops=protocol.get("inner_loops", 1),
        device_map=protocol.get("device_map", "local"), memory_preflight="strict", live_monitoring=True,
        sampling_interval=float(profile.get("sampling_interval", 1.0)), modules=tuple(profile.get("modules") or ()),
        python_executable=profile.get("python_executable", "python3"), environment_file=profile.get("environment_file"),
        launcher=profile.get("launcher"), gpu_model=profile.get("gpu_model", ""),
    )


def validate(request: JobRequest) -> dict:
    with st.spinner("Validating the CLI, software environment, and SLURM request…"):
        return validate_configuration(request.ssh_connection(), request)


def job_options(request: JobRequest) -> JobRequest:
    with st.expander("Benchmark details"):
        details = asdict(request)
        strategies = st.multiselect("Communication strategies", LIBRARY_NAMES, default=list(request.libraries),
                                    format_func=lambda key: f"{key} · {LIBRARY_NAMES[key]}")
        st.caption("The demo starts with MPI-SYNC (MMM). AUTO in the CLI selects a calibrated candidate.")
        if not strategies:
            raise ValueError("Select a communication strategy.")
        details["libraries"] = tuple(strategies)
        details["warmup"] = int(st.number_input("Warmups", min_value=0, value=request.warmup, step=1))
        details["repeats"] = int(st.number_input("Repeats", min_value=1, value=request.repeats, step=1))
        return JobRequest(**details)


def render_draft(store: HistoryStore, request: JobRequest, draft_id: str, *, prediction: dict | None = None,
                 reviewed_script: str | None = None) -> None:
    script = reviewed_script if reviewed_script is not None else render_script(request, draft_id)
    st.subheader("Review SLURM script")
    st.code(script, language="bash")
    st.download_button("Download SLURM script", script, f"mgx-{draft_id}.slurm", "text/plain")
    record = store.get(draft_id)
    if record is not None:
        st.info(f"Job {record.get('job_id') or 'receipt pending'} · {record['status']}")
        return
    approved = st.checkbox("I authorize this exact script to run under my SLURM account.", key=f"v2_submit_{draft_id}")
    if st.button("Submit approved job", type="primary", disabled=not approved, key=f"v2_sbatch_{draft_id}"):
        try:
            service = SlurmService(store, request.ssh_connection())
            record = service.submit(request, draft_id, confirmed=approved, predicted=prediction, reviewed_script=script)
            st.session_state["v2_job"] = f"{record['id']}"
            st.success(f"Job {record.get('job_id') or 'receipt pending'} · {record['status']}")
        except ERRORS as error:
            st.error(f"Inspect the submission record before retrying. {error}")


def selected_job(store: HistoryStore, platform: str, *, key: str) -> dict | None:
    jobs = {item["id"]: item for item in store.search(platform=platform) if item.get("job_name")}
    if not jobs:
        st.info("No tracked jobs for this platform.")
        return None
    prefer = st.session_state.get("v2_job")
    requested_job = st.query_params.get("job")
    if requested_job:
        prefer = next((key for key, record in jobs.items() if record.get("job_id") == requested_job), prefer)
    index = list(jobs).index(prefer) if prefer in jobs else 0
    selected = st.selectbox("Tracked job", list(jobs), index=index, key=key,
                            format_func=lambda item: f"{jobs[item].get('job_id') or 'Receipt pending'} · {jobs[item]['status']}")
    return jobs[selected]


def render_actions(store: HistoryStore, record: dict) -> None:
    request = historical_job_request(record)
    if request is None:
        return
    identifier = record["id"]
    service = SlurmService(store, request.ssh_connection())
    refresh, retrieve = st.columns(2)
    if refresh.button("Refresh job status", key=f"v2_status_{identifier}"):
        status = service.status(identifier)
        record = store.get(identifier)
        if status is None:
            st.warning("The scheduler did not return a matching job record.")
    st.caption(f"Job {record.get('job_id') or 'receipt pending'} · {record['status']}")
    if retrieve.button("Retrieve result files", key=f"v2_retrieve_{identifier}",
                       disabled=record["status"] not in TERMINAL_STATES):
        with st.spinner("Retrieving and verifying remote artifacts…"):
            record = service.retrieve(identifier)
        st.success("Sweep artifacts and recommendations are available in Sweep & Advice."
                   if request.sweep_sizes else "Experimental artifacts are available in Experiments.")
    if record["status"] in CANCEL_STATES and record.get("job_id"):
        with st.expander("Cancel job"):
            approved = st.checkbox(f"I authorize cancellation of job {record['job_id']}.", key=f"v2_cancel_{identifier}")
            if st.button("Cancel approved job", disabled=not approved, key=f"v2_scancel_{identifier}"):
                service.cancel(identifier, record["job_id"], confirmed=approved)
                st.success("Cancellation request sent to SLURM.")


def historical_job_request(record: dict) -> JobRequest | None:
    """Validate archived job settings before exposing remote actions in either view."""
    configuration = record.get("configuration")
    try:
        if not isinstance(configuration, dict):
            raise ValueError("The saved configuration is missing.")
        request = JobRequest(**configuration)
        if any(type(value) is not int for value in (request.size, request.ranks, request.nodes, request.repeats)):
            raise ValueError("Matrix size, ranks, nodes and repeats must be integers.")
        return request
    except (TypeError, ValueError, OverflowError) as error:
        st.warning(f"Historical job is read-only because its saved configuration is incomplete or invalid. {error}")
        st.caption(f"Job {record.get('job_id') or 'receipt pending'} · {record.get('status', 'Unknown status')}")
        if isinstance(configuration, dict):
            fields = ("platform", "partition", "size", "ranks", "nodes", "decomposition", "libraries",
                      "compute_backend", "memory", "sweep_sizes")
            with st.expander("Saved workload"):
                st.json({field: configuration[field] for field in fields if field in configuration})
        st.info("Use REPLAY for archived telemetry or Experiments for saved results. "
                "To run the workload again, review the platform profile in Settings and create a new job in Remote Jobs.")
        return None


def draft_key() -> str:
    return uuid.uuid4().hex
