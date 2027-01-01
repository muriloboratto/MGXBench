"""Workspace settings and reviewed experiment configuration."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from typing import Any

import streamlit as st

from studio.platforms import Platform, PlatformCatalog

GPU_OPTIONS = (1, 2, 4, 8, 16, 32, 64)
MATRIX_OPTIONS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, "Custom size")
POLICIES = {"time": "Time-optimal", "gpu-seconds": "Resource-optimal", "pareto": "Pareto balanced", "energy": "Energy-optimal"}
MODULES = {
    "Remote Jobs": ("dns", "Configure a benchmark, review its Slurm script, and submit it to the cluster."),
    "Sweep & Advice": ("stacked_line_chart", "Run several matrix sizes and communication strategies in one job."),
    "Live Monitoring": ("monitoring", "Follow job progress, GPU utilization, and power live or from a recording."),
    "Predictive Autotuning": ("tune", "Estimate a suitable configuration from measurements and calibration data."),
    "Pareto Analysis": ("scatter_plot", "Compare execution time and GPU-seconds across comparable runs."),
    "Experiments": ("folder_open", "Inspect saved measurements and export the evidence behind each run."),
    "Settings": ("settings", "Set up SSH, the Slurm account and partition, and the remote software environment."),
}
CONNECTION_INDICATORS = {
    "DISCONNECTED": ("disconnected", "Disconnected"),
    "CONNECTING": ("connecting", "Connecting…"),
    "CONNECTED": ("connected", "Connected"),
    "FAILED": ("failed", "Connection failed"),
}


@dataclass(frozen=True)
class Experiment:
    platform: str
    ranks: int
    size: int
    objective: str


def navigate(section: str) -> None:
    st.session_state["v2_section"] = section


def set_platform(platform: str) -> None:
    st.session_state["v2_platform"] = platform


@st.dialog("Add platform")
def add_platform(catalog: PlatformCatalog, hidden: dict[str, Platform]) -> None:
    st.caption("Add an NVIDIA GPU cluster that you can reach over SSH and that runs Slurm.")
    with st.form("v2_add_platform"):
        name = st.text_input("Platform name", max_chars=60)
        hostname = st.text_input("SSH hostname or OpenSSH alias", max_chars=128)
        gpu_model = st.text_input("GPU model (optional)", max_chars=60, placeholder="H100")
        location = st.text_input("Location (optional)", max_chars=60)
        if st.form_submit_button("Add and open Settings", type="primary"):
            from studio.jobs_view import ERRORS

            try:
                key = catalog.add(name, hostname, gpu_model, location)
            except ERRORS as error:
                st.error(str(error))
            else:
                set_platform(key)
                # The sidebar widget owns v2_section during the current run.
                st.session_state["v2_next_section"] = "Settings"
                st.rerun()
    if hidden:
        st.divider()
        key = st.selectbox("Previously removed platform", hidden, format_func=lambda item: hidden[item].name)
        if st.button("Restore platform"):
            catalog.set_visible(key, True)
            set_platform(key)
            st.rerun()


@st.dialog("Remove platform")
def remove_platform(catalog: PlatformCatalog, platforms: dict[str, Platform], selected: str) -> None:
    keys = list(platforms)
    key = st.selectbox("Platform to remove", keys, index=keys.index(selected),
                       format_func=lambda item: platforms[item].name)
    st.caption("You can restore the platform from Add platform. Its settings and experiment history are kept.")
    if st.button("Remove from Workspace", type="primary"):
        catalog.set_visible(key, False)
        st.rerun()


def platform_cards(platform: str | None, mode: str, connections: dict, platforms: dict[str, Platform]) -> None:
    entries = list(platforms.items())
    for offset in range(0, len(entries), 3):
        for card, (key, details) in zip(st.columns(3), entries[offset:offset + 3]):
            with card.container(border=True, height="stretch", key=f"v2_card_{key}"):
                connection = (connections.get(key) or {}) if mode == "LIVE" else {}
                state = "FAILED" if connection.get("error") else connection.get("state", "DISCONNECTED")
                style, label = CONNECTION_INDICATORS.get(state, CONNECTION_INDICATORS["DISCONNECTED"])
                st.html(f'<div class="platform-card-heading"><h3>{escape(details.name)}</h3>'
                        f'<span class="platform-connection {style}" role="status">'
                        f'<span class="platform-connection-icon" aria-hidden="true"></span>{label}</span></div>')
                metadata = " · ".join(filter(None, (details.gpu_model, details.location)))
                if metadata:
                    st.write(metadata)
                if state == "CONNECTED":
                    remote = connection["details"]
                    available = bool(remote.get("repository_found") and remote.get("slurm_version"))
                    st.caption("Repository and Slurm detected" if available else "Remote prerequisites pending")
                elif state == "CONNECTING":
                    st.caption("Checking SSH and Slurm…")
                else:
                    st.caption("Remote availability unverified")
                st.button(f"{'Selected' if platform == key else 'Select'} {details.name}", key=f"v2_platform_{key}",
                          type="primary" if platform == key else "secondary", width="stretch",
                          on_click=set_platform, args=(key,))


def gpu_choices(platform: str, discovery: dict[str, Any] | None, partition: str) -> tuple[int, ...]:
    # The current repository's JUPITER recipe covers one GPU. Apply the
    # scheduler's explicit single-node limits when the selected site reports them.
    options = (1,) if platform == "jupiter" else GPU_OPTIONS
    partitions = (discovery or {}).get("partitions", [])
    matching = [record for record in partitions if record.get("name") == partition]
    if matching and not any(record.get("available") for record in matching):
        return ()
    matching = [record for record in matching if record.get("available")]
    configured_limit = None
    if matching and all(isinstance(row.get("gpus_per_node"), int) for row in matching):
        configured_limit = max(row["gpus_per_node"] for row in matching)
    return tuple(value for value in options if configured_limit is None or value <= configured_limit)


def experiment_configuration(experiment: Experiment, discovery: dict | None, profile: dict) -> Experiment | None:
    st.subheader("Experiment configuration")
    allocation, matrix, optimization = st.columns(3)
    platform = experiment.platform
    options = gpu_choices(platform, discovery, profile.get("partition", ""))
    ranks_key = f"v2_ranks_{platform}"
    if not options:
        allocation.warning("No GPUs are eligible in the selected partition.")
        return None
    if st.session_state.get(ranks_key) not in options:
        st.session_state[ranks_key] = experiment.ranks if experiment.ranks in options else options[0]
    ranks = allocation.selectbox("GPU allocation", options, key=ranks_key,
                                 format_func=lambda count: f"{count} GPU{'s' if count != 1 else ''}")
    default_size = experiment.size if experiment.size in MATRIX_OPTIONS else "Custom size"
    size = matrix.selectbox("Matrix size", MATRIX_OPTIONS, index=MATRIX_OPTIONS.index(default_size), key="v2_size",
                            format_func=lambda value: f"{value:,}" if isinstance(value, int) else value)
    if size == "Custom size":
        size = int(matrix.number_input("Custom matrix dimension", min_value=1, max_value=2**31 - 1,
                                       step=1, value=experiment.size, key="v2_custom_size"))
    objective = optimization.selectbox("Optimization policy", POLICIES, index=list(POLICIES).index(experiment.objective),
                                       format_func=POLICIES.__getitem__, key="v2_objective")
    return Experiment(platform, ranks, size, objective)


def experiment_summary(experiment: Experiment, platform_name: str) -> None:
    with st.container(border=True, key="v2_configuration_summary"):
        st.write(f"**{platform_name}** · {experiment.ranks} GPUs · {experiment.size:,} × {experiment.size:,} · {POLICIES[experiment.objective]}")


def module_cards() -> None:
    st.subheader("Workspace")
    modules = list(MODULES.items())
    for row in (modules[:3], modules[3:]):
        for column, (name, (icon, description)) in zip(st.columns(len(row)), row):
            with column.container(border=True, height="stretch", key=f"v2_module_{icon}"):
                st.button(name, icon=f":material/{icon}:", type="tertiary", width="stretch",
                          key=f"v2_navigate_{icon}", on_click=navigate, args=(name,))
                st.caption(description)
