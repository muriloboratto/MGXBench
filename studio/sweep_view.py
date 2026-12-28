"""Campaign setup, measured trade-offs, and evidence-backed advice."""

from __future__ import annotations

import json
from dataclasses import replace

import streamlit as st

from benchmark import LIBRARY_NAMES
from studio import jobs_view
from studio.remote import validate_configuration
from studio.slurm import render_script
from studio.sweep import archived_advice, archived_node_placement
from studio.sweep_visuals import REPORT_CSS, advice_banner, comparison_table, node_flow, objective_charts
from studio.workspace import Experiment, MATRIX_OPTIONS, gpu_choices, navigate

DEFAULT_SIZES = (2048, 4096, 8192, 16384)
DEFAULT_STRATEGIES = ("MMM", "YYY", "CCC", "XXX", "NNN")


def _open_monitor(identifier):
    st.session_state["v2_job"] = identifier
    st.session_state.pop("v2_live_job", None)
    navigate("Live Monitoring")


def _configuration(store, experiment, profile, discovery, platform_name):
    allocation, warmups, trial, limits = st.columns(4)
    platform = experiment.platform
    options = gpu_choices(platform, discovery, profile.get("partition", ""))
    counts = tuple(count for count in options if count >= 2)
    if not counts:
        st.info("A sweep requires at least two GPUs in the selected platform's current single-node recipe.")
        return
    nodes = 1
    if platform == "sdumont" and 4 in counts:
        nodes = allocation.selectbox("Compute nodes", (1, 2, 4), key="v2_sweep_nodes")
    if nodes > 1:
        ranks = 4 * nodes
        allocation.caption("4 GPUs per node")
    else:
        ranks = allocation.selectbox("GPU allocation", counts, index=counts.index(experiment.ranks)
                                     if experiment.ranks in counts else 0, key=f"v2_sweep_gpus_{platform}")
    warmup = warmups.number_input("Warmups per case", min_value=0, max_value=20, value=2)
    repeats = trial.number_input("Measured repeats per case", min_value=1, max_value=50, value=10)
    walltime = limits.text_input("Campaign walltime", value="00:20:00", help="HH:MM:SS for the entire allocation.")
    sizes = st.multiselect("Matrix dimensions", [size for size in MATRIX_OPTIONS if isinstance(size, int)],
                           default=DEFAULT_SIZES, format_func=lambda size: f"{size:,}")
    strategies = st.multiselect("Communication strategies", list(LIBRARY_NAMES), default=DEFAULT_STRATEGIES,
                                format_func=lambda code: f"{code} · {LIBRARY_NAMES[code]}")
    if len(sizes) < 2 or len(strategies) < 2:
        st.info("Select at least two matrix dimensions and two communication strategies.")
        return
    with st.container(border=True):
        st.write(f"**{len(sizes) * len(strategies)} cases** · {platform_name} · "
                 f"{ranks} GPUs on {nodes} {'node' if nodes == 1 else 'nodes'}")
        st.caption(f"2D SUMMA · FP64 cuBLAS · Explicit memory requested · {warmup} warmups and {repeats} measured repeats per case")
        if repeats == 1:
            st.caption("One repetition per case demonstrates the workflow. Repeat the campaign to assess measurement variability.")
        st.caption("Each case uses strict memory preflight. The walltime covers the whole campaign.")
    try:
        sizes = tuple(sorted(sizes))
        base = jobs_view.make_request(Experiment(platform, ranks, sizes[0], "pareto"), profile)
        request = replace(base, nodes=nodes, sweep_sizes=sizes, libraries=tuple(strategies),
                          walltime=walltime, warmup=int(warmup), repeats=int(repeats))
    except jobs_view.ERRORS as error:
        st.info(f"Check Settings and campaign inputs. {error}")
        return
    if st.button("Validate Sweep & Generate Script", type="primary"):
        st.session_state.pop("v2_sweep_draft", None)
        identifier = jobs_view.draft_key()
        script = render_script(request, identifier)
        try:
            with st.spinner("Checking the remote CLI and SLURM admission…"):
                validation = validate_configuration(request.ssh_connection(), request, experiment_id=identifier,
                                                    reviewed_script=script)
        except jobs_view.ERRORS as error:
            st.error(str(error))
        else:
            st.session_state["v2_sweep_draft"] = request, identifier, script, validation
    draft = st.session_state.get("v2_sweep_draft")
    if draft and draft[0] == request:
        _, identifier, script, validation = draft
        with st.expander("Remote validation"):
            st.json(validation["checks"])
        jobs_view.render_draft(store, request, identifier, reviewed_script=script)


def _results(analysis, record):
    st.html(REPORT_CSS)
    st.subheader("Strategy advice")
    st.caption(f"Job {analysis['job_id']} · {analysis['gpu_count']} GPUs · {analysis['node'] or 'N/A'} · Explicit memory")
    cases = {case["size"]: case for case in analysis["results"]}
    size = st.selectbox("Inspect matrix dimension", list(cases), format_func=lambda value: f"{value:,} × {value:,}")
    selected = cases[size]
    valid = [row for row in selected["points"] if row["status"] == "MEASURED"]
    objectives = selected["objectives"]
    if not objectives:
        st.warning("No validated strategies for this dimension.")
    else:
        advice_banner(objectives, valid)
        cards = (
            ("Minimum time", objectives["time_optimal"], "median_s", "s"),
            ("Minimum GPU energy", objectives["energy_optimal"], "gpu_energy_j", "kJ"),
            ("Pareto balanced", objectives["pareto_balanced"], "gpu_seconds", "GPU-seconds"),
        )
        for column, (title, point, key, unit) in zip(st.columns(3), cards):
            with column.container(border=True):
                st.metric(title, point["strategy"] if point else "N/A")
                if point:
                    value = point[key] / 1000 if unit == "kJ" else point[key]
                    st.caption(f"{LIBRARY_NAMES[point['strategy']]} · {value:.4g} {unit}")
        if len(valid) < len(selected["points"]):
            st.caption(f"{len(valid)} of {len(selected['points'])} strategies passed validation.")
        st.markdown("**Compare strategies**")
        comparison_table(valid, objectives)
        objective_charts(valid, objectives)
        with st.expander("How the recommendation is calculated"):
            st.write("The weighted score averages normalized time (40%), energy (40%) and the Pareto objective (20%). "
                     "The Pareto component averages the normalized time and GPU-seconds. "
                     "Lower scores are better. Equal scores favor lower execution time.")
            st.caption("Each metric is normalized between the best and worst validated strategy for this dimension.")
            st.markdown(
                "With a fixed GPU count, GPU-seconds are proportional to execution time. This gives the Studio's "
                "performance-oriented policy effective weights of **60% time and 40% GPU energy**. "
                "A 50/50 split gives the normalized metrics equal weight. The choice depends on how much "
                "extra runtime is acceptable to save energy."
            )
            st.markdown(
                "HPC studies explore this trade-off with Pareto frontiers and metrics like EDP (energy × time) "
                "and ED²P (energy × time²), which places more emphasis on speed. An IEEE HPEC study compared "
                "EDP and ED²P for GPU frequency selection on NVIDIA GV100 benchmarks. "
                "[HPC energy survey](https://www.mdpi.com/1996-1073/16/2/890) · "
                "[IEEE HPEC GPU study](https://doi.org/10.1109/HPEC55821.2022.9926317)"
            )
        placement = archived_node_placement(record, size) if analysis["process_grid"] in ([2, 4], [4, 4]) else {}
        node_flow(analysis, objectives, placement)
    with st.expander("Compare dimensions"):
        summary = []
        for case in cases.values():
            result = case["objectives"] or {}
            summary.append({"Matrix": case["size"], **{
                title: (result.get(key) or {}).get("strategy", "N/A") for title, key in (
                    ("Minimum time", "time_optimal"), ("Minimum energy", "energy_optimal"),
                    ("Pareto", "pareto_balanced"), ("Weighted advice", "recommended"),
                )
            }})
        st.dataframe(summary, hide_index=True, width="stretch")
    with st.expander("Measurement evidence"):
        st.caption(analysis["energy_scope"])
        st.dataframe([{"Strategy": row["strategy"], "Status": row["status"],
                       "Recorded memory": row.get("effective_memory"), "Detail": row.get("reason") or
                       (row.get("energy_coverage") or {}).get("reason")} for row in selected["points"]],
                     hide_index=True, width="stretch")
        for row in valid:
            st.caption(row["strategy"])
            st.json(row, expanded=False)
    st.download_button("Export sweep and advice", json.dumps(analysis, indent=2, allow_nan=False),
                       f"sweep-{analysis['job_id']}.json", "application/json")


def render(store, mode, experiment, profile, discovery, platform_name):
    records = {
        row["id"]: row for row in store.search(platform=experiment.platform)
        if (row.get("configuration") or {}).get("sweep_sizes") and (mode == "LIVE" or row.get("sweep_analysis"))
    }
    if mode == "LIVE":
        with st.expander("Configure a sweep", expanded=not records):
            _configuration(store, experiment, profile, discovery, platform_name)
    if not records:
        st.caption("No sweep results are available for this platform.")
        return
    current = st.session_state.get("v2_job")
    requested_job = st.query_params.get("job")
    current = next((key for key, row in records.items() if row.get("job_id") == requested_job), current)
    selection = st.selectbox("Sweep job", list(records), index=list(records).index(current) if current in records else 0,
                             format_func=lambda key: f"{records[key].get('job_id') or 'Receipt pending'} · {records[key]['status']}")
    record = records[selection]
    if mode == "LIVE":
        with st.expander("Job controls", expanded=not record.get("sweep_analysis")):
            jobs_view.render_actions(store, record)
            st.button("Open Live Monitoring", on_click=_open_monitor, args=(selection,), key="v2_sweep_monitor")
        record = store.get(selection)
    if record.get("sweep_analysis"):
        _results(archived_advice(record), record)
