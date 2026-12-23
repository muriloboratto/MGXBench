"""Streamlit integration for the synchronized Application Advisor explorers."""

from collections import Counter
import json

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as component_html

from dashboard.components.advisor_exports import csv_export, html_export, metadata
from dashboard.components.advisor_performance import (
    DETAILS, PLANES, conditional, deadline_status, format_value, frontier, label, memory_infeasible, plane_rows, scatter,
)
from dashboard.components.advisor_topology import (
    UNVERIFIED, communication_scope, evidence_for, phases, physical_figure, placement, topology_figure, workload,
)


def inspect_event(event, allowed):
    points = (event or {}).get("selection", {}).get("points", [])
    for point in reversed(points):
        data = point.get("customdata")
        if data and data[0] in allowed:
            return data[0]
    return None


def _from_scatter(chart, inspection, allowed):
    candidate = inspect_event(st.session_state.get(chart), allowed)
    if candidate:
        st.session_state[inspection] = candidate


def _from_topology(selector, inspection):
    st.session_state[inspection] = st.session_state[selector]


def _restore(inspection, candidate):
    st.session_state[inspection] = candidate


def _table(rows, fields):
    return pd.DataFrame([{name: format_value(row.get(key)) for key, name in fields.items()} for row in rows])


def _energy(row):
    if row.get("energy_j") is None:
        return "Unavailable", "GPU energy evidence"
    assumption = row.get("power_source") in ("cli:--gpu-power-w", "assumption")
    return f"{row['energy_j']:,.5g} J", "Assumed GPU power" if assumption else "Calibrated GPU power"


def _cards(best):
    st.subheader("Recommended configuration")
    if not best:
        st.info("No eligible recommendation for this comparison group.")
        return
    st.caption(label(best))
    energy, basis = _energy(best)
    values = [
        ("GPUs", best.get("ranks")), ("Nodes", best.get("nodes")), ("Strategy", best.get("strategy")),
        ("Execution time", f"{format_value(best.get('seconds'))} s"),
        ("GPU-seconds", best.get("gpu_seconds")), ("Estimated GPU energy", energy),
        ("Speedup", f"{best['speedup']:.3g}×" if best.get("speedup") is not None else None),
        ("Memory", best.get("memory_feasibility")), ("Applicability", best.get("applicability")),
    ]
    for i in range(0, len(values), 3):
        for slot, (name, value) in zip(st.columns(3), values[i:i+3]):
            slot.metric(name, format_value(value))
    if conditional(best):
        st.warning("Conditional recommendation. Verify runtime memory capacity before execution.")
    if best.get("energy_j") is not None:
        st.caption(f"Energy basis · {basis.lower()} · {format_value(best.get('mean_gpu_power_w'))} W per GPU.")


def _candidate(row, best):
    name = "Recommended configuration" if best and row["id"] == best["id"] else "User-inspected configuration"
    with st.expander(name + " details", expanded=True):
        st.dataframe(pd.DataFrame([{"Field": title, "Value": format_value(row.get(key))} for key, title in DETAILS.items()]),
                     hide_index=True, width="stretch")
        if row.get("explanation"):
            st.caption(row["explanation"])
        if conditional(row):
            st.warning("Runtime memory verification is required.")
        if row.get("calibration_file"):
            st.caption(f"Calibration file · {row['calibration_file']}")
        if row.get("interval_s"):
            interval = row["interval_s"]
            st.caption(f"Prediction interval {interval['lower']:.4g}–{interval['upper']:.4g} s · "
                       + ("independently evaluated" if interval.get("strict_deadline_eligible") else "descriptive"))


def _why(rows, best, evidence):
    st.subheader("Why this configuration?")
    if best:
        st.write(best.get("explanation", label(best)))
        st.caption("The evaluated comparison group bounds this recommendation.")
        if best.get("prediction_model"):
            st.write(f"Prediction model **{best['prediction_model']}**, applicability "
                     f"**{format_value(best.get('applicability'))}**, memory **{format_value(best.get('memory_feasibility'))}**.")
        if evidence.get("probe"):
            st.write("A measured communication probe matches this candidate's calibration and collective scope.")
        if evidence.get("physical"):
            st.write("A signed archive supplies a measured reference-node matrix. Rank-to-device binding is inferred.")
        else:
            st.write(UNVERIFIED)
    dominated = [row for row in rows if row.get("eligible") and row.get("pareto_optimal") is False]
    excluded = Counter((row.get("reason") or "Excluded with insufficient evidence") for row in rows if not row.get("eligible"))
    if dominated or excluded:
        with st.expander("Dominated and excluded alternatives"):
            if dominated:
                st.caption(f"{len(dominated)} eligible candidates are dominated in time and GPU-seconds.")
                st.dataframe(_table(dominated, {"id": "Candidate", "strategy": "Strategy", "ranks": "GPUs",
                                                "seconds": "Time (s)", "gpu_seconds": "GPU-seconds"}), hide_index=True)
            if excluded:
                st.dataframe([{"Reason": reason, "Candidates": count} for reason, count in excluded.items()],
                             hide_index=True)


def _topo_figure(row, descriptor, evidence, *, best, expanded=False, **options):
    mapping, origin = placement(row, evidence["signature"])
    steps = phases(row, descriptor)
    return topology_figure(row, mapping, origin, steps, recommended=bool(best and row["id"] == best["id"]),
                           expanded=expanded, **options), mapping, steps


def _render_topology(row, best, descriptor, evidence, key):
    controls = st.columns(3)
    modes = ["Cluster", "Expanded nodes"]
    if row.get("grid") and len(row["grid"]) == 2:
        modes.append("SUMMA process grid")
    if evidence.get("physical"):
        modes.append("Measured local links")
    mode = controls[0].selectbox("Topology view", modes, key=f"{key}_layout")
    configured = mode == "Expanded nodes"
    grid = mode == "SUMMA process grid"
    overlays = controls[1].toggle("Communication overlays", value=True, key=f"{key}_overlays")
    animate = controls[2].toggle("Animation controls", value=False, key=f"{key}_animate")
    steps = phases(row, descriptor)
    mapping, origin = placement(row, evidence["signature"])
    nodes = row.get("nodes") or 0
    start = 1
    limit = 1 if configured and nodes > 4 else 4 if configured else 24
    if mapping and not grid and mode != "Measured local links" and nodes > limit:
        if configured:
            start = st.number_input("Compute node", min_value=1, max_value=nodes, value=1,
                                    key=f"{key}_{row['id']}_node")
        else:
            start = st.select_slider("Cluster node page", list(range(1, nodes + 1, limit)),
                                     key=f"{key}_{row['id']}_cluster")
    offset = 0
    if grid and row["ranks"] > 64:
        offset = st.select_slider("First rank in process grid page", list(range(0, row["ranks"], 64)),
                                  key=f"{key}_{row['id']}_grid")
    if configured and mapping:
        count = sum(item["node"] == start for item in mapping)
        if count > 16:
            offset = st.select_slider("First GPU slot in node page", list(range(0, count, 16)),
                                      key=f"{key}_{row['id']}_{start}_slot")
    index = st.selectbox("Communication phase", range(len(steps)), format_func=lambda i: steps[i]["name"],
                         key=f"{key}_{row['id']}_phase") if overlays and mode != "Measured local links" else 0
    if mode == "Measured local links":
        fig = physical_figure(evidence["physical"])
        st.caption("Local reference node. CPU sockets, host RAM, exact per-rank device binding and inter-node routes "
                   "require separate evidence. NIC labels are local to the archived matrix.")
    else:
        fig = topology_figure(row, mapping, origin, steps, expanded=configured, start_node=start,
                              focus_rank=offset, selected_phase=index, animate=animate, overlays=overlays,
                              process_grid=grid, recommended=bool(best and best["id"] == row["id"]))
    st.caption(f"{format_value(row['architecture'])} · {communication_scope(steps, mapping)}")
    if evidence.get("probe"):
        with st.expander("Compatible measured communication probe"):
            probe = evidence["probe"]
            st.caption(probe["source"])
            axes = probe.get("summa_sequential", {})
            records = [(axis, axes[axis]) for axis in ("row", "column") if axis in axes] or [("aggregate", probe)]
            st.dataframe([{"Scope": axis, "Latency proxy (µs)": data["latency_us"],
                           "Fitted bandwidth (GB/s)": data["bandwidth_gb_s"]} for axis, data in records], hide_index=True)
            st.caption("Collective coefficients describe measured communication groups.")
    elif evidence["selected"]:
        st.warning("The selected topology job supplies no compatible probe for this configuration.")
    else:
        st.caption("No compatible measured communication probe is available for this candidate.")
    image_format = st.radio("Plot image download", ("svg", "png"), horizontal=True, key=f"{key}_plot_format")
    if fig.frames:
        component_html(fig.to_html(full_html=True, include_plotlyjs=True, auto_play=False,
                                   config=_config(image_format)), height=435)
    else:
        st.plotly_chart(fig, config=_config(image_format), key=f"{key}_topology_plot")
    if mode != "Measured local links":
        with st.expander("Workload distribution and MPI rank mapping"):
            st.caption(origin)
            entries = workload(row, descriptor, mapping)
            by_rank = {item["rank"]: item for item in mapping}
            for entry in entries:
                entry["Logical GPU slot"] = by_rank.get(entry["Rank"], {}).get("slot")
            if entries:
                st.dataframe(entries, hide_index=True)
                metrics = [f"{name} {format_value(row.get(field))}{unit}" for field, name, unit in (
                    ("memory_gib", "Estimated peak per-GPU HBM", " GiB"),
                    ("memory_occupancy_pct", "HBM occupancy", "%"),
                    ("communication_bytes", "Modeled communication volume per GPU", " B"),
                ) if row.get(field) is not None]
                if metrics:
                    st.caption(" · ".join(metrics))
                sizes = [entry["Owned points"] for entry in entries if "Owned points" in entry]
                if sizes:
                    st.caption(f"Largest/smallest owned stencil domain {max(sizes)/min(sizes):.4g}×.")
    return fig, image_format


def _config(image_format="png"):
    return {"displaylogo": False, "scrollZoom": True, "toImageButtonOptions": {"format": image_format}}


def render_explorers(rows, best, descriptor, advice, key, *, selected_topology=None):
    _cards(best)
    allowed = {row["id"]: row for row in rows if row.get("ranks")}
    selected = best["id"] if best else next(iter(allowed), None)
    inspection = f"{key}_inspected"
    recommendation = best["id"] if best else None
    last = f"{key}_previous_recommendation"
    if st.session_state.get(inspection) not in allowed or st.session_state.get(last) != recommendation:
        st.session_state[inspection] = selected
    st.session_state[last] = recommendation
    inspected_id = st.session_state.get(inspection)

    st.subheader("Time vs. Resource Consumption")
    st.caption("Interactive Performance and Pareto Explorer")
    row1 = st.columns((2, 1, 1))
    plane = row1[0].selectbox("Performance view", tuple(PLANES), key=f"{key}_plane")
    logarithmic = row1[1].toggle("Logarithmic axes", key=f"{key}_log")
    only_frontier = row1[2].toggle("Frontier only", key=f"{key}_frontier_only")
    axis = PLANES[plane]
    eligible_frontier = frontier(rows, axis)
    if eligible_frontier is None:
        st.info("GPU energy estimates use different power sources. A shared energy frontier requires a common basis.")
    elif eligible_frontier:
        st.caption("Frontier recalculated on these axes for eligible candidates. Marker outlines show strategy colors.")
    if descriptor.optimization.deadline_s is not None:
        duration = descriptor.optimization.deadline_s
        policy = "validated upper bound" if descriptor.optimization.deadline_policy == "upper-bound" else "point forecast"
        satisfied = [row for row in rows if row.get("eligible") and deadline_status(row, descriptor) == "Meets deadline"]
        st.caption(f"Deadline {duration:g} s · policy {policy} · {len(satisfied)} eligible configurations meet it.")
        if not satisfied:
            st.warning("No eligible configuration satisfies the deadline with the required evidence.")
        elif advice.objective == "deadline" and best:
            st.write(f"Minimum GPU-seconds among eligible configurations meeting the deadline · **{label(best)}**.")
    chart = f"{key}_scatter"
    fig = scatter(rows, axis, descriptor, recommended=best["id"] if best else None,
                  inspected=inspected_id, logarithmic=logarithmic, frontier_only=only_frontier)
    st.plotly_chart(fig, key=chart, config=_config(), selection_mode="points",
                    on_select=lambda: _from_scatter(chart, inspection, allowed))
    ranked = [row for row in rows if row.get("rank")]
    if ranked:
        with st.expander("Candidate ranking"):
            st.dataframe([{"Rank": row["rank"], "Configuration": label(row),
                           "Time (s)": row["seconds"], "GPU-seconds": row["gpu_seconds"],
                           "Estimated GPU energy (J)": row.get("energy_j"),
                           "Memory feasibility": row.get("memory_feasibility")}
                          for row in sorted(ranked, key=lambda row: row["rank"])], hide_index=True)
    plotted = {row["id"] for row in plane_rows(rows, axis, logarithmic)}
    excluded = [row for row in rows if row["id"] not in plotted]
    if excluded:
        with st.expander(f"Candidates without both displayable metrics ({len(excluded)})"):
            st.dataframe(_table(excluded, {"id": "Candidate", "platform": "Platform", "strategy": "Strategy",
                                         "ranks": "GPUs", "memory_feasibility": "Memory", "reason": "Reason"}),
                         hide_index=True)
    if not allowed:
        _why(rows, best, {})
        _exports(rows, best, descriptor, key, axis, {}, fig)
        return
    st.subheader("Topology-Aware Prediction")
    st.caption("Intelligent GPU Placement and Communication Topology")
    selector = f"{key}_topology_candidate"
    st.session_state[selector] = inspected_id
    a, b = st.columns((3, 1))
    a.selectbox("Inspect configuration", tuple(allowed), format_func=lambda identity: label(allowed[identity]),
                key=selector, on_change=_from_topology, args=(selector, inspection))
    b.button("Restore recommendation", key=f"{key}_restore", disabled=best is None or selected == inspected_id,
             on_click=_restore, args=(inspection, selected))
    row = allowed[inspected_id]
    evidence = evidence_for(row, advice, selected_topology)
    explored = {row["id"]: evidence}
    topo_fig, image_format = _render_topology(row, best, descriptor, evidence, key)
    _candidate(row, best)
    if best and best["id"] not in explored:
        explored[best["id"]] = evidence_for(best, advice, selected_topology)
    _why(rows, best, explored.get(best["id"], {}) if best else {})
    comparison = _compare(allowed, best, descriptor, advice, key, explored, selected_topology, image_format, row["id"])
    _exports(rows, best, descriptor, key, axis, explored, fig, topo_fig, comparison, inspected_id, image_format)


def _compare(allowed, best, descriptor, advice, key, explored, selected_topology, image_format, current_id):
    if len(allowed) < 2:
        return None
    with st.expander("Candidate comparison"):
        ids = list(allowed)
        columns = st.columns(2)
        left = columns[0].selectbox("Reference configuration", ids, index=ids.index(best["id"]) if best else 0,
                                    format_func=lambda identity: label(allowed[identity]), key=f"{key}_compare_left")
        choices = [identity for identity in ids if identity != left]
        alt = columns[1].selectbox("Alternative configuration", choices,
                                   index=choices.index(current_id) if current_id in choices else 0,
                                   format_func=lambda identity: label(allowed[identity]), key=f"{key}_compare_right")
        if not st.toggle("Show comparison diagrams and metrics", key=f"{key}_compare_on"):
            return None
        figs, metrics = [], []
        for column, candidate_id in zip(columns, (left, alt)):
            candidate = allowed[candidate_id]
            if candidate_id not in explored:
                explored[candidate_id] = evidence_for(candidate, advice, selected_topology)
            evidence = explored[candidate_id]
            figure, mapping, steps = _topo_figure(candidate, descriptor, evidence, best=best, animate=False)
            column.plotly_chart(figure, key=f"{key}_comparison_{candidate_id}", config=_config(image_format))
            figs.append(figure)
            metrics.append({"Configuration": label(candidate), "Time (s)": candidate.get("seconds"),
                            "GPU-seconds": candidate.get("gpu_seconds"), "GPU energy (J)": candidate.get("energy_j"),
                            "GPU energy basis": _energy(candidate)[1], "Memory": candidate.get("memory_feasibility"),
                            "Applicability": candidate.get("applicability"),
                            "Logical communication scope": communication_scope(steps, mapping),
                            "Matched collective probe": "Available" if evidence["probe"] else "Unavailable",
                            "Measured local matrix": "Archived reference node" if evidence["physical"] else "Unavailable"})
        st.dataframe(metrics, hide_index=True)
        reference, alternative = allowed[left], allowed[alt]
        if reference.get("seconds") is not None and alternative.get("seconds") is not None:
            st.caption(f"Predicted time difference (alternative minus reference) "
                       f"{alternative['seconds'] - reference['seconds']:+.4g} s.")
        return left, alt, figs


def _exports(rows, best, descriptor, key, axis, explored, figure, topology=None, comparison=None,
             inspected=None, image_format="svg"):
    with st.expander("Download analysis"):
        formats = ["Performance HTML", "Pareto HTML"]
        if topology:
            formats.append("Topology HTML")
        if comparison:
            formats.append("Comparison HTML")
        formats.extend(("Candidate JSON", "Candidate CSV"))
        mode = st.radio("Export format", formats, horizontal=True, key=f"{key}_export_format")
        report = metadata(descriptor, rows, best, explored, inspected=inspected,
                          comparison=comparison[:2] if comparison else None)
        if mode == "Candidate JSON":
            st.download_button("Download", json.dumps(report, indent=2), "mgxbench_application_analysis.json",
                               "application/json", on_click="ignore")
        elif mode == "Candidate CSV":
            st.download_button("Download", csv_export(report), "mgxbench_application_analysis.csv",
                               "text/csv", on_click="ignore")
        elif st.button("Prepare offline HTML", key=f"{key}_prepare_html"):
            # Rebuild the exported performance chart from the safe reporting projection.
            safe_rows = report["candidates"]
            for safe, live in zip(safe_rows, rows):
                safe["power_source"] = safe.get("power_source_sha256")
                if (live.get("memory_evidence") or {}).get("decision") == "skip":
                    safe["memory_evidence"] = {"decision": "skip"}
            if mode in {"Performance HTML", "Pareto HTML"}:
                exported = scatter(safe_rows, axis, descriptor, recommended=best["id"] if best else None,
                                   inspected=inspected, frontier_only=mode == "Pareto HTML",
                                   logarithmic=figure.layout.xaxis.type == "log")
                figures = [exported]
            elif mode == "Topology HTML":
                figures = [topology]
            else:
                figures = comparison[2]
            file_name = {"Performance HTML": "time_vs_resources", "Pareto HTML": "pareto_frontier",
                         "Topology HTML": "topology", "Comparison HTML": "topology_comparison"}[mode]
            data = html_export(mode.removesuffix(" HTML"), figures, report, image_format=image_format)
            st.download_button("Download HTML", data, f"mgxbench_{file_name}.html", "text/html", on_click="ignore")
        st.caption("Offline HTML includes Plotly and scientific metadata. Use the figure toolbar to save an image.")
