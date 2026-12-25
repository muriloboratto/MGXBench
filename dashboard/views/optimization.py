"""Interactive views for MGXBench's calibrated optimization and preflight."""

from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from autotuning.predictive import LIBRARIES, PREDICTION_MODELS
from autotuning.resource_selection import OBJECTIVES, ranked_candidates
from autotuning.topology import communication_time, load_topology_metrics
from dashboard.services.memory import (
    dimension_multiple,
    estimate_capacity,
    flatten_capacity,
    load_memory_campaigns,
    profile_capacity_limit,
    runtime_memory_report,
)
from dashboard.services.prediction import (
    ROOT,
    PredictionRequest,
    calibration_locations,
    calibrations,
    measurement_command,
    pareto_points,
    predict,
)
from dashboard.services.prediction_validation import validate_prediction
from dashboard.services.results import STRATEGY_COLORS, site_allocations
from dashboard.services.telemetry import load_energy_campaigns, measured_pareto, telemetry_summary


MODEL_LABELS = {
    "extrapolation": "Piecewise power-law interpolation/extrapolation", "power-law": "Power-law",
    "ml": "Physical-feature ridge regression", "physical": "Physical polynomial",
    "topology": "Topology-aware", "AUTO": "AUTO",
}
OBJECTIVE_LABELS = {"time": "Execution time", "gpu-seconds": "GPU-seconds",
                    "energy": "Estimated GPU energy", "pareto": "Pareto (time and GPU-seconds)"}


def _ints(text):
    try:
        return tuple(dict.fromkeys(int(value.strip()) for value in text.split(",") if value.strip()))
    except ValueError as exc:
        raise ValueError("Enter GPU and node counts as comma-separated integers.") from exc


def _source_label(path):
    path = Path(path)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def _number(value, units="", precision=4):
    return f"{value:,.{precision}g}{' ' + units if units else ''}" if value is not None else "Unavailable"


def prediction_form(platform, key_prefix="prediction"):
    models = calibrations(platform)
    rank_default = ", ".join(map(str, sorted({model["ranks"] for model in models}))) or "1"
    with st.form(f"{key_prefix}_form_{platform}"):
        a, b, c = st.columns(3)
        size = a.number_input("Matrix dimension N", min_value=1, value=3328, step=32)
        ranks = b.text_input("GPU candidates", rank_default, help="Comma-separated GPU counts.")
        objective = c.selectbox("Objective", OBJECTIVES, format_func=OBJECTIVE_LABELS.__getitem__)
        a, b, c = st.columns(3)
        decomposition = a.selectbox("Decomposition", ("auto", "1d", "2d"), format_func=str.upper)
        compute = b.selectbox("Compute backend", ("auto", "cuda", "cublas"))
        memory = c.selectbox("Memory mode", ("auto", "explicit", "managed", "unified"))
        a, b, c = st.columns(3)
        libraries = a.multiselect("Communication strategies", ("AUTO", *LIBRARIES), default=["AUTO"])
        method = b.selectbox("Prediction model", PREDICTION_MODELS, format_func=MODEL_LABELS.__getitem__)
        policy = c.selectbox("Pareto policy", ("fastest", "balanced"))
        selected_calibration = st.selectbox(
            "Calibration", [None, *calibration_locations(platform)[1:], *(model["file"] for model in models)],
            format_func=lambda path: _source_label(path) if path else "Search selected platform",
        )
        calibration_path = st.text_input(
            "Calibration path",
            help="Optional path on the Studio host to a model JSON or directory for this platform.",
        )
        st.caption("Numerical precision · FP64")
        with st.expander("UCX settings for CUDA-aware MPI"):
            a, b, c = st.columns(3)
            ucx_tls = a.text_input("UCX transport", placeholder="Inherited, AUTO or a transport filter")
            ucx_rails = b.selectbox("UCX rendezvous rail limit", (None, "AUTO", 1, 2, 3, 4),
                                    format_func=lambda value: "Inherited" if value is None else str(value))
            ucx_protocol = c.selectbox("UCX protocol engine", (None, "AUTO", "v1", "v2"),
                                       format_func=lambda value: "Inherited" if value is None else value)
        with st.expander("Allocation, topology, energy and memory constraints"):
            a, b, c = st.columns(3)
            nodes = a.text_input("Node candidates", help="Comma-separated counts. Blank uses available calibrations.")
            per_node = b.text_input("GPU-per-node candidates", help="Comma-separated counts.")
            placement = c.selectbox("Output placement filter", (None, "root", "distributed", "replicated"),
                                    format_func=lambda value: value or "Any")
            a, b, c = st.columns(3)
            max_gpus = a.number_input("Maximum GPUs", min_value=1, value=None)
            max_nodes = b.number_input("Maximum nodes", min_value=1, value=None)
            panel = c.number_input("SUMMA panel width", min_value=1, value=None)
            a, b, c = st.columns(3)
            grid_rows = a.number_input("Process grid rows", min_value=1, value=None)
            grid_cols = b.number_input("Process grid columns", min_value=1, value=None)
            power = c.number_input("Assumed GPU power (W)", min_value=0.0, value=None)
            a, b, c = st.columns(3)
            deadline = a.number_input("Deadline (s)", min_value=0.0, value=None)
            deadline_policy = b.selectbox("Deadline policy", ("point", "upper-bound"))
            preflight = c.selectbox("Memory preflight policy", ("off", "auto", "strict", "warn"))
            a, b, c = st.columns(3)
            gpu_memory = a.number_input("GPU memory limit (MiB)", min_value=1, value=None)
            host_memory = b.number_input("Host memory limit per node (MiB)", min_value=1, value=None)
            occupancy = c.number_input("Maximum HBM occupancy (%)", min_value=0.0, max_value=100.0, value=None)
            margin = st.number_input("HBM safety margin (%)", min_value=0.0, max_value=99.99, value=0.0)
            allow_oversubscription = st.checkbox("Allow managed-memory oversubscription")
            topology = st.text_input("Measured topology coefficients JSON path")
            energy = st.text_input("Measured power coefficients JSON path")
        submitted = st.form_submit_button("Rank calibrated candidates", type="primary")
    if not submitted:
        return None
    try:
        return PredictionRequest(
            platform=platform, size=size, ranks=_ints(ranks), nodes=_ints(nodes), gpus_per_node=_ints(per_node),
            objective=objective, decomposition=decomposition, libraries=tuple(libraries),
            compute_backend=compute, memory=memory, prediction_model=method,
            pareto_policy=policy, calibration=calibration_path.strip() or selected_calibration,
            grid_rows=grid_rows, grid_cols=grid_cols, summa_bk=panel, output_distribution=placement,
            deadline=deadline, deadline_policy=deadline_policy, gpu_power_w=power,
            energy_metrics=energy.strip() or None, topology_metrics=topology.strip() or None,
            max_gpus=max_gpus, max_nodes=max_nodes, gpu_memory_mib=gpu_memory, max_hbm_occupancy=occupancy,
            hbm_safety_margin=margin, max_host_memory_mib=host_memory, memory_preflight=preflight,
            allow_oversubscription=allow_oversubscription,
            ucx_tls=ucx_tls.strip() or None, ucx_rndv_rails=ucx_rails, ucx_protocol=ucx_protocol,
        )
    except ValueError as exc:
        st.error(str(exc))
        return None


def _candidate_label(item):
    grid = f" · {item.grid_rows}×{item.grid_cols} · panel {item.summa_bk}" if item.grid_rows else ""
    ucx = getattr(item, "ucx", None)
    policy = f" · UCX {ucx['tls'] or 'inherited'}/{ucx['rndv_rails'] or 'inherited'}/{ucx['protocol'] or 'inherited'}" if ucx else ""
    return f"{item.library} · {item.decomposition.upper()} · {item.ranks} GPU · {item.compute_backend}/{item.memory}{grid}{policy}"


def _candidate_table(rows):
    table = pd.DataFrame([{
        "Rank": index,
        "Strategy": item.library,
        "Decomposition": item.decomposition.upper(),
        "GPU": item.ranks,
        "Nodes": item.nodes,
        "Compute": item.compute_backend,
        "Memory": item.memory,
        "Input placement": item.input_distribution,
        "Output placement": item.output_distribution,
        "Grid": f"{item.grid_rows} × {item.grid_cols}" if item.grid_rows else None,
        "Panel": item.summa_bk,
        "Time (s)": item.predicted_s,
        "Throughput (GFLOP/s)": item.predicted_gflops,
        "GPU-s": item.predicted_gpu_seconds,
        "Estimated GPU energy (J)": item.predicted_gpu_energy_j,
        "Mean power (W/GPU)": item.mean_gpu_power_w,
        "Energy input source": ("Operator-provided power assumption"
                                if item.energy_source == "cli:--gpu-power-w" else item.energy_source),
        "HBM estimate (GiB)": item.estimated_peak_memory_gib,
        "Preflight class": item.memory_preflight_estimate["memory_capacity_class"],
        "Preflight decision": item.memory_preflight_estimate["decision"].upper(),
        "Model": item.prediction_model,
        "Calibration": _source_label(item.calibration_file),
        "Calibration signature": item.calibration_signature_id,
        "Provenance": item.provenance,
    } for index, item in enumerate(rows, 1)])
    policies = [getattr(item, "ucx", None) for item in rows]
    if any(policy is not None for policy in policies):
        for key, label in (("tls", "UCX transport"), ("rndv_rails", "UCX rail limit"), ("protocol", "UCX protocol")):
            selected = [policy[key] if policy is not None else "Inapplicable" for policy in policies]
            table[label] = ["Inherited" if value is None else str(value) for value in selected]
    return table


def render_prediction(report, key_prefix="prediction"):
    best = report.best
    if best:
        st.subheader(_candidate_label(best))
        st.caption(f"{best.provenance} · {best.nodes} node(s) · {best.output_distribution} output")
        a, b, c, d = st.columns(4)
        a.metric("Predicted time", _number(best.predicted_s, "s"))
        b.metric("Predicted throughput", _number(best.predicted_gflops, "GFLOP/s"))
        c.metric("Predicted GPU cost", _number(best.predicted_gpu_seconds, "GPU-s"))
        d.metric("Estimated GPU energy", _number(best.predicted_gpu_energy_j, "J"))
        st.write(report.selection_explanation)
        if best.deadline_forecast_s is not None:
            st.caption(f"Deadline accepted using the {report.request.deadline_policy} forecast "
                       f"of {_number(best.deadline_forecast_s, 's')}.")
        evidence = best.memory_preflight_estimate
        if evidence["decision"] == "not_evaluated":
            st.write("Memory preflight is off.")
        else:
            st.write(f"Memory · {evidence['memory_capacity_class']} / {evidence['decision'].upper()} · "
                     f"{_number(best.estimated_peak_memory_gib, 'GiB peak/GPU')}")
        if best.prediction_interval_s:
            interval = best.prediction_interval_s
            st.caption(f"Empirical prediction interval · {_number(interval['lower'], 's')} to "
                       f"{_number(interval['upper'], 's')}")
        else:
            st.caption("Prediction interval unavailable for this calibration and target.")
        st.caption(f"Calibration source · {_source_label(best.calibration_file)} · "
                   f"{best.calibration_provenance} · {best.calibration_signature_id}")
        st.subheader("Candidate ranking")
        if report.mixed_input_placements or report.mixed_output_placements or report.mixed_memory_contracts:
            st.caption("The global ranking spans different input, output, or memory contracts. "
                       "A performance ranking alone cannot establish semantic equivalence.")
        table = _candidate_table(report.ranking)
        st.dataframe(table, hide_index=True)
        compared = st.multiselect("Compare ranked candidates", table["Rank"].tolist(),
                                  format_func=lambda index: _candidate_label(report.ranking[index - 1]),
                                  key=f"{key_prefix}_compare")
        if compared:
            st.dataframe(table[table["Rank"].isin(compared)], hide_index=True)
    else:
        st.warning(report.failure_reason or "No eligible calibrated candidate.")
    if report.rejections or report.rejected_models:
        with st.expander("Excluded candidates and calibration files"):
            if report.rejections:
                st.dataframe(pd.DataFrame([row.model_dump(exclude={"memory_preflight_estimate"})
                                           for row in report.rejections]), hide_index=True)
            if report.rejected_models:
                st.json(report.rejected_models)
    if report.search_space:
        with st.expander("Search-space counts and timings"):
            st.json(report.search_space)
    with st.expander("Equivalent MGXBench CLI"):
        st.caption("Archived prediction")
        st.code(report.cli, language="bash")
        if best:
            st.caption("Selected benchmark configuration. Use a matching HPC allocation and launcher arguments.")
            st.code(measurement_command(report), language="bash")
    st.download_button("Download forecast JSON", report.model_dump_json(indent=2), "mgxbench-prediction.json",
                       "application/json", key=f"{key_prefix}_export")


def render_predictive_autotuning(platform, *, save=None, prepare_job=None):
    st.title("Predictive Autotuning")
    render_ucx_campaigns(platform)
    if not calibrations(platform):
        st.info("No bundled calibration for this platform. Provide matching archives or run "
                "`python -m autotuning.predictive calibrate --help` on the target HPC system.")
    request = prediction_form(platform)
    if request is not None:
        with st.spinner("Screening and ranking the calibrated search space…"):
            st.session_state["studio_prediction"] = predict(request)
        st.rerun()
    report = st.session_state.get("studio_prediction")
    if report is None or report.platform != platform.lower():
        return
    render_prediction(report)
    prediction_actions(report, save=save, prepare_job=prepare_job)


def render_ucx_campaigns(platform):
    if platform != "sdumont":
        return
    rows = []
    for path in sorted((ROOT / "experiments" / "SDUMONT-V100" / "ucx").glob("job-*/summary.json")):
        report = json.loads(path.read_bytes())
        manifest = json.loads(path.with_name("manifest.json").read_bytes())
        for case in report.get("cases", []):
            if case.get("status") != "PASS":
                continue
            policy = case["best"]["ucx"]
            rows.append({
                "Job": manifest["job_id"], "Decomposition": manifest["settings"].get("decomposition", "1d").upper(),
                "GPUs": manifest["ranks"], "N": case["size"], "Strategy": case["library"],
                "Transport": policy["tls"] or "Inherited", "Rail limit": policy["rndv_rails"] or "Inherited",
                "Protocol": policy["protocol"] or "Inherited", "Predicted (s)": case["predicted_s"],
                "Measured (s)": case["selected_measured_s"], "Baseline (s)": case["baseline_measured_s"],
                "Time saved (%)": case["time_saved_vs_baseline_percent"], "Policies": case["comparison_candidates"],
            })
    if rows:
        st.subheader("Measured UCX campaigns")
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def prediction_actions(report, *, save=None, prepare_job=None):
    if not report.best or (save is None and prepare_job is None):
        return
    left, right = st.columns(2)
    if save is not None and left.button("Save configuration"):
        try:
            st.success(f"Saved experiment {save(report)}.")
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    if prepare_job is not None and right.button("Review SLURM job", type="primary"):
        prepare_job(report)


def _memory_screen(ranks, nodes, dims, selected, options):
    examined = []
    requested_size = dims[0]
    for decomposition in ("1d", "2d"):
        for strategy in selected:
            for size in dims:
                try:
                    result = estimate_capacity(size, ranks, nodes, decomposition, strategy,
                                               include_ranks=size == requested_size, **options)
                except (ValueError, ArithmeticError) as exc:
                    examined.append({
                        "Domain": decomposition, "Strategy": strategy, "N": size,
                        "Feasibility": "UNAVAILABLE", "Reason": str(exc), "Provenance": "UNAVAILABLE",
                    })
                else:
                    examined.append({"Domain": decomposition, "Strategy": strategy, "N": size,
                                     **flatten_capacity(result),
                                     "footprint": result["memory_preflight_estimate"].get("rank_reports")})
    return examined


def _rank_allocation_charts(result, key):
    rows = result.get("footprint")
    if not rows:
        return
    fields = {
        "matrix_a_bytes": "Matrix A", "matrix_b_bytes": "Matrix B", "matrix_c_bytes": "Matrix C",
        "buffer_bytes": "Communication buffers", "application_workspace_bytes": "Application workspace",
        "symmetric_heap_bytes": "Configured symmetric heap", "runtime_bytes": "Runtime overhead",
        "estimated_peak_memory_bytes": "Peak GPU estimate", "pinned_bytes": "Pinned host memory",
        "host_initialization_bytes": "Host initialization", "host_validation_bytes": "Host validation",
    }
    table = pd.DataFrame(rows).rename(columns={"rank": "Rank", **fields})
    for field in fields.values():
        table[field] = pd.to_numeric(table[field], errors="coerce") / 1024**3
    present = [field for field in fields.values() if table[field].notna().any()]
    melted = table.melt(id_vars="Rank", value_vars=present, value_name="GiB", var_name="Component").dropna()
    chart = px.bar(melted, x="Rank", y="GiB", color="Component", barmode="group",
                   title="Per-rank allocation components · estimated")
    st.plotly_chart(chart, key=f"{key}_components")
    st.dataframe(table[["Rank", *fields.values()]], hide_index=True)
    modeled_replication = {
        name: sum(row[field] for row in rows) / (8 * result["N"]**2)
        for field, name in list(fields.items())[:3]
    }
    st.caption("Modeled matrix storage across ranks, in full-matrix equivalents: "
               + " · ".join(f"{name} {value:.3g}×" for name, value in modeled_replication.items()))
    st.caption("Components may overlap or use different memory pools. Missing components are unavailable.")


def _render_measured_memory(platform):
    try:
        peaks, preflight = load_memory_campaigns(ROOT / "experiments", platform)
    except (ValueError, OSError, KeyError) as exc:
        st.error(f"Could not load measured memory evidence. {exc}")
        return
    if peaks:
        st.subheader("Sampled GPU and host memory")
        samples = pd.DataFrame(peaks)
        amount = "Peak sampled GPU used (GiB)"
        per_launch = samples.groupby(["SLURM job", "Case", "Memory", "N", "GPUs", "Strategy"],
                                     as_index=False)[amount].max()
        st.caption("Each point is the largest sampled device-wide framebuffer use among the ranks of one launch. "
                   "Host RSS is the maximum of each individual rank process.")
        st.plotly_chart(px.box(per_launch, x="Memory", y=amount, color="Memory", points="all",
                              hover_data=["SLURM job", "N", "GPUs", "Strategy"]))
        with st.expander("Per-rank memory samples"):
            st.dataframe(samples, hide_index=True)
    if preflight:
        st.subheader("Runtime memory preflight")
        candidates = pd.DataFrame(preflight)
        st.caption("Capacity fields are observed on the allocation. Peak memory and feasibility use the runtime model.")
        st.dataframe(candidates.loc[candidates["Scope"].eq("global")], hide_index=True)
        with st.expander("Per-rank preflight probes"):
            st.dataframe(candidates.loc[candidates["Scope"].eq("rank")], hide_index=True)


def render_memory_capacity(platform, *, initial_size=4096, initial_memory="explicit", key_prefix="memory"):
    st.title("Memory Capacity")
    _render_measured_memory(platform)
    models = calibrations(platform)
    source_choices = {str(record["file"]): record["signature"] for record in models}
    with st.form(f"{key_prefix}_{platform}_{initial_size}_{initial_memory}"):
        a, b, c = st.columns(3)
        dimension = a.number_input("Matrix dimension N", min_value=1, max_value=max(10_000_000, initial_size),
                                   value=initial_size)
        ranks = b.number_input("GPUs / ranks", min_value=1, max_value=8192, value=4)
        nodes = c.number_input("Nodes", min_value=1, max_value=8192, value=1)
        a, b, c = st.columns(3)
        memory_modes = ("explicit", "managed", "unified")
        memory = a.selectbox("Memory mode", memory_modes, index=memory_modes.index(initial_memory))
        compute = b.selectbox("Compute backend", ("cuda", "cublas"))
        panel = c.number_input("SUMMA panel width", min_value=1, value=256)
        selected = st.multiselect("Communication strategies", LIBRARIES, default=["MMM", "NNN", "SSS"])
        source = st.selectbox(
            "Archived HBM and runtime configuration", [None, *source_choices],
            format_func=lambda path: _source_label(path) if path else "Enter optional HBM capacity",
        )
        a, b, c = st.columns(3)
        hbm = a.number_input("HBM per GPU override (MiB)", min_value=1, value=None)
        host = b.number_input("Host budget per node (MiB)", min_value=1, value=None)
        gpus_per_node = c.number_input("GPUs per node", min_value=1, value=None)
        a, b, c = st.columns(3)
        grid_rows = a.number_input("Process grid rows", min_value=1, value=None)
        grid_cols = b.number_input("Process grid columns", min_value=1, value=None)
        margin = c.number_input("HBM safety margin (%)", min_value=0.0, max_value=99.99, value=10.0)
        dimensions = st.text_input("Additional matrix dimensions for comparison",
                                   help="Comma-separated N values. Each must match the process geometry.")
        ceiling = st.number_input("Capacity search ceiling N", min_value=1, max_value=10_000_000, value=131072)
        oversubscription = st.checkbox("Allow managed-memory oversubscription")
        submit = st.form_submit_button("Estimate memory", type="primary")
    session_key = f"studio_{key_prefix}_result_{platform}_{initial_size}_{initial_memory}"
    if submit:
        st.session_state.pop(session_key, None)
        try:
            if (grid_rows is None) != (grid_cols is None):
                raise ValueError("Supply both grid dimensions.")
            if nodes > ranks:
                raise ValueError("Node count cannot exceed GPU count for one rank per GPU.")
            if not selected:
                raise ValueError("Select at least one communication strategy.")
            extra = _ints(dimensions)
            if len(extra) > 25 or any(value <= 0 or value > 10_000_000 for value in extra):
                raise ValueError("Enter at most 25 positive dimensions up to 10,000,000.")
            grid = (grid_rows, grid_cols) if grid_rows else None
            dimension_multiple(ranks, "2d", grid)
            archived = source_choices.get(source, {})
            options = dict(memory=memory, compute=compute, grid=grid, panel=panel, hbm_mib=hbm,
                           host_mib=host, gpus_per_node=gpus_per_node, allocation=archived,
                           margin=margin, allow_oversubscription=oversubscription)
            dims = list(dict.fromkeys([dimension, *extra]))
            examined = _memory_screen(ranks, nodes, dims, selected, options)
            max_dimensions = []
            if hbm or archived.get("memory_mib"):
                max_dimensions = [{
                    "Domain": domain, "Strategy": strategy,
                    "N within profile HBM bound": profile_capacity_limit(
                        ceiling, ranks, nodes, domain, strategy, **options),
                    "Search ceiling N": ceiling, "Provenance": "PREDICTED",
                } for domain in ("1d", "2d") for strategy in selected]
            st.session_state[session_key] = examined, max_dimensions, dimension, source, hbm, ranks
        except (ValueError, ArithmeticError) as exc:
            st.error(str(exc))
    saved = st.session_state.get(session_key)
    with st.expander("Archived runtime preflight"):
        uploaded = st.file_uploader("Native memory-report.json", type="json", key=f"{key_prefix}_runtime_report")
        if uploaded:
            try:
                rows = runtime_memory_report(uploaded.getvalue(), uploaded.name)
            except ValueError as exc:
                st.error(str(exc))
            else:
                if rows:
                    st.dataframe(pd.DataFrame(rows), hide_index=True)
                else:
                    st.info("This report contains no runtime preflight probes.")
    if not saved:
        return
    examined, max_dimensions, chosen_dimension, source, hbm, ranks = saved
    st.caption("PREDICTED · HBM capacity is a configured upper bound. Runtime evidence is required "
               "to establish available memory and actual execution feasibility.")
    st.caption(f"Allocation evidence · {_source_label(source) if source else 'Dashboard inputs'}"
               + (f" · HBM override {hbm:,} MiB per GPU" if hbm else ""))
    table = pd.DataFrame([{key: value for key, value in result.items() if key != "footprint"}
                          for result in examined])
    st.dataframe(table, hide_index=True)
    if "Peak per GPU (GiB)" in table:
        viz = table.dropna(subset=["Peak per GPU (GiB)"]).sort_values("N")
        if not viz.empty:
            figure = px.line(viz, x="N", y="Peak per GPU (GiB)", color="Strategy",
                             color_discrete_map=STRATEGY_COLORS, line_dash="Domain", markers=True)
            st.plotly_chart(figure)
    heatmap = table.assign(Configuration=table["Domain"] + " / " + table["Strategy"])
    state = heatmap.pivot(index="Configuration", columns="N", values="Feasibility").sort_index(axis=1)
    codes = state.apply(lambda column: column.map({"INFEASIBLE": 0, "UNAVAILABLE": 1, "UNKNOWN": 2}))
    chart = go.Figure(go.Heatmap(
        x=list(map(str, codes.columns)), y=codes.index, z=codes.to_numpy(),
        text=state.to_numpy(), texttemplate="%{text}", zmin=0, zmax=2,
        colorscale=[[0.0, "#b91c1c"], [0.25, "#b91c1c"], [0.25, "#475569"],
                    [0.75, "#475569"], [0.75, "#a16207"], [1.0, "#a16207"]],
        showscale=False, hovertemplate="N %{x}<br>%{y}<br>%{text}<extra></extra>",
    ))
    chart.update_layout(title="Offline capacity classification", xaxis_title="Matrix dimension N")
    st.plotly_chart(chart)
    if max_dimensions:
        st.subheader("Largest dimensions within configured HBM bounds")
        st.dataframe(pd.DataFrame(max_dimensions), hide_index=True)
        upper = next((row["HBM upper bound (GiB)"] for row in examined if row.get("HBM upper bound (GiB)")), None)
        if upper:
            st.caption(f"Configured aggregate HBM upper bound · {_number(ranks * upper, 'GiB')}")
    else:
        st.caption("Largest dimension within capacity is unavailable without an HBM profile or explicit capacity.")
    available = [result for result in examined if result["N"] == chosen_dimension and result.get("footprint")]
    if available:
        selected = st.selectbox("Inspect rank allocations", range(len(available)),
                                format_func=lambda i: f"{available[i]['Domain']} / {available[i]['Strategy']}")
        _rank_allocation_charts(available[selected], "memory")


def _process_grid(candidate):
    rows, cols = candidate.grid_rows, candidate.grid_cols
    if not rows or not cols or rows * cols > 512:
        return
    grid_x, grid_y = [], []
    for row in range(rows):
        grid_x.extend([0, cols - 1, None])
        grid_y.extend([row, row, None])
    for column in range(cols):
        grid_x.extend([column, column, None])
        grid_y.extend([0, rows - 1, None])
    figure = go.Figure(go.Scatter(
        x=grid_x, y=grid_y, mode="lines", line={"color": "#64748b"}, hoverinfo="skip", showlegend=False,
    ))
    figure.add_scatter(
        x=[rank % cols for rank in range(rows * cols)],
        y=[rank // cols for rank in range(rows * cols)], text=[f"Rank {rank}" for rank in range(rows * cols)],
        mode="markers+text", textposition="top center", marker={"size": 14, "color": "#38bdf8"}, showlegend=False,
    )
    figure.update_layout(title=f"Logical {rows} × {cols} SUMMA process grid", height=300)
    figure.update_xaxes(showticklabels=False, showgrid=False, zeroline=False, range=[-0.5, cols - 0.5])
    figure.update_yaxes(showticklabels=False, showgrid=False, zeroline=False, range=[rows - 0.5, -0.65])
    st.plotly_chart(figure)
    st.caption("Lines represent logical row and column communicators. Rank-to-device connections require placement data.")


def _allocation_diagram(candidate, signature):
    nodes, ranks = candidate.nodes, candidate.ranks
    if max(nodes, ranks) > 64:
        st.caption(f"Calibrated allocation · {nodes} node(s), {ranks} GPU rank(s)")
        return
    labels = [f"Node slot {i + 1}" for i in range(nodes)] + [f"GPU rank {i}" for i in range(ranks)]
    figure = go.Figure(go.Scatter(
        x=[i % 8 for i in range(nodes)] + [i % 8 for i in range(ranks)],
        y=[-(i // 8) for i in range(nodes)] + [-2 - ((nodes - 1) // 8) - (i // 8) for i in range(ranks)],
        text=labels, mode="markers+text", textposition="top center",
        marker={"size": 12, "color": ["#a78bfa"] * nodes + ["#38bdf8"] * ranks},
    ))
    figure.update_layout(title="Archived allocation inventory", height=330)
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)
    st.plotly_chart(figure)
    st.caption("Node and GPU-rank counts come from the archived calibration. Specific node-to-GPU placement is unavailable.")
    if signature.get("rank_placement") or signature.get("cuda_visible_devices"):
        st.json({"rank_placement": signature.get("rank_placement"),
                 "CUDA_VISIBLE_DEVICES": signature.get("cuda_visible_devices")})


def _topology_comparison(report, path):
    request = report.request.model_dump()
    request.update(topology_metrics=path, objective="time", pareto_policy="fastest", deadline=None,
                   deadline_policy="point")
    conventional = predict(PredictionRequest(**dict(request, prediction_model="extrapolation")))
    aware = predict(PredictionRequest(**dict(request, prediction_model="topology")))
    if not aware.ranking:
        return None, aware.failure_reason
    lookup = {
        (row.calibration_file, row.library, row.grid_rows, row.grid_cols, row.summa_bk): row
        for row in conventional.ranking
    }
    comparison = []
    for row in aware.ranking:
        other = lookup.get((row.calibration_file, row.library, row.grid_rows, row.grid_cols, row.summa_bk))
        if other:
            comparison.append({
                "Configuration": _candidate_label(row),
                "Conventional time (s)": other.predicted_s,
                "Topology-aware time (s)": row.predicted_s,
                "Modeled collective time (s)": communication_time(
                    report.request.size, row.ranks, row.decomposition, row.model_dump(), row.topology_metrics),
                "Provenance": row.provenance,
                "Calibration": _source_label(row.calibration_file),
            })
    return comparison, None


def _topology_evidence(metrics):
    groups = list(metrics.items())
    groups.extend((f'Hardware profile {index} ({profile["decomposition"]})', profile['backends'])
                  for index, profile in enumerate(getattr(metrics, 'hardware_profiles', ()), 1))
    return [{"Signature": signature, "Strategy": strategy, "Path": axis,
             "Grid": f"{geometry['grid_rows']} × {geometry['grid_cols']}" if geometry else None,
             "Latency (µs)": coefficient["latency_us"], "Bandwidth (GB/s)": coefficient["bandwidth_gb_s"],
             "Source": coefficient["source"], "Provenance": "MEASURED"}
            for signature, strategies in groups
            for strategy, evidence in strategies.items()
            for geometry in [evidence.get("summa_sequential")]
            for axis, coefficient in ([("Collective", evidence)] if geometry is None else
                                      [(axis, geometry[axis]) for axis in ("row", "column") if axis in geometry])]


def render_topology(platform, report=None):
    st.title("Topology-Aware Analysis")
    local_metrics = {}
    evidence = []
    try:
        for directory, allocation in site_allocations(ROOT / "experiments", "topology", platform):
            path = directory / "metrics.json"
            metrics = load_topology_metrics(path)
            local_metrics.update(dict.fromkeys(metrics, path))
            evidence.extend(dict(row, **{"SLURM job": allocation["job_id"], "GPUs": allocation["ranks"],
                                        "Nodes": allocation["nodes"]}) for row in _topology_evidence(metrics))
    except (OSError, ValueError, KeyError) as exc:
        st.error(f"Could not load measured topology. {exc}")
    if evidence:
        st.subheader("Measured SUMMA communicator topology")
        st.caption("MMM uses host buffers and CCC uses CUDA device buffers. Latency and effective bandwidth "
                   "are fitted from the measured MPI broadcasts for each communicator axis.")
        st.dataframe(pd.DataFrame(evidence), hide_index=True)
    if not report or not report.best:
        st.info("Rank calibrated candidates to inspect an allocation and compare topology-aware predictions.")
        models = calibrations(platform)
        if models:
            st.dataframe(pd.DataFrame([{
                "Calibration": _source_label(item["file"]),
                "GPUs": item["ranks"], "Nodes": item["nodes"],
                "GPUs per node": item["signature"].get("gpus_per_node"),
                "Topology fingerprint": item["signature"].get("local_topology_sha256"),
            } for item in models]), hide_index=True)
        return
    index = st.selectbox("Candidate", range(len(report.ranking)),
                         format_func=lambda i: _candidate_label(report.ranking[i]))
    row = report.ranking[index]
    signature = report.calibration_provenance.get(row.calibration_file, {}).get("signature") or {}
    st.caption(f"Archived allocation evidence · {_source_label(row.calibration_file)}")
    _allocation_diagram(row, signature)
    _process_grid(row)
    if signature.get("local_topology_sha256"):
        st.code(signature["local_topology_sha256"])
        st.caption("Topology fingerprint (SHA-256)")
    default_metrics = local_metrics.get(row.calibration_signature_id)
    with st.form("topology_comparison"):
        path = st.text_input("Measured topology metrics JSON path",
                             value=report.request.topology_metrics or str(default_metrics or ""))
        compare = st.form_submit_button("Compare prediction models")
    if not compare:
        if row.topology_metrics:
            st.json(row.topology_metrics)
        else:
            st.caption("Measured link coefficients are unavailable for this forecast.")
        return
    if not path.strip() and row.ranks > 1:
        st.warning("Multi-GPU topology regression requires measured communication coefficients tied to calibration.")
        return
    try:
        if path.strip():
            metrics = load_topology_metrics(ROOT / Path(path).expanduser())
            measured = _topology_evidence(metrics)
            st.dataframe(pd.DataFrame(measured), hide_index=True)
        comparison, failure = _topology_comparison(report, path.strip() or None)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        st.error(str(exc))
        return
    if comparison:
        st.dataframe(pd.DataFrame(comparison), hide_index=True)
    else:
        st.info(failure or "No candidate produced both comparable forecasts.")


def _telemetry_results():
    data = st.file_uploader(
        "Measured GPU telemetry summary.json", type="json", key="energy_telemetry",
        help="Output of configuration/sample_gpu_telemetry.py. It is displayed with its original time window.",
    )
    if data is not None:
        try:
            rows = telemetry_summary(data.getvalue(), data.name)
        except ValueError as exc:
            st.error(str(exc))
            return
        st.dataframe(pd.DataFrame(rows), hide_index=True)


def _measured_energy_charts(points):
    time = "Time per multiplication (s)"
    energy = "GPU energy per multiplication (kJ)"
    consumption = "GPU consumption per multiplication (GPU-s)"
    points = points.assign(**{
        energy: points["GPU energy per multiplication (J)"] / 1000,
        consumption: points["GPUs"] * points[time],
    })
    dimensions = ["Strategy", "Memory", "Decomposition", "Compute backend", "Warmups", "Timed iterations"]
    series = [dimension for dimension in dimensions if dimension == "Strategy" or points[dimension].nunique() > 1]
    bars = go.Figure()
    for config, group in points.groupby(series, sort=True):
        name = " · ".join(map(str, config))
        color = STRATEGY_COLORS.get(group["Strategy"].iloc[0], "#64748b")
        group = group.sort_values("GPUs")
        gpu_labels = group["GPUs"].astype(str)
        for metric, axis, pattern in ((time, "y", ""), (energy, "y2", "/")):
            bars.add_bar(
                x=gpu_labels, y=group[metric], yaxis=axis, name=name,
                legendgroup=name, showlegend=axis == "y", offsetgroup=f"{name}-{axis}",
                marker={"color": color, "pattern": {"shape": pattern}},
                hovertemplate=f"GPUs %{{x}}<br>{metric} %{{y:.4g}}<extra>%{{fullData.name}}</extra>",
            )
    bars.update_layout(
        barmode="group",
        xaxis={"title": "Number of GPUs", "type": "category", "categoryorder": "array",
               "categoryarray": sorted(points["GPUs"].astype(str).unique(), key=int)},
        yaxis={"title": time, "rangemode": "tozero"},
        yaxis2={"title": energy, "rangemode": "tozero", "overlaying": "y", "side": "right", "showgrid": False},
        legend={"orientation": "h", "y": 1.1},
    )
    ranked = ranked_candidates([
        {"predicted_s": seconds, "predicted_gpu_seconds": cost, "calibration_file": "", "index": index}
        for index, (seconds, cost) in enumerate(zip(points[time], points[consumption]))
    ], "pareto")
    optimal = points.iloc[[row["index"] for row in ranked if row["pareto_optimal"]]].sort_values(consumption)
    dominated = points.iloc[[row["index"] for row in ranked if not row["pareto_optimal"]]]
    green = "#16a34a"
    frontier = go.Figure()
    hover_columns = ["GPUs", "Strategy", "Decomposition", "Memory", "Compute backend", "Launches"]
    hover = ("%{customdata[0]} GPUs · %{customdata[1]}<br>"
             "%{customdata[2]} · %{customdata[3]} · %{customdata[4]}<br>"
             "Time %{y:.4g} s<br>Consumption %{x:.4g} GPU-s<br>Launches %{customdata[5]}"
             "<extra>%{fullData.name}</extra>")
    if not dominated.empty:
        frontier.add_scatter(
            x=dominated[consumption], y=dominated[time], name="Dominated", mode="markers",
            marker={"color": "#94a3b8", "size": 10}, customdata=dominated[hover_columns],
            hovertemplate=hover, legendrank=2,
        )
    frontier.add_scatter(
        x=optimal[consumption], y=optimal[time], name="Pareto-optimal", mode="lines+markers+text",
        line={"color": green, "dash": "dash", "width": 3},
        marker={"color": green, "size": 15, "line": {"color": "#ffffff", "width": 2}},
        text=[f"{gpus} {'GPU' if gpus == 1 else 'GPUs'} · {strategy}"
              for gpus, strategy in zip(optimal["GPUs"], optimal["Strategy"])],
        textposition=["top center" if i % 2 == 0 else "bottom center" for i in range(len(optimal))],
        textfont={"color": green, "size": 14}, cliponaxis=False,
        customdata=optimal[hover_columns], hovertemplate=hover, legendrank=1,
    )
    frontier.update_layout(
        xaxis_title="Resource consumption (GPU-s)",
        yaxis={"title": time, "rangemode": "tozero"},
        legend={"orientation": "h", "xanchor": "right", "x": 1, "y": 1.12},
    )
    frontier.add_annotation(
        x=0, y=-0.15, xref="paper", yref="paper", xanchor="left", showarrow=False,
        text="← Minimize", font={"color": green},
    )
    return bars, frontier


def _render_measured_energy(platform, size):
    try:
        campaigns = load_energy_campaigns(ROOT / "experiments", platform)
    except (ValueError, OSError) as exc:
        st.error(f"Could not load measured GPU energy. {exc}")
        return False
    if not campaigns:
        return False

    st.subheader("Measured GPU energy and Pareto frontier")
    if len(campaigns) > 1:
        selected = st.selectbox("Telemetry allocation", range(len(campaigns)),
                                format_func=lambda index: str(campaigns[index][0]["job_id"]))
    else:
        selected = 0
    allocation, rows = campaigns[selected]
    sizes = sorted({row["Matrix dimension"] for row in rows if row["Matrix dimension"] is not None})
    if size is None and sizes:
        size = st.selectbox("Measured matrix dimension", sizes) if len(sizes) > 1 else sizes[0]
    if size not in sizes:
        options = ", ".join(f"{dimension:,}" for dimension in sizes)
        st.info(f"Select a measured matrix dimension. Available sizes are {options}." if options
                else "No matrix dimension was recorded for this allocation.")
        return True

    st.caption(f"SLURM job {allocation['job_id']} · {allocation['gpu_model']} · N = {size:,}. "
               "Values use medians across validated launches. Energy covers the active GPUs during the benchmark timing window.")
    results = measured_pareto(rows, size)
    if results:
        points = pd.DataFrame(results)
        cohorts = points["Comparison cohort"].unique()
        if len(cohorts) > 1:
            selected_cohort = st.selectbox("Comparable energy configuration", list(cohorts))
            points = points.loc[points["Comparison cohort"] == selected_cohort].reset_index(drop=True)
        bars, frontier = _measured_energy_charts(points)
        st.plotly_chart(bars, key="measured_energy_bars")
        st.caption("Solid bars show time. Striped bars show energy.")
        st.plotly_chart(frontier, key="measured_gpu_consumption")
        st.dataframe(points, hide_index=True)
    else:
        st.info("No validated timing-window samples are available for a measured Pareto frontier.")
    with st.expander("Telemetry launches"):
        st.dataframe(pd.DataFrame([row for row in rows if row["Matrix dimension"] in {size, None}]), hide_index=True)
    return True


def render_energy_pareto(report=None, *, platform=None, size=None):
    st.title("Energy and Pareto Optimization")
    measured = _render_measured_energy(platform, size)
    if not report or not report.best:
        if not measured:
            st.info("Rank calibrated candidates to visualize resource, energy and timing trade-offs.")
        _telemetry_results()
        return
    rows = report.ranking
    energies = [row for row in rows if row.predicted_gpu_energy_j is not None]
    fastest = min(rows, key=lambda row: row.predicted_s)
    least_resource = min(rows, key=lambda row: row.predicted_gpu_seconds)
    least_energy = min(energies, key=lambda row: row.predicted_gpu_energy_j, default=None)
    a, b, c = st.columns(3)
    a.metric("Minimum predicted time", _number(fastest.predicted_s, "s"))
    a.caption(_candidate_label(fastest))
    b.metric("Minimum GPU cost", _number(least_resource.predicted_gpu_seconds, "GPU-s"))
    b.caption(_candidate_label(least_resource))
    c.metric("Minimum estimated energy",
             _number(least_energy.predicted_gpu_energy_j if least_energy else None, "J"))
    if least_energy:
        c.caption(_candidate_label(least_energy))
    if report.request.objective == "pareto" and report.request.pareto_policy == "balanced":
        st.caption(f"Balanced recommendation · {_candidate_label(report.best)}")
    if energies and all(row.energy_source == "cli:--gpu-power-w" for row in energies):
        st.caption("With the same assumed power for each GPU, estimated energy is proportional to GPU-seconds.")
    plane_options = {
        "Time vs. GPU-seconds": ("predicted_s", "predicted_gpu_seconds", "Predicted time (s)", "GPU-seconds"),
        "Time vs. Energy": ("predicted_s", "predicted_gpu_energy_j", "Predicted time (s)", "Estimated GPU energy (J)"),
        "Energy vs. GPU-seconds": ("predicted_gpu_energy_j", "predicted_gpu_seconds",
                                  "Estimated GPU energy (J)", "GPU-seconds"),
        "Time vs. Memory": ("predicted_s", "estimated_peak_memory_gib", "Predicted time (s)", "Peak memory per GPU (GiB)"),
    }
    plane = st.selectbox("Pareto axes", list(plane_options), key="energy_pareto_axes")
    x_metric, y_metric, x_title, y_title = plane_options[plane]
    points = pareto_points(rows, x_metric, y_metric)
    if points:
        plot = pd.DataFrame([{
            x_title: point["predicted_s"],
            y_title: point["predicted_gpu_seconds"],
            "Strategy": point["candidate"].library,
            "Status": "Pareto-optimal" if point["pareto_optimal"] else "Dominated",
            "Candidate": _candidate_label(point["candidate"]),
            "Provenance": point["candidate"].provenance,
            "Calibration": _source_label(point["candidate"].calibration_file),
        } for point in points])
        plot["Marker"] = plot["Status"] + " · " + plot["Provenance"]
        fig = px.scatter(plot, x=x_title, y=y_title, color="Strategy", symbol="Marker",
                         color_discrete_map=STRATEGY_COLORS,
                         hover_data=["Candidate", "Provenance", "Calibration"])
        frontier = plot.loc[plot["Status"].eq("Pareto-optimal"), [x_title, y_title]].drop_duplicates()
        if len(frontier) > 1:
            fig.add_scatter(x=frontier[x_title], y=frontier[y_title], mode="lines", name="Pareto frontier",
                            line={"color": "#94a3b8", "dash": "dot"}, hoverinfo="skip")
        st.plotly_chart(fig)
        st.dataframe(plot.drop(columns="Marker"), hide_index=True)
    else:
        st.info("This comparison requires GPU power evidence for at least one ranked candidate.")
    if report.request.deadline is not None:
        st.caption(f"Ranked configurations satisfied the {report.request.deadline:g} s deadline "
                   f"under the {report.request.deadline_policy} policy. See exclusions in Predictive Autotuning.")
    st.dataframe(_candidate_table(rows), hide_index=True)
    _telemetry_results()


def render_validation(report=None):
    st.subheader("Independent prediction validation")
    if not report or not report.best:
        st.info("Run a calibrated prediction to inspect validation evidence.")
        return
    if report.best.calibration_provenance != "versioned":
        st.info("Independent validation is unavailable for this legacy calibration. It lacks signed environment "
                "and training allocation provenance.")
        return
    with st.form("independent_validation"):
        paths = st.text_area(
            "Independent benchmark.json paths",
            help="One report per line. Each must identify its disjoint allocation and the calibration signature in its environment metadata.",
        )
        submit = st.form_submit_button("Validate forecast")
    if submit:
        report.measured_validation = None
        try:
            report.measured_validation = validate_prediction(
                report, [ROOT / Path(path.strip()).expanduser() for path in paths.splitlines() if path.strip()],
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            st.error(str(exc))
    validation = report.measured_validation
    if validation:
        st.dataframe(pd.DataFrame([{"Metric": key, "Value": _number(value)}
                                   for key, value in validation["metrics"].items()]), hide_index=True)
        if validation["pairs"]:
            pairs = pd.DataFrame(validation["pairs"])
            figure = px.scatter(pairs, x="measured_s", y="predicted_s", color="strategy",
                                color_discrete_map=STRATEGY_COLORS, symbol="forecast_provenance",
                                labels={"measured_s": "Measured median (s)", "predicted_s": "Predicted median (s)"})
            st.plotly_chart(figure)
            st.dataframe(pairs.drop(columns="evidence"), hide_index=True)
            with st.expander("Measurement provenance"):
                st.json(validation["pairs"])
        if validation["rejected"]:
            with st.expander("Rejected measurement evidence"):
                st.json(validation["rejected"])
        st.caption("Top-k and regret compare measured execution times. Both require measurements for all "
                   "ranked candidates under common input, output, and memory contracts.")
