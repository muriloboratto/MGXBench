"""Application decision workflow using the existing Studio theme and routing."""

import hashlib
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from application_advisor.descriptor import (
    OBJECTIVES, PATTERNS, TEMPLATES, WORKLOADS, Descriptor, read_descriptor, template,
)
from application_advisor.engine import advise, calibration_advice, execution_forecast
from application_advisor.evidence import (
    coverage, feedback_records, platform_profiles, profile_features, review_reports, save_feedback,
)
from application_advisor.workloads import adapter_for, fingerprint
from dashboard.components.advisor_explorers import render_explorers
from dashboard.components.advisor_performance import OBJECTIVE_LABELS, analysis_rows, candidate_id, normalize
from dashboard.components.advisor_topology import topology_sources
from dashboard.services.prediction import ROOT, calibration_locations, measurement_command
from dashboard.services.results import site_allocations

KEY = "application_advisor"
SECTIONS = ("Application Advisor", "Workload Fingerprints", "HPC Knowledge Base", "Application Validation", "SCALE Demo")
SCENARIOS = ("Existing GEMM knowledge", "Resource sizing", "Memory-aware optimization",
             "Cross-platform optimization", "New scientific application", "Application validation",
             "Minimum execution time", "Resource efficiency", "Deadline optimization", "Topology comparison")
METRICS = {"seconds": "Execution time (s)", "gpu_seconds": "GPU-seconds", "energy_j": "Energy (J)",
           "efficiency_pct": "Parallel efficiency (%)", "memory_occupancy_pct": "Estimated HBM occupancy (%)",
           "memory_gib": "Peak GPU memory (GiB)"}


def _csv(text):
    return tuple(x.strip() for x in text.split(",") if x.strip())


def _ints(text):
    return tuple(int(x) for x in _csv(text))


def _put_descriptor(descriptor):
    st.session_state[f"{KEY}_descriptor"] = descriptor
    st.session_state.pop(f"{KEY}_run", None)
    st.session_state.pop(f"{KEY}_validation", None)
    st.session_state.pop(f"{KEY}_request_context", None)
    _reset_search_controls()


def _manual():
    with st.form(f"{KEY}_manual"):
        a, b, c = st.columns(3)
        name = a.text_input("Application name", "Scientific application")
        workload = b.selectbox("Workload class", tuple(WORKLOADS), format_func=WORKLOADS.__getitem__)
        precision = c.selectbox("Precision", ("fp64", "fp32", "fp16", "bf16"))
        adapter = st.selectbox("Execution contract", (None, "mgxbench_fp64_gemm", "distributed_3d_stencil"))
        dims = st.text_input("Dimensions, N or nx, ny, nz")
        a, b, c = st.columns(3)
        elements = a.number_input("Elements", min_value=1, value=None)
        steps = b.number_input("Iterations", min_value=1, value=1)
        flops = c.number_input("Estimated total FLOPs", min_value=1.0, value=None)
        a, b, c = st.columns(3)
        footprint = a.number_input("Memory footprint (B)", min_value=0, value=None)
        traffic = b.number_input("Memory traffic (B)", min_value=0, value=None)
        io = c.number_input("I/O volume (B)", min_value=0, value=None)
        a, b, c = st.columns(3)
        pattern = a.selectbox("Communication pattern", PATTERNS)
        volume = b.number_input("Communication volume (B)", min_value=0, value=None)
        frequency = c.selectbox("Communication frequency", (None, "every_time_step", "once"))
        a, b, c = st.columns(3)
        synchronizations = a.number_input("Synchronizations per step", min_value=0, value=None)
        halo = b.number_input("Halo width", min_value=1, value=None)
        fields = c.number_input("Number of fields", min_value=1, value=None)
        a, b = st.columns(2)
        flops_point = a.number_input("FLOPs per point and step", min_value=1.0, value=None)
        bytes_point = b.number_input("Bytes transferred per point and step", min_value=1.0, value=None)
        a, b, c = st.columns(3)
        decompositions = a.multiselect("Decompositions", ("1d", "2d", "3d"))
        memory = b.multiselect("Memory modes", ("explicit", "managed", "unified"), default=["explicit"])
        output = c.selectbox("Output placement", (None, "distributed", "replicated", "root"))
        a, b = st.columns(2)
        compute = a.text_input("Supported compute backends, comma separated")
        communication = b.text_input("Supported communication backends, comma separated")
        if not st.form_submit_button("Use manual descriptor"):
            return
    dimensions = _ints(dims)
    if len(dimensions) not in (0, 1, 3):
        raise ValueError("Supply one square matrix order or three grid dimensions.")
    fields_by_dimension = {0: (), 1: ("n",), 3: ("nx", "ny", "nz")}
    return Descriptor.model_validate({
        "schema_version": "1.0",
        "application": {"name": name, "workload_class": workload, "precision": precision, "adapter": adapter},
        "problem": {**dict(zip(fields_by_dimension[len(dimensions)], dimensions)), "elements": elements, "iterations": steps},
        "compute": {"total_flops": flops, "flops_per_grid_point": flops_point},
        "memory": {"footprint_bytes": footprint, "traffic_bytes": traffic, "number_of_fields": fields,
                   "bytes_per_point_per_step": bytes_point},
        "communication": {"pattern": pattern, "total_bytes": volume, "frequency": frequency,
                          "synchronizations_per_step": synchronizations, "halo_width": halo},
        "capabilities": {"decompositions": decompositions, "memory_modes": memory, "output_distribution": output,
                         "compute_backends": _csv(compute), "communication_backends": _csv(communication)},
        "io_bytes": io,
    })


def _definition():
    method = st.radio("Application definition", ("Template", "Manual", "Import JSON or YAML"),
                      horizontal=True, key=f"{KEY}_method")
    try:
        if method == "Template":
            name = st.selectbox("Application template", tuple(TEMPLATES))
            d = template(name)
            if adapter_for(d)[0] is None:
                st.caption("Characterization and calibration guidance available for this template.")
            if d.problem.n:
                n = st.number_input("Matrix dimension N", min_value=1, max_value=10_000_000, value=d.problem.n)
                d.problem.n = n
            if st.button("Use application template"):
                _put_descriptor(d)
        elif method == "Manual":
            d = _manual()
            if d is not None:
                _put_descriptor(d)
        else:
            upload = st.file_uploader("Application descriptor", type=["json", "yaml", "yml"], key=f"{KEY}_upload")
            if upload and st.button("Validate and use descriptor"):
                _put_descriptor(read_descriptor(upload.getvalue(), upload.name))
    except (ValueError, OSError) as exc:
        st.error(str(exc))
    return st.session_state.get(f"{KEY}_descriptor")


def _options(d, profiles, default_platform):
    keys = ["AUTO", *profiles]
    platform = st.selectbox("Advisor platform", keys, index=keys.index(default_platform),
                            format_func=lambda p: "AUTO — compare platforms" if p == "AUTO" else profiles[p].name)
    locations = calibration_locations(platform) if platform != "AUTO" else []
    calibration = st.selectbox("Calibration campaign", [None, *locations],
                               format_func=lambda p: Path(p).name if p else "Discover compatible campaigns")
    paths = list(topology_sources(platform))
    topology = st.selectbox("Measured topology", [None, *paths],
                            format_func=lambda p: Path(p).parent.name if p else "Choose when using the topology model")
    r, o = d.resources, d.optimization
    digest = hashlib.sha256(d.model_dump_json().encode()).hexdigest()[:12]
    with st.form(f"{KEY}_search_{digest}"):
        a, b, c = st.columns(3)
        ranks = a.text_input("GPU candidates", ", ".join(map(str, r.gpu_candidates)))
        nodes = b.text_input("Node candidates", ", ".join(map(str, r.node_candidates)))
        per_node = c.text_input("GPUs per node", ", ".join(map(str, r.gpus_per_node)))
        a, b, c = st.columns(3)
        objective = a.selectbox("Objective", OBJECTIVES, index=OBJECTIVES.index(o.objective))
        deadline = b.number_input("Deadline (s)", min_value=0.001, value=o.deadline_s)
        deadline_policy = c.selectbox("Deadline policy", ("point", "upper-bound"),
                                      index=int(o.deadline_policy == "upper-bound"))
        a, b, c = st.columns(3)
        models = ("extrapolation", "ml", "physical", "topology", "AUTO")
        method = a.selectbox("Prediction model", models, index=models.index(o.prediction_model))
        gpu_budget = b.number_input("Available HBM per GPU (MiB)", min_value=1, value=r.hbm_budget_mib)
        host_budget = c.number_input("Host budget per node (MiB)", min_value=1, value=r.host_budget_mib)
        a, b, c = st.columns(3)
        max_gpus = a.number_input("GPU limit", min_value=1, max_value=8192, value=r.max_gpus)
        max_nodes = b.number_input("Node limit", min_value=1, max_value=8192, value=r.max_nodes)
        power = c.number_input("Assumed power per GPU (W)", min_value=0.01, value=o.assumed_gpu_power_w)
        margin = st.slider("Memory safety margin (%)", 0.0, 99.0, min(99.0, 100.0 * r.memory_margin))
        conditional = st.checkbox("Allow a conditional recommendation when runtime memory is unknown",
                                  value=r.allow_unknown_memory)
        if not st.form_submit_button("Analyze application", type="primary"):
            return
    data = d.model_dump()
    data["resources"].update(gpu_candidates=_ints(ranks), node_candidates=_ints(nodes), gpus_per_node=_ints(per_node),
                             max_gpus=max_gpus, max_nodes=max_nodes, hbm_budget_mib=gpu_budget,
                             host_budget_mib=host_budget, memory_margin=margin/100, allow_unknown_memory=conditional)
    data["optimization"].update(objective=objective, deadline_s=deadline, deadline_policy=deadline_policy,
                                prediction_model=method, assumed_gpu_power_w=power)
    return Descriptor.model_validate(data), platform, calibration, topology


def _fingerprint(d, *, allow_import=False):
    fp = fingerprint(d)
    if allow_import:
        source = st.file_uploader("Profile or benchmark context", type=["csv", "json"], key=f"{KEY}_profile")
        if source is not None:
            synthetic = st.checkbox("Profile contains synthetic values", key=f"{KEY}_profile_synthetic")
            try:
                fp.features.update(profile_features(source.getvalue(), source.name, synthetic=synthetic))
            except (ValueError, OSError, KeyError) as exc:
                st.error(str(exc))
    st.caption(f"{fp.workload_class} · Bottleneck evidence {fp.bottleneck}")
    simple = [{"Feature": key, "Value": (str(value.value) if value.value is not None else None),
               "Provenance": value.provenance, "Source": value.source, "Assumptions": value.assumptions}
              for key, value in fp.features.items()]
    st.dataframe(simple, hide_index=True)
    st.download_button("Export fingerprint JSON", fp.model_dump_json(indent=2),
                       "mgxbench-workload-fingerprint.json", "application/json", key=f"{KEY}_export_fp")


def _plans(plan):
    if plan:
        st.subheader("Calibration Advisor")
        st.dataframe([{key: value for key, value in row.items() if key != "proposed_command"}
                      for row in plan], hide_index=True)
        for row in plan:
            if row.get("proposed_command"):
                with st.expander("Proposed versioned GEMM calibration"):
                    st.caption("Run in a compatible allocation. Choose a new output path for each version.")
                    st.code(row["proposed_command"], language="bash")


def _label(row):
    return f"{row['platform']} · {row['strategy']} · {row['ranks']} GPUs · {row['decomposition'].upper()}"


def _heatmap(rows, rejected, key):
    combined = [dict(r, state=("Eligible" if r.get("eligible") else r.get("memory_feasibility", "Unavailable")))
                for r in rows]
    combined.extend(dict(r, state=(r.get("memory_preflight_estimate") or {}).get("memory_capacity_class", "Excluded"))
                    for r in rejected if r.get("ranks"))
    if not combined:
        return
    frame = pd.DataFrame(combined).dropna(subset=["ranks"])
    library = frame.get("library", pd.Series(index=frame.index, dtype=object))
    strategy = frame.get("strategy", pd.Series(index=frame.index, dtype=object))
    frame["strategy"] = strategy.fillna(library).fillna("Unspecified")
    table = frame.groupby(["strategy", "ranks"])["state"].agg(lambda results: ", ".join(sorted(set(results)))).unstack()
    figure = go.Figure(go.Heatmap(
        x=list(map(str, table.columns)), y=table.index, z=table.notna().astype(int).values,
        text=table.fillna("").values, texttemplate="%{text}", showscale=False,
        colorscale=[[0, "#172335"], [1, "#265670"]],
    ))
    figure.update_layout(xaxis_title="GPUs", yaxis_title="Strategy")
    with st.expander("Feasibility by strategy and GPU count"):
        st.plotly_chart(figure, key=f"{key}_feasibility")


def _candidate_details(row, key):
    st.write(row.get("explanation") or _label(row))
    metrics = [(label, row.get(field)) for field, label in METRICS.items() if row.get(field) is not None]
    for column, (label, value) in zip(st.columns(3), metrics[:3]):
        column.metric(label, f"{value:,.4g}")
    st.caption(f"{row.get('provenance', 'UNAVAILABLE')} · {row.get('applicability', 'Insufficient evidence')} · "
               f"{row.get('confidence', 'Characterization')} · {row.get('memory_feasibility', 'Unknown memory')}")
    if row.get("interval_s"):
        interval = row["interval_s"]
        st.write(f"Prediction interval {interval['lower']:.4g}–{interval['upper']:.4g} s",
                 "· independently evaluated" if interval.get("strict_deadline_eligible") else "· descriptive")
    if row.get("critical_path_lower_s") is not None:
        st.caption(f"Dependency-only lower bound {row['critical_path_lower_s']:.4g} s. "
                   "The estimate budgets sequential use of shared resources.")
    if row.get("roofline", {}).get("intensity"):
        roof = row["roofline"]
        transition = roof["throughput"] / roof["bandwidth"]
        x = sorted({transition / 32, transition, transition * 32, roof["intensity"]})
        figure = go.Figure(go.Scatter(x=x, y=[min(roof["throughput"], intensity*roof["bandwidth"])
                                             for intensity in x], name="Supplied roofline"))
        figure.add_scatter(x=[roof["intensity"]], y=[roof["roofline_flops_s"]], mode="markers", name="Stencil estimate")
        figure.update_xaxes(type="log", title="Arithmetic intensity (FLOP/B)")
        figure.update_yaxes(type="log", title="Modeled FLOP/s per GPU")
        st.plotly_chart(figure, key=f"{key}_roofline")
    for field, title, unit in (("breakdown", "Timing breakdown", "s"), ("memory_breakdown", "Memory breakdown", "B")):
        if row.get(field):
            st.plotly_chart(px.bar(x=list(row[field].keys()), y=list(row[field].values()), title=title,
                                   labels={"x": "Component", "y": unit}), key=f"{key}_{field}")
    if row.get("memory_evidence") or row.get("calibration_file"):
        with st.expander("Calibration and memory evidence"):
            st.write(row.get("calibration_file"), row.get("calibration_signature"))
            st.json(row.get("memory_evidence", {}), expanded=False)


def _output(advice, d, key, prepare_job=None, *, topology=None):
    st.caption(advice.platform_availability)
    st.caption(f"Workload support: {advice.workload_support} · Target validation: {advice.target_validation}")
    st.caption(f"{advice.search['ranked']} eligible configurations · {advice.search['memory_rejected']} memory exclusions")
    candidates, rejected = analysis_rows(advice, d)
    groups = {}
    for row in [*candidates, *(row for row in rejected if row.get("cohort"))]:
        groups.setdefault(row.get("cohort", "Unranked"), []).append(row)
    if not groups:
        groups["Unranked"] = rejected
    ordered = sorted(groups, key=lambda name: not any(r.get("eligible") for r in groups[name]))
    view = st.selectbox("Comparable configuration group", ordered,
                        format_func=lambda name: "Excluded configurations" if not groups[name] else
                        f"{', '.join(sorted({r['platform'] for r in groups[name]}))} · "
                        f"{groups[name][0].get('output_distribution') or groups[name][0].get('decomposition') or 'unranked'} · "
                        f"group {ordered.index(name) + 1}", key=f"{key}_cohort")
    rows = sorted(groups[view], key=lambda row: row.get("rank", float("inf")))
    best = next((row for row in advice.recommendations if row.get("cohort") == view), None)
    if best:
        identity = candidate_id(normalize(best))
        normalized = next(row for row in rows if row["id"] == identity)
    else:
        normalized = None
    render_explorers(rows, normalized, d, advice, key, selected_topology=topology)
    if best:
        with st.expander("Engine recommendation evidence and execution"):
            _candidate_details(best, key)
            if advice.adapter == "mgxbench_fp64_gemm" and d.problem.steps == 1:
                forecast = execution_forecast(advice, best)
                st.code(measurement_command(forecast), language="bash")
                if prepare_job and st.button("Review SLURM job", key=f"{key}_review"):
                    prepare_job(forecast)
            elif advice.adapter == "mgxbench_fp64_gemm":
                st.caption("Repeated-workload projections use a per-multiplication benchmark contract.")
    _heatmap(advice.candidates, advice.rejected, key)
    outside = [row for row in rejected if not row.get("cohort") and row not in rows]
    if outside:
        with st.expander("Additional exclusions and evidence gaps"):
            st.dataframe([{k: r.get(k) for k in ("id", "platform", "strategy", "ranks", "memory_feasibility", "reason")}
                          for r in outside], hide_index=True)
    if advice.calibration and (not advice.recommendations or advice.adapter == "distributed_3d_stencil"):
        _plans(advice.calibration)


def _run_analysis(descriptor, platform, calibration, topology):
    with st.spinner("Checking configuration and calibration evidence…"):
        return advise(descriptor, [platform], calibration=calibration, topology=topology)


def _reset_search_controls():
    for suffix in ("live_goal", "live_deadline", "live_policy", "live_topology", "live_power", "inspected"):
        st.session_state.pop(f"{KEY}_{suffix}", None)


def _live_analysis(descriptor, result, platform, calibration, topology):
    goals = (*OBJECTIVES, "topology-time")
    initial = "topology-time" if (descriptor.optimization.prediction_model == "topology"
                                  and descriptor.optimization.objective == "time") else descriptor.optimization.objective
    st.subheader("Optimization Objective")
    choice = st.selectbox("Update optimization objective", goals, index=goals.index(initial),
                          format_func=lambda name: OBJECTIVE_LABELS.get(name, "Topology-aware minimum time"),
                          key=f"{KEY}_live_goal")
    optimization = descriptor.optimization.model_dump()
    active_topology = topology
    if choice == "topology-time":
        optimization.update(objective="time", prediction_model="topology")
        sources = [None, *topology_sources(platform)]
        active_topology = st.selectbox("Topology evidence for optimization", sources,
                                       index=sources.index(topology) if topology in sources else 0,
                                       format_func=lambda file: Path(file).parent.name if file else "Select a measured job",
                                       key=f"{KEY}_live_topology")
    else:
        optimization["objective"] = choice
        if initial == "topology-time":
            optimization["prediction_model"] = "extrapolation"
    if choice == "deadline":
        x, y = st.columns(2)
        optimization["deadline_s"] = x.number_input("Application deadline (s)", min_value=0.001,
                                                     value=optimization["deadline_s"] or 0.5, key=f"{KEY}_live_deadline")
        optimization["deadline_policy"] = y.selectbox("Application deadline policy", ("point", "upper-bound"),
                                                     index=int(optimization["deadline_policy"] == "upper-bound"),
                                                     key=f"{KEY}_live_policy")
    elif initial == "deadline":
        optimization.update(deadline_s=None, deadline_policy="point")
    if choice == "energy":
        optimization["assumed_gpu_power_w"] = st.number_input(
            "Explorer assumed power per GPU (W)", min_value=0.01, value=optimization["assumed_gpu_power_w"],
            key=f"{KEY}_live_power", help="Enter a power assumption to rank estimated energy when no power file is configured.")
    if optimization == descriptor.optimization.model_dump() and active_topology == topology:
        return descriptor, result, topology
    updated = Descriptor.model_validate({**descriptor.model_dump(), "optimization": optimization})
    request_key = (updated.model_dump_json(), active_topology)
    previous = st.session_state.get(f"{KEY}_live_result")
    if previous is None or previous[0] != request_key:
        st.session_state[f"{KEY}_live_result"] = request_key, _run_analysis(updated, platform, calibration, active_topology)
    return updated, st.session_state[f"{KEY}_live_result"][1], active_topology


def _knowledge(frame, profiles, selected):
    stored = feedback_records()
    matrix = coverage(frame, stored)
    st.dataframe(matrix.pivot(index="Workload", columns="Platform", values="Status"))
    platform = st.selectbox("Inspect platform", tuple(profiles), index=tuple(profiles).index(selected),
                            format_func=lambda name: profiles[name].name)
    records = platform_profiles(frame, platform)
    st.json(records["platform"], expanded=False)
    tabs = st.tabs(["Compute and calibrations", "Memory", "Communication and topology", "Scalability", "Energy"])
    collections = [("compute", "calibrations"), ("memory", "preflight"), ("topology",), ("strong", "weak"), ("energy",)]
    for tab, categories in zip(tabs, collections):
        with tab:
            for category in categories:
                data = records[category]
                if len(data):
                    st.dataframe(pd.DataFrame(data), hide_index=True)
                else:
                    st.info(f"{category.capitalize()} evidence is unavailable.")


def _validation():
    run = st.session_state.get(f"{KEY}_run")
    if not run or run[1].adapter != "mgxbench_fp64_gemm" or not run[1].recommendations:
        st.info("Analyze a GEMM workload to audit independent benchmark measurements.")
        return
    d, advice = run
    selected = st.selectbox("Selected forecast", range(len(advice.recommendations)),
                            format_func=lambda i: _label(advice.recommendations[i]))
    row = advice.recommendations[selected]
    forecast = execution_forecast(advice, row)
    st.caption("Independent timings are audited in seconds per multiplication.")
    sources = st.file_uploader("Independent benchmark JSON", type="json", accept_multiple_files=True,
                               key=f"{KEY}_validation_upload")
    ident = (forecast.best.calibration_signature_id, d.model_dump_json(), selected)
    if st.button("Audit measurements", disabled=not sources):
        try:
            uploaded = [(item.name, item.getvalue()) for item in sources]
            review = review_reports(forecast, uploaded)
            st.session_state[f"{KEY}_validation"] = (ident, review, uploaded)
        except (ValueError, OSError) as exc:
            st.session_state.pop(f"{KEY}_validation", None)
            st.error(str(exc))
    saved = st.session_state.get(f"{KEY}_validation")
    if saved and saved[0] == ident:
        review, uploaded = saved[1:]
        _show_review(review, f"{KEY}_independent")
        if review["pairs"] and st.button("Save validated application feedback"):
            try:
                identifier = save_feedback(d, forecast, uploaded, row)
                st.success(f"Saved application evidence {identifier}")
            except (OSError, ValueError) as exc:
                st.error(str(exc))
    records = feedback_records()
    if records:
        st.subheader("Validated feedback history")
        st.dataframe([{"Platform": rec["platform"], "Saved": rec["timestamp"], "ID": rec["id"],
                      **rec["measured"]["metrics"]} for rec in records], hide_index=True)


def _show_review(review, key):
    st.dataframe([review["metrics"]], hide_index=True)
    if review["pairs"]:
        frame = pd.DataFrame(review["pairs"])
        st.plotly_chart(px.scatter(frame, x="measured_s", y="predicted_s", color="strategy",
                                   symbol="forecast_provenance"), key=f"{key}_fit")
        st.plotly_chart(px.histogram(frame, x="absolute_error_percent"), key=f"{key}_error")
        selected = frame.loc[frame["rank"].eq(1)]
        if not selected.empty:
            measured_candidates = frame.assign(Selection=frame.apply(
                lambda r: f"{r['strategy']} · {r['GPUs']} GPUs · candidate {r['rank']}", axis=1))
            manual = st.selectbox("Manual or application-specific selection", measured_candidates["Selection"],
                                  key=f"{key}_manual_selection")
            alternatives = [
                {"Approach": "Advisor", "Measured time (s)": selected.iloc[0]["measured_s"]},
                {"Approach": "Manual / application-specific selection",
                 "Measured time (s)": measured_candidates.loc[measured_candidates["Selection"].eq(manual), "measured_s"].iloc[0]},
                {"Approach": "Best measured candidate", "Measured time (s)": frame["measured_s"].min()},
            ]
            st.dataframe(alternatives, hide_index=True)
    if review["rejected"]:
        st.dataframe(review["rejected"], hide_index=True)
    if not review["pairs"]:
        st.info("No report matched the independent workload and calibration evidence.")


def _demo(frame, profiles):
    st.subheader("From Experimental Knowledge to Intelligent Application Execution")
    case = st.selectbox("SCALE demonstration scenario", SCENARIOS)
    d = template("Distributed 3D Stencil" if case == SCENARIOS[4] else "Distributed Dense GEMM")
    if case in (SCENARIOS[0], SCENARIOS[5]):
        d.problem.n = 4096
    platform = "AUTO" if case == SCENARIOS[3] else "sdumont"
    if case not in (SCENARIOS[3], SCENARIOS[4]):
        # This signed cohort supports comparable 8/16-GPU predictions.
        calibration = next((path for path in calibration_locations("sdumont") if "2D-external-warmup" in path), None)
        d.resources.gpu_candidates = (8, 16) if calibration else (1, 4)
    else:
        calibration = None
    if case in (SCENARIOS[1], "Resource efficiency", "Deadline optimization"):
        choices = ("time", "gpu-seconds", "energy", "deadline")
        default = {"Resource efficiency": "gpu-seconds", "Deadline optimization": "deadline"}.get(case, "time")
        d.optimization.objective = st.selectbox("Sizing objective", choices, index=choices.index(default))
        if d.optimization.objective == "energy":
            d.optimization.assumed_gpu_power_w = st.number_input("Demonstration power assumption (W)", min_value=1.0, value=150.0)
        elif d.optimization.objective == "deadline":
            d.optimization.deadline_s = st.number_input("Demonstration deadline (s)", min_value=0.001, value=0.5)
    if case == SCENARIOS[2]:
        d.problem.n = 32768
        d.resources.hbm_budget_mib = st.number_input("Demonstration HBM budget (MiB)", min_value=1, value=1024)
    d.resources.allow_unknown_memory = True  # The replay explains archived rather than live memory bounds.
    if case == "Topology comparison":
        st.caption("Compare archived 8-GPU/2-node and 16-GPU/4-node SDumont configurations in Candidate comparison.")
    advice = advise(d, [platform], calibration=calibration)
    if case == SCENARIOS[4]:
        _fingerprint(d)
    if case == SCENARIOS[3]:
        st.dataframe(coverage(frame).query("Workload == 'Dense Linear Algebra'"), hide_index=True)
        st.caption("Cross-platform ranking requires a compatible calibrated timing protocol. Use the comparison group "
                   "selector to inspect available evidence.")
    _output(advice, d, f"{KEY}_demo")
    if case in (SCENARIOS[0], SCENARIOS[5]):
        from dashboard.views.scale_demo import _observations
        _observations(frame, "sdumont")
        if case == SCENARIOS[5]:
            st.caption("Use Application Validation to audit disjoint measurements and report held-out errors.")
            import tarfile

            for directory, _ in site_allocations(ROOT / "experiments", "topology", "sdumont"):
                archive = directory / "calibration-reports.tar.gz"
                if archive.is_file() and advice.recommendations:
                    with tarfile.open(archive) as bundle:
                        source = next((member for member in bundle if member.isfile() and
                                       member.name.endswith("/benchmark.json")), None)
                        if source:
                            raw = bundle.extractfile(source).read(20 * 1024**2 + 1)
                            forecast = execution_forecast(advice, advice.recommendations[0])
                            try:
                                review = review_reports(forecast, [(source.name, raw)])
                            except (ValueError, OSError) as exc:
                                st.info(str(exc))
                            else:
                                st.caption("Archived calibration report audit")
                                _show_review(review, f"{KEY}_demo_validation")
                            break


def render(platform, profiles, frame, *, prepare_job=None):
    st.title("MGXBench Application Advisor")
    st.caption("Workload-Aware Predictive Optimization")
    st.caption("From Experimental Knowledge to Intelligent Application Execution.")
    section = st.segmented_control("Application intelligence", SECTIONS, default=SECTIONS[0], key=f"{KEY}_section")
    if section == SECTIONS[2]:
        _knowledge(frame, profiles, platform)
    elif section == SECTIONS[3]:
        _validation()
    elif section == SECTIONS[4]:
        _demo(frame, profiles)
    elif section == SECTIONS[1]:
        d = st.session_state.get(f"{KEY}_descriptor")
        if d:
            _fingerprint(d, allow_import=True)
        else:
            st.info("Define an application to generate a fingerprint.")
    else:
        d = _definition()
        if d is None:
            return
        try:
            options = _options(d, profiles, platform)
            if options is not None:
                requested, selected, calibration, topology = options
                result = _run_analysis(requested, selected, calibration, topology)
                _reset_search_controls()
                st.session_state.pop(f"{KEY}_live_result", None)
                st.session_state[f"{KEY}_request_context"] = selected, calibration, topology
                st.session_state[f"{KEY}_run"] = requested, result
        except (ValueError, OSError) as exc:
            st.error(str(exc))
            st.session_state.pop(f"{KEY}_run", None)
        run = st.session_state.get(f"{KEY}_run")
        export = run[0] if run else d
        st.download_button("Export application JSON", export.model_dump_json(indent=2),
                           "mgxbench-application.json", "application/json", key=f"{KEY}_descriptor_export")
        if run:
            try:
                active, result, topology = _live_analysis(*run, *st.session_state[f"{KEY}_request_context"])
                _output(result, active, KEY, prepare_job, topology=topology)
            except (ValueError, OSError) as exc:
                st.error(str(exc))
        elif adapter_for(d)[0] is None:
            _plans(calibration_advice(d))
