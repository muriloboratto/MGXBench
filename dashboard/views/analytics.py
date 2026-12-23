"""Offline analyses and platform information for MGXBench Studio."""

from __future__ import annotations

import pandas as pd
import plotly.express as px

from dashboard.services.results import (
    COMPARISON, DIMENSIONS, ROOT, STRATEGY_COLORS,
    calibration_inventory, combine_results, csv_export, empty_results, excel_export,
    filter_results, load_profiles, load_results, load_upload, scaling_metrics, usable_results,
    validation_metrics, validation_pairs,
)

LABELS = {
    **DIMENSIONS, "time_s": "Application time (s)", "gflops": "Effective throughput (GFLOP/s)",
    "speedup": "Speedup relative to 1 GPU", "efficiency_pct": "Parallel efficiency (%)",
    "gpu_seconds": "Resource consumption (GPU-s)", "predicted_s": "Predicted time (s)",
    "absolute_percentage_error": "Absolute prediction error (%)", "sample_time_s": "Launch sample (s)",
    "estimated_peak_memory_gib": "Estimated peak memory per GPU (GiB)",
    "estimated_gpu_memory_gib": "Estimated GPU memory per GPU (GiB)",
    "estimated_host_memory_gib": "Estimated host memory (GiB)",
    "work_per_gpu": "Relative GEMM work per GPU (N³/p)",
    "reported_speedup": "Speedup as reported (×)",
}
HOVER = [
    "source", "source_sha256", "run_id", "platform", "environment_id", "label",
    "decomposition", "compute_backend", "memory", "grid", "summa_bk", "timing_statistic",
    "timing_scope", "seconds_semantics", "prediction_provenance",
    "source_sheet", "source_row", "evidence_source", "provenance_evidence", "configuration_source",
    "output_distribution", "output_distribution_source", "input_distribution", "precision", "operation",
    "validation_protocol",
]
TABLE = [
    "status", "provenance", "platform", "size", "ranks", "nodes", "decomposition", "library",
    "compute_backend", "memory", "effective_memory", "output_distribution", "grid", "summa_bk", "time_s", "timing_statistic", "gflops",
    "reported_speedup", "reported_speedup_label", "communication_backend", "failure_reason",
    "timestamp_utc", "source", "source_sheet", "source_row",
    "source_sha256", "environment_id", "provenance_evidence", "verification_status",
]
CHARTS = {
    "Archived Workbook Charts": ("ranks", "time_s", "campaign"),
    "Matrix Size vs. Execution Time": ("size", "time_s", "scatter"),
    "Matrix Size vs. GFLOP/s": ("size", "gflops", "scatter"),
    "GPU Count vs. Execution Time": ("ranks", "time_s", "scatter"),
    "GPU Count vs. GFLOP/s": ("ranks", "gflops", "scatter"),
    "GPU Count vs. Speedup": ("ranks", "speedup", "scaling"),
    "GPU Count vs. Parallel Efficiency": ("ranks", "efficiency_pct", "scaling"),
    "Communication Strategy Comparison": ("library", "time_s", "scatter"),
    "Cross-platform Performance Comparison": ("platform", "gflops", "scatter"),
    "Memory Mode Comparison": ("memory", "time_s", "scatter"),
    "CUDA vs. cuBLAS Comparison": ("compute_backend", "time_s", "scatter"),
    "1D vs. 2D Decomposition": ("decomposition", "time_s", "scatter"),
    "Winners Heatmap": ("ranks", "size", "winners"),
    "Performance Distribution": ("library", "sample_time_s", "distribution"),
    "Predicted vs. Measured": ("time_s", "predicted_s", "validation"),
    "Prediction Error Distribution": ("absolute_percentage_error", None, "validation"),
}


def import_results(st, frame: pd.DataFrame) -> pd.DataFrame:
    """Import into shared session state while leaving source files untouched."""
    if frame.empty:
        frame = empty_results()
    with st.expander("Import datasets"):
        files = st.file_uploader("Benchmark CSV, JSON or XLSX", type=["csv", "json", "xlsx"],
                                 accept_multiple_files=True)
        path = st.text_input("Local result file or directory", placeholder="results/")
        add, clear = st.columns(2)
        if add.button("Import"):
            added = []
            for file in files or []:
                try:
                    added.append(load_upload(file.getvalue(), file.name))
                except (OSError, ValueError) as exc:
                    st.error(str(exc))
            if path.strip():
                try:
                    from_path = load_results(path.strip())
                    if from_path.empty:
                        st.warning("No supported result files found.")
                    added.append(from_path)
                except (OSError, ValueError) as exc:
                    st.error(str(exc))
            if added:
                previous = len(frame)
                frame = combine_results(frame, *added)
                st.success(f"{len(frame) - previous:,} new records imported.")
        if clear.button("Clear session"):
            frame = empty_results()
        st.caption(f"{len(frame):,} imported records")
    return frame


def _models(models):
    if models is None:
        return calibration_inventory()
    if isinstance(models, dict):
        models = models.values()
    return [
        {
            **item, "source": item.get("file", item.get("source")),
            "schema_version": item.get("schema", item.get("schema_version")),
            "environment_id": (item.get("signature") or {}).get("id", item.get("environment_id")),
            "candidates": item.get("candidate_count", item.get("candidates")),
        } if isinstance(item, dict) else item for item in models
    ]


def _metric_grid(st, metrics, ncols=5):
    for offset in range(0, len(metrics), ncols):
        for col, (name, value) in zip(st.columns(ncols), metrics[offset:offset + ncols]):
            col.metric(name, value)


def _max_label(values):
    maximum = pd.to_numeric(values, errors="coerce").max()
    return f"{maximum:,.0f}" if pd.notna(maximum) else "Unavailable"


def _metric(value, unit=""):
    return "Unavailable" if value is None or pd.isna(value) else f"{value:.4g}{unit}"


def _coverage(frame):
    names = {
        "platform": "HPC platform", "timestamp_utc": "Experiment timestamp", "ranks": "Rank count",
        "nodes": "Node count", "environment_id": "Recorded environment", "timing_scope": "Timing scope",
        "binary_sha256": "Binary fingerprint", "provenance": "Scientific provenance",
    }
    coverage = []
    for key, label in names.items():
        valid = frame[key].notna()
        if key == "environment_id":
            valid &= frame["environment_basis"].eq("recorded")
        if key == "provenance":
            valid &= ~frame["provenance"].isin(["UNAVAILABLE", "UNVERIFIED"])
        coverage.append({"Metadata": label, "Records": int(valid.sum()), "Total": len(frame)})
    return pd.DataFrame(coverage)


def overview(st, frame, profiles, models=None):
    st.header("Overview")
    measured = usable_results(frame, measured_only=True)
    model_list = _models(models)
    completed_ids = measured["run_id"].dropna().nunique()
    _metric_grid(st, [
        ("Platforms in measurements", measured["platform"].nunique()),
        ("Measured strategies", measured["library"].nunique()),
        ("Measured decompositions", measured["decomposition"].nunique()),
        ("Measured compute backends", measured["compute_backend"].nunique()),
        ("Measured memory modes", measured["memory"].nunique()),
        ("Completed runs with ID", completed_ids),
        ("Available calibration files", len(model_list)),
        ("Maximum measured GPUs", _max_label(measured["ranks"])),
        ("Largest measured matrix N", _max_label(measured["size"])),
    ])
    if frame.empty:
        st.info("Import existing MGXBench results from the sidebar to populate campaign and performance indicators.")
    campaign, context = st.columns([3, 2])
    with campaign:
        st.subheader("Experimental campaigns")
        if frame.empty:
            st.caption("No experimental records loaded.")
        else:
            counts = frame.groupby(["status", "provenance"], dropna=False).size().reset_index(name="Records")
            st.dataframe(counts, hide_index=True)
            st.markdown("**Recent experiments**")
            _table(st, frame[frame["timestamp_utc"].notna()].sort_values("timestamp_utc", ascending=False).head(10))
            best = winners(measured)
            if not best.empty:
                st.markdown("**Fastest strategy in each comparable measured group**")
                _table(st, best.head(10))
    with context:
        st.subheader("Computing stack")
        st.markdown("**Dashboard** → Python services → MGXBench CLI and scientific models  \n"
                    "**Execution** → CUDA / cuBLAS → MPI, NCCL and NVSHMEM")
        st.caption("Registered platforms · " + ", ".join(profile.name for profile in profiles.values()))
        if model_list:
            st.markdown("**Calibration inventory**")
            inspected = [model if isinstance(model, dict) else (
                model.model_dump() if hasattr(model, "model_dump") else {"Path": str(model)}
            ) for model in model_list]
            columns = ["source", "schema_version", "environment_id", "decomposition", "ranks", "candidates", "source_sha256", "Path"]
            matrix = pd.DataFrame(inspected)
            present = [key for key in columns if key in matrix]
            if present:
                st.dataframe(matrix[present], hide_index=True)
    if not frame.empty:
        st.subheader("Reproducibility and dataset coverage")
        st.dataframe(_coverage(frame), hide_index=True)


def platforms(st, profiles, frame, models=None):
    st.header("HPC Platforms")
    if not profiles:
        st.info("No platform profiles are configured.")
        return
    selected = st.session_state.get("studio_platform")
    if selected not in profiles:
        selected = next(iter(profiles))
    profile = profiles[selected]
    st.subheader(profile.name)
    st.caption(f"{profile.institution} · {profile.location}")
    hardware = {
        "GPU model": profile.gpu_model, "GPU architecture": None, "GPU memory": None,
        "GPUs per node": None, "CPU architecture": None, "Host memory": None,
        "Network interconnect": None, "Intra-node communication": None,
        **profile.hardware,
    }
    if "GPU memory in calibration (MiB)" in profile.hardware:
        hardware["GPU memory"] = f'{profile.hardware["GPU memory in calibration (MiB)"]} MiB in the supplied calibration'
    st.dataframe(
        [{"Characteristic": key, "Profile value": str(value) if value is not None else "Unavailable"}
         for key, value in hardware.items()], hide_index=True,
    )
    st.markdown("**Software and partitions in site launch examples**")
    st.dataframe(
        [{"Setting": key, "Configured value": value} for key, value in {
            "NCCL runtime version": "Unavailable", **profile.software_examples,
            "Partitions": ", ".join(profile.partitions) or "Unavailable",
        }.items()], hide_index=True,
    )
    st.markdown("**Calibration files**")
    paths = [(ROOT / path).resolve() for path in profile.calibration_paths]
    inventory = []
    for path in paths:
        inventory.extend(calibration_inventory(path))
    if not inventory:
        st.caption("No calibration files available for the configured paths.")
    else:
        st.dataframe(pd.DataFrame(inventory), hide_index=True)
    matched = frame[frame["platform"].eq(selected)]
    if not matched.empty:
        st.markdown("**Experimental records**")
        _table(st, matched.head(20))
    st.markdown("**Profile references**")
    for ref in profile.references:
        st.markdown(f"- {ref}")


def _filters(st, frame, key):
    selections = {}
    with st.expander("Filters"):
        dimensions = [(dimension, label) for dimension, label in DIMENSIONS.items()
                      if frame[dimension].notna().any()]
        for offset in range(0, len(dimensions), 3):
            for column, (dimension, label) in zip(st.columns(3), dimensions[offset:offset + 3]):
                values = sorted(frame[dimension].dropna().unique().tolist(), key=lambda item:
                                (isinstance(item, str), item))
                if frame[dimension].isna().any() and "UNAVAILABLE" not in values:
                    values.append("UNAVAILABLE")
                selections[dimension] = column.multiselect(label, values, key=f"{key}-{dimension}")
    return filter_results(frame, selections)


def _table(st, data):
    if data.empty:
        st.caption("No records available.")
        return
    display = data[TABLE].copy()
    one_dimensional = data["decomposition"].eq("1d")
    applicable = {
        "grid": ~one_dimensional,
        "summa_bk": ~one_dimensional,
        "failure_reason": ~data["status"].eq("COMPLETE"),
        "source_sheet": ~data["source"].str.contains(r"\.(?:csv|json)$", case=False, na=False),
    }
    for column in display.columns[display.isna().any()]:
        missing = display[column].isna()
        display[column] = display[column].astype("string").fillna("Not recorded")
        if column in applicable:
            display.loc[missing & ~applicable[column], column] = "Not applicable"
    st.dataframe(display, hide_index=True)


def _download(st, frame, key):
    csv, xlsx = st.columns(2)
    csv.download_button("Download CSV", csv_export(frame), f"{key}.csv", "text/csv",
                        key=f"{key}-csv")
    xlsx.download_button("Download Excel", excel_export(frame), f"{key}.xlsx",
                         "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                         key=f"{key}-xlsx")


def _try_chart(st, fig, key):
    st.plotly_chart(fig, key=key, config={"toImageButtonOptions": {"format": "png"}})
    with st.expander("Chart export"):
        export_format = st.selectbox(
            "Image format", ["PNG", "SVG", "PDF"], key=f"format-{key}",
        ).lower()
        if st.button("Prepare image", key=f"prepare-{key}"):
            try:
                rendered = fig.to_image(format=export_format)
            except (RuntimeError, ValueError, ImportError) as exc:
                st.info(f"Static export requires compatible Kaleido and Chrome installations. {exc}")
            else:
                mimetype = {"png": "image/png", "svg": "image/svg+xml", "pdf": "application/pdf"}
                st.download_button("Download image", rendered, f"mgxbench-{key}.{export_format}",
                                   mimetype[export_format], key=f"image-{key}")


def _error_bars(data, y):
    if y != "time_s":
        return {}, data
    repeated = data["samples_s"].map(lambda samples: isinstance(samples, list) and len(samples) >= 2)
    ci = (
        repeated & data["timing_statistic"].eq("Mean")
        & pd.to_numeric(data["ci95_low_s"], errors="coerce").le(data["time_s"])
        & pd.to_numeric(data["ci95_high_s"], errors="coerce").ge(data["time_s"])
        & data["ci95_low_s"].gt(0)
    )
    if not ci.any():
        return {}, data
    data = data.assign(
        ci_upper=(data["ci95_high_s"] - data["time_s"]).where(ci),
        ci_lower=(data["time_s"] - data["ci95_low_s"]).where(ci),
    )
    return {"error_y": "ci_upper", "error_y_minus": "ci_lower"}, data


def _scatter(data, x, y, *, log_x=False, log_y=False):
    bars, data = _error_bars(data, y)
    data = data.assign(library=data["library"].fillna("UNAVAILABLE"))
    hover = [field for field in HOVER if field not in {x, y}]
    return px.scatter(data, x=x, y=y, color="library", symbol="provenance",
                      color_discrete_map=STRATEGY_COLORS, labels=LABELS, hover_data=hover,
                      log_x=log_x, log_y=log_y, **bars)


def winners(frame):
    data = usable_results(frame, measured_only=True)
    data = data[
        data["environment_basis"].eq("recorded") & data["execution_path"].ne("local-gemm")
        & data["timing_scope"].notna() & data["seconds_semantics"].notna()
        & data["ranks"].notna() & data["size"].notna() & data["library"].notna()
        & data["output_distribution"].notna() & data["input_distribution"].notna()
        & data["effective_memory"].notna() & data["operation"].notna() & data["precision"].notna()
    ]
    keys = [*COMPARISON, "size", "ranks", "nodes", "grid"]
    groups = []
    for _, group in data.groupby(keys, dropna=False, sort=False):
        if group["library"].nunique() < 2 or group["library"].duplicated().any():
            continue
        groups.append(group[group["time_s"].eq(group["time_s"].min())].copy())
    return pd.concat(groups, ignore_index=True) if groups else data.iloc[0:0]


def _winners_figure(st, frame):
    ranked = winners(frame)
    if ranked.empty:
        st.info("Choose measured records containing at least two comparable strategies per cell.")
        return None
    total = [key for key in COMPARISON if ranked[key].nunique(dropna=False) > 1]
    if total:
        st.caption("Select a platform, environment, timing protocol and output distribution if cells contain overlapping comparisons.")
    cell_cols = ["size", "ranks"]
    cell_counts = ranked.groupby(cell_cols).size()
    unique_cells = cell_counts[cell_counts.eq(1)].reset_index()[cell_cols]
    cells = ranked.merge(unique_cells, on=cell_cols)
    dropped = int(cell_counts.gt(1).sum())
    if dropped:
        st.caption(f"{dropped} ambiguous or tied cells are omitted.")
    if cells.empty:
        return None
    # A categorical tile gives each winner its established strategy color and preserves traceability.
    return px.scatter(cells, x="ranks", y="size", color="library", symbol="provenance",
                      text="library", color_discrete_map=STRATEGY_COLORS, labels=LABELS,
                      hover_data=HOVER + ["time_s", "gflops"]).update_traces(
                          marker={"symbol": "square", "size": 32}, textposition="middle center")


def _validation_summary(st, frame):
    metrics = validation_metrics(frame)
    if metrics:
        _metric_grid(st, [(key, _metric(value)) for key, value in metrics.items()], ncols=4)
    with st.expander("Validation evidence"):
        _table(st, validation_pairs(frame))
        # The archive tool computes coverage-aware ranking statistics from its matched held-out reports.
        if "candidates_matched" in frame:
            fields = [key for key in ("job_id", "size", "candidates_ranked", "candidates_matched",
                                      "top_1", "top_3", "regret", "source", "source_sha256") if key in frame]
            scores = frame[
                frame["candidates_matched"].notna() &
                frame["source"].fillna("").str.contains("historical-scores", regex=False)
                & frame["provenance"].ne("SYNTHETIC")
            ]
            if not scores.empty:
                st.caption("Archive scores use complete measured candidate coverage for top-k and selection regret.")
                st.dataframe(scores[fields], hide_index=True)


def _campaign_chart(st, frame, axes):
    data = frame[frame["record_type"].eq("campaign") & frame["status"].eq("COMPLETE")].copy()
    if data.empty:
        st.info("No campaign workbook rows match the filters.")
        return None
    presentation = st.radio("Workbook presentation", ["Original provenance", "Experimental simulation"],
                            horizontal=True, key="workbook-presentation")
    controls = st.columns(2)
    sizes = sorted(data["size"].dropna().unique())
    size = controls[0].selectbox("Workbook matrix dimension", sizes, key="workbook-size")
    options = {"time_s": "Reported execution time", "gflops": "Reported GFLOP/s",
               "reported_speedup": "Reported speedup"}
    metric = controls[1].selectbox("Workbook metric", list(options), format_func=options.get, key="workbook-metric")
    data = data[data["size"].eq(size)].dropna(subset=["ranks", metric])
    if "Y" in axes:
        data = data[data[metric].gt(0)]
    if data.empty:
        st.info("The selected worksheet rows lack values for this metric.")
        return None
    if presentation == "Experimental simulation":
        st.info("Experimental simulation uses archived workbook values. Each point retains its original provenance.")
    st.caption("MEASURED has corroborating evidence. SYNTHETIC marks documented derived data. "
               "UNVERIFIED marks reported values without adequate evidence. UNAVAILABLE marks missing results.")
    if metric == "reported_speedup":
        st.caption("SDumont and JURECA label the column versus MPI MMM. JUPITER gives no baseline in its heading. "
                   "The strong scaling analysis uses a one-GPU time baseline.")
    data = data.sort_values(["platform", "decomposition", "library", "ranks"])
    fig = px.line(
        data, x="ranks", y=metric, color="library", line_dash="provenance", symbol="provenance",
        facet_col="decomposition", facet_row="platform", markers=True, log_x="X" in axes, log_y="Y" in axes,
        color_discrete_map=STRATEGY_COLORS, labels=LABELS, hover_data=[*HOVER, "reported_speedup_label"],
        height=max(410, 285 * data["platform"].nunique()),
        title="Experimental simulation" if presentation == "Experimental simulation" else None,
    )
    fig.update_xaxes(tickmode="array", tickvals=sorted(data["ranks"].unique()))
    return fig


def performance(st, frame):
    st.header("Performance Analytics")
    if frame.empty:
        st.info("Import existing MGXBench results using the sidebar.")
        return
    data = _filters(st, frame, "performance")
    observed = usable_results(data)
    a, b = st.columns([2, 1])
    chart_options = list(CHARTS)
    if not frame["record_type"].eq("campaign").any():
        chart_options.remove("Archived Workbook Charts")
    has_benchmarks = (
        observed["record_type"].eq("benchmark") & observed["provenance"].eq("MEASURED")
    ).any()
    default_chart = 0
    if has_benchmarks:
        timing_chart = ("GPU Count vs. Execution Time" if data["size"].nunique() == 1
                        else "Matrix Size vs. Execution Time")
        default_chart = chart_options.index(timing_chart)
    chart = a.selectbox("Visualization", chart_options, index=default_chart)
    axes = b.multiselect("Logarithmic axes", ["X", "Y"])
    x, y, kind = CHARTS[chart]
    fig = None
    if kind == "campaign":
        fig = _campaign_chart(st, data, axes)
    elif kind == "winners":
        fig = _winners_figure(st, data)
    elif kind == "validation":
        pairs = validation_pairs(data)
        if pairs.empty:
            st.info("Import historical-matched-predictions records produced by configuration.archive_validation for independent validation.")
        elif y is None:
            fig = px.histogram(pairs, x=x, color="library", labels=LABELS,
                               color_discrete_map=STRATEGY_COLORS, log_x="X" in axes, log_y="Y" in axes)
        else:
            fig = _scatter(pairs, x, y, log_x="X" in axes, log_y="Y" in axes)
            bound_low = min(pairs[x].min(), pairs[y].min())
            bound_high = max(pairs[x].max(), pairs[y].max())
            fig.add_shape(type="line", x0=bound_low, y0=bound_low, x1=bound_high, y1=bound_high,
                          line={"dash": "dash", "color": "#94A3B8"})
        _validation_summary(st, data)
    elif kind == "distribution":
        samples = observed[observed["samples_s"].map(lambda values:
                           isinstance(values, list) and len(values) >= 2)].copy()
        if samples.empty:
            st.info("Performance distributions require repeated raw launch samples.")
        else:
            samples = samples.explode("samples_s").rename(columns={"samples_s": y})
            # Draw distributions within each run to preserve independent timing protocols.
            samples["Run / strategy"] = samples["source_sha256"].str[:10].add(" · ").add(samples[x].fillna("UNAVAILABLE"))
            fig = px.box(samples, x="Run / strategy", y=y, color="library", facet_col="provenance",
                         color_discrete_map=STRATEGY_COLORS, labels=LABELS, log_y="Y" in axes,
                         hover_data=HOVER, points="all")
    else:
        points = scaling_metrics(data, "strong") if kind == "scaling" else observed
        points = points.dropna(subset=[x, y])
        if "X" in axes and pd.api.types.is_numeric_dtype(points[x]):
            points = points[points[x].gt(0)]
        if "Y" in axes:
            points = points[points[y].gt(0)]
        if points.empty:
            st.info("The selected records lack the observations required for this chart.")
        else:
            fig = _scatter(points, x, y, log_x="X" in axes and pd.api.types.is_numeric_dtype(points[x]),
                           log_y="Y" in axes)
            if kind == "scatter":
                st.caption("Marks represent individual results. Direct comparisons require compatible input/output distribution, precision, effective memory, environment, geometry and timing protocol.")
    if fig is not None:
        _try_chart(st, fig, "performance")
    counts = data.groupby(["status", "provenance"], dropna=False).size()
    st.subheader("Filtered records")
    st.caption(" · ".join(f"{status} / {provenance} {count:,}" for (status, provenance), count in counts.items()))
    _table(st, data)
    if not data.empty:
        _download(st, data, "performance")


def _scaling_figures(st, frame, mode):
    use_archived = False
    if mode == "strong" and frame["record_type"].eq("campaign").any():
        use_archived = st.checkbox("Include corroborated campaign summaries", value=True)
        if use_archived:
            st.caption("Workbook series keep a fixed N and use corroborated times within each workbook. "
                       "Each eligible workbook value has a matching validated benchmark and recorded binary fingerprint. Allocation details are preserved as evidence.")
    curves = scaling_metrics(frame, mode, allow_campaign=use_archived)
    if curves.empty:
        st.info("No comparable measurement series with one result per GPU count and a one-GPU baseline.")
        return
    options = ("time_s", "speedup", "efficiency_pct", "gflops", "gpu_seconds")
    metric = st.selectbox("Metric", options, format_func=lambda key: LABELS[key], key=f"{mode}-metric")
    fig = px.line(curves, x="ranks", y=metric, line_group="curve", color="library", markers=True,
                  color_discrete_map=STRATEGY_COLORS, labels=LABELS, hover_data=HOVER + ["work_per_gpu"])
    reference = st.toggle("Show theoretical ideal", key=f"{mode}-ideal")
    if reference and metric == "efficiency_pct":
        fig.add_hline(y=100, line_dash="dash", annotation_text="THEORETICAL ideal")
    elif reference and mode == "strong" and metric == "speedup":
        ranks = sorted(curves["ranks"].unique())
        fig.add_scatter(x=ranks, y=ranks, mode="lines", name="THEORETICAL ideal", line={"dash": "dash"})
    st.caption("MEASURED · " + ("Fixed N and compatible timing protocol." if mode == "strong" else
                               "Label begins with weak: and the N³/p spread is at most 5%."))
    _try_chart(st, fig, mode)


def _capacity(st, frame):
    measured = usable_results(frame, measured_only=True)
    eligible = frame[
        frame["memory_capacity_class"].isin(["CONVENTIONAL", "NEAR_CAPACITY"])
        & frame["memory_decision"].fillna("").str.lower().eq("proceed")
        & frame["provenance"].eq("MEASURED")
    ]
    _metric_grid(st, [
        ("Largest validated matrix N", _max_label(measured["size"])),
        ("Largest N with known in-capacity preflight", _max_label(eligible["size"])),
        ("Highest reported per-GPU HBM", _metric(pd.to_numeric(
            frame["gpu_memory_total_bytes"], errors="coerce"
        ).max() / 2**30, " GiB")),
    ], ncols=3)
    estimates = frame[frame["size"].notna()].copy()
    for field in ("estimated_peak_memory", "estimated_gpu_memory", "estimated_host_memory"):
        column = f"{field}_bytes"
        estimates[f"{field}_gib"] = pd.to_numeric(estimates[column], errors="coerce").div(2**30)
    if estimates[[key for key in estimates if key.endswith("_gib")]].notna().any().any():
        metric = st.selectbox("Model estimate", [key for key in estimates if key.endswith("_gib")],
                              format_func=lambda key: LABELS[key])
        points = estimates.dropna(subset=[metric]).assign(record_provenance=lambda df: df["provenance"],
                                                         provenance=lambda df: df["provenance"].where(
                                                             df["provenance"].eq("SYNTHETIC"), "PREDICTED"
                                                         ))
        _try_chart(st, _scatter(points, "size", metric), "capacity")
    else:
        st.caption("Imported benchmark records contain no memory footprint estimates.")
    st.caption("Preflight indicators cover imported problem sizes only. The Memory Capacity page evaluates new configurations.")


def _autotuning_scaling(st, prediction):
    if not prediction:
        st.info("Run Predictive Autotuning to inspect candidate coverage and optimization overhead.")
        return
    data = prediction.model_dump() if hasattr(prediction, "model_dump") else prediction
    search = data.get("search_space") or {}
    _metric_grid(st, [
        ("Initial candidates", _metric(search.get("initial_candidates"))),
        ("Memory evaluated", _metric(search.get("memory_evaluated"))),
        ("Memory eligible", _metric(search.get("memory_eligible"))),
        ("Memory rejected", _metric(search.get("memory_rejected"))),
        ("Candidate rejection records", len(data.get("rejections") or [])),
        ("Predicted candidates", _metric(search.get("predicted_candidates"))),
        ("Ranked candidates", _metric(search.get("ranked_candidates"))),
        ("Memory preflight", _metric(search.get("python_memory_preflight_seconds"), " s")),
        ("Selection and prediction", _metric(search.get("python_selection_and_prediction_seconds"), " s")),
        ("Pre-prediction reduction", _metric(search.get("pre_prediction_search_reduction_percent"), "%")),
        ("Calibration overhead", _metric(search.get("calibration_overhead_s"), " s")),
    ])
    st.caption("Search counts and timings come from the current MGXBench prediction report.")


def scalability(st, frame, prediction=None):
    st.header("Scalability Analysis")
    data = _filters(st, frame, "scalability") if not frame.empty else frame
    mode = st.radio("Scaling analysis", ["Strong", "Weak", "Capacity", "Autotuning"], horizontal=True)
    if mode == "Weak":
        st.caption("The campaign runner aligns N ≈ N₁ p^(1/3) for constant compute work per GPU. "
                   "Holding matrix storage per GPU constant would require a separate capacity study "
                   "including decomposition, replication and communication buffers.")
    if mode in {"Strong", "Weak"}:
        _scaling_figures(st, data, mode.lower())
    elif mode == "Capacity":
        _capacity(st, data)
    else:
        _autotuning_scaling(st, prediction)
