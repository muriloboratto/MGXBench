"""Experimental evidence, calibrated recommendations, and Pareto views."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from studio.knowledge import PredictionRequest, measurement_rows, pareto_rows, prediction_validation, recommend_similar
from studio.monitor_view import display
from studio.workspace import POLICIES, Experiment, navigate


def _export(label: str, value, filename: str) -> None:
    st.download_button(label, json.dumps(value, indent=2, allow_nan=False) + "\n", filename, "application/json")


def _candidate(point: dict, objective: str, *, measured: bool) -> None:
    st.caption(f"{'MEASURED' if measured else 'PREDICTED'} · {point['platform']} · N = {point['size']:,}"
               f" · {POLICIES[objective]}")
    st.write(f"**{point['ranks']} GPUs** · {point.get('decomposition', 'N/A').upper()} · {point.get('library', 'N/A')}"
             f" · {point.get('compute_backend', 'N/A')} · {point.get('memory', 'N/A')}")
    for column, title, data, unit in zip(st.columns(4),
        ("Execution time", "Throughput", "GPU-seconds", "GPU energy"),
        (point.get("seconds"), point.get("predicted_gflops") or point.get("gflops"),
         point.get("gpu_seconds"), point.get("gpu_energy_j")), (" s", " GFLOP/s", " GPU·s", " J")):
        column.metric(title, display(data, unit), border=True)
    if point.get("prediction_model"):
        st.caption(f"Model · {point['prediction_model']}")
    if point.get("prediction_interval_s"):
        st.caption(f"Prediction interval (s) · {point['prediction_interval_s']}")


def _open_recommended_job(recommendation: dict) -> None:
    st.session_state["v2_recommended_draft"] = recommendation
    navigate("Remote Jobs")


def render_autotuning(store, experiment: Experiment, mode: str, options: tuple[int, ...], gpu_model: str | None) -> None:
    st.subheader("Similar Workload Recommendation")
    if not options:
        st.info("No GPUs are eligible in the selected partition.")
        return
    initial = st.session_state.pop("v2_target_size", None)
    if initial is not None:
        st.session_state["v2_prediction_size"] = initial
    first, second, third = st.columns(3)
    target = int(first.number_input("Target matrix size", min_value=1, max_value=2**31 - 1,
                                    value=experiment.size if "v2_prediction_size" not in st.session_state else None,
                                    step=1, key="v2_prediction_size") or experiment.size)
    default_budget = max((count for count in options if count <= experiment.ranks), default=options[0])
    budget = second.selectbox("GPU budget", options, index=options.index(default_budget))
    objective = third.selectbox("Policy", POLICIES, index=list(POLICIES).index(experiment.objective),
                                format_func=POLICIES.__getitem__)
    with st.expander("Calibration inputs"):
        calibration = st.text_input("Local calibration file or directory", help="Uses the repository models by default.")
        topology = st.text_input("Local topology profile", help="Optional topology JSON recorded on the target platform.")
        energy = st.text_input("Local energy profile", help="Optional measured GPU power profile for energy forecasts.")
    request = PredictionRequest(
        platform=experiment.platform, size=target, ranks=tuple(count for count in options if count <= budget),
        objective=objective, calibration=calibration or None, topology_metrics=topology or None,
        energy_metrics=energy or None, gpu_model=gpu_model,
    )
    if st.button("Predict best configuration", type="primary", key="v2_predict_target"):
        with st.spinner("Checking measurements and compatible calibration coverage…"):
            st.session_state["v2_recommendation"] = (request, recommend_similar(request, store.search(platform=request.platform)))
    cached = st.session_state.get("v2_recommendation")
    if not cached or cached[0] != request:
        return
    recommendation = cached[1]
    st.subheader("Recommended Configuration")
    status = recommendation["status"].replace("_", " ").title()
    st.write(f"**{status}** · {recommendation['reason']}")
    forecast = recommendation.get("forecast") or {}
    candidate = forecast.get("best") or recommendation.get("best_measured")
    if candidate:
        _candidate(candidate, objective, measured=not forecast)
    for limitation in recommendation.get("limitations", []):
        st.caption(limitation)
    alternatives = forecast.get("ranking", [])[1:] or recommendation.get("alternatives", [])
    if alternatives:
        with st.expander("Compare alternatives"):
            fields = ("ranks", "decomposition", "library", "seconds", "gpu_seconds", "gpu_energy_j", "data_origin")
            st.dataframe([{key: row.get(key) for key in fields} for row in alternatives], hide_index=True)
    with st.expander("Supporting evidence"):
        evidence = ((candidate or {}).get("calibration_evidence") or recommendation.get("evidence")
                    or recommendation.get("related_measurements"))
        if evidence:
            st.json(evidence, expanded=False)
        else:
            st.caption("N/A")
        if forecast.get("timestamp_utc"):
            st.caption(f"Forecast timestamp · {forecast['timestamp_utc']}")
    _export("Export recommendation", recommendation, f"{experiment.platform}-{target}-recommendation.json")
    if mode == "LIVE" and forecast.get("best"):
        st.button("Run recommended configuration", on_click=_open_recommended_job, args=(recommendation,))


def render_pareto(store, experiment: Experiment) -> None:
    records = measurement_rows(store.search(platform=experiment.platform))
    cached = st.session_state.get("v2_recommendation")
    if cached and cached[0].platform == experiment.platform:
        forecast = cached[1].get("forecast") or {}
        records.extend(forecast.get("ranking", []))
    points = pareto_rows(records)
    if not points:
        st.info("Retrieve a validated result or request a supported forecast to generate a frontier.")
        return
    choices = {row["comparison_cohort"]: row for row in points}
    cohort = st.selectbox("Comparable workload", choices,
                          format_func=lambda key: f"{choices[key]['data_origin']} · N = {choices[key]['size']:,} · {key}")
    rows = [row for row in points if row["comparison_cohort"] == cohort]
    fields = ("ranks", "library", "seconds", "gpu_seconds", "gpu_energy_j", "classification", "data_origin")
    df = pd.DataFrame({key: row.get(key) for key in fields} for row in rows)
    fig = px.scatter(df, x="seconds", y="gpu_seconds", color="classification", hover_data=["ranks", "library"],
                     labels={"seconds": "Time (s)", "gpu_seconds": "GPU-seconds", "classification": "Pareto classification"})
    st.plotly_chart(fig, width="stretch")
    st.dataframe(df, hide_index=True)
    _export("Export Pareto cohort", rows, f"{experiment.platform}-{cohort}-pareto.json")


def _saved_result(store, platform) -> None:
    records = {record["id"]: record for record in store.search(platform=platform) if record.get("measured")}
    if not records:
        st.caption("No retrieved measurements for this platform.")
        return
    selected = st.selectbox("Retrieved job", records,
                            format_func=lambda key: f"{records[key].get('job_id') or key[:8]} · {records[key]['timestamp']}")
    record = records[selected]
    st.caption(f"{'MEASURED' if record.get('measurement_validated') else 'UNVERIFIED'} · Run {record['measured'].get('run_id') or 'N/A'}"
               f" · Source revision {record.get('remote_git_commit') or 'N/A'}")
    if record.get("measurement_validation_error"):
        st.warning(record["measurement_validation_error"])
    for location in record.get("result_locations") or []:
        st.caption(location)
    if record.get("live_events_location"):
        telemetry = Path(record["live_events_location"])
        if telemetry.is_file():
            st.download_button("Export recorded telemetry", telemetry.read_bytes(), telemetry.name, "application/x-ndjson")
    if record.get("energy"):
        with st.expander("GPU energy evidence"):
            st.json({key: value for key, value in record["energy"].items() if key != "series"}, expanded=False)
    points = measurement_rows([record])
    if points:
        fields = ("platform", "size", "ranks", "library", "seconds", "gpu_seconds", "data_origin", "source_sha256")
        st.dataframe([{key: item.get(key) for key in fields} for item in points], hide_index=True)
    recommendation = record.get("predicted")
    if recommendation and (recommendation.get("forecast") or recommendation.get("best")):
        with st.expander("Prediction versus measurement", expanded=True):
            frozen = recommendation if recommendation.get("forecast") else {"forecast": recommendation}
            comparison = prediction_validation(frozen, record)
            st.json(comparison)
            _export("Export prediction validation", comparison, f"{selected}-prediction-validation.json")
    _export("Export experiment evidence", record, f"{selected}-experiment.json")


def _local_report() -> None:
    source = st.file_uploader("Open a local benchmark report", type=["json", "csv"], key="v2_local_report")
    if source is None:
        return
    try:
        if Path(source.name).suffix.lower() == ".csv":
            rows = pd.read_csv(source)
        else:
            report = json.loads(source.getvalue())
            if not isinstance(report, dict) or not isinstance(report.get("results"), list):
                raise ValueError("Expected an MGXBench JSON report with a results array.")
            rows = report["results"]
        st.caption(f"LOCAL · {source.name} · Imported evidence")
        st.dataframe(rows, hide_index=True)
    except (ValueError, TypeError) as error:
        st.error(str(error))


def legacy_analytics(platform: str) -> None:
    legacy = Path(__file__).resolve().parents[1] / "dashboard"
    if not (legacy / "app.py").exists():
        return
    with st.expander("Legacy Studio analytics"):
        view = st.selectbox("Analytics view", ("Select a view", "Overview", "HPC Platforms", "Performance Analytics",
                                                "Scalability Analysis", "Memory Capacity", "Topology-Aware Analysis",
                                                "Application Advisor", "Prediction Validation"))
        if view == "Select a view":
            return
        try:
            from dashboard.services.results import load_profiles, load_results
            from dashboard.views import analytics, application_advisor, optimization

            profiles = load_profiles()
            frame = load_results(legacy.parent / "experiments")
            actions = {
                "Overview": lambda: analytics.overview(st, frame, profiles),
                "HPC Platforms": lambda: analytics.platforms(st, profiles, frame),
                "Performance Analytics": lambda: analytics.performance(st, frame),
                "Scalability Analysis": lambda: analytics.scalability(st, frame, None),
                "Memory Capacity": lambda: optimization.render_memory_capacity(platform),
                "Topology-Aware Analysis": lambda: optimization.render_topology(platform, None),
                "Application Advisor": lambda: application_advisor.render(platform, profiles, frame),
                "Prediction Validation": lambda: optimization.render_validation(None),
            }
            actions[view]()
        except (ImportError, OSError, ValueError) as error:
            st.error(str(error))


def render_experiments(store, platform: str, mode: str) -> None:
    if mode == "LOCAL":
        _local_report()
    _saved_result(store, platform)
    if mode == "LOCAL":
        legacy_analytics(platform)
