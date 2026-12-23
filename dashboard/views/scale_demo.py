"""Guided SCALE Challenge walkthrough using the repository's archived calibration."""

import hashlib
from pathlib import Path

import plotly.express as px
import pandas as pd
import streamlit as st

from autotuning.predictive import load_model
from dashboard.services.prediction import PredictionRequest, calibrations, predict
from dashboard.services.results import STRATEGY_COLORS
from dashboard.views import optimization
from dashboard.views.studio import LIVE, ROOT

STEPS = (
    "Problem definition", "Configuration space", "Memory preflight", "Predictive autotuning",
    "Intelligent decision", "Multi-objective optimization", "Execution", "Scientific validation",
)


def training_evidence(report) -> pd.DataFrame:
    """Return only the archived training samples for the selected candidate."""
    if report.best is None:
        return pd.DataFrame()
    best = report.best
    file = Path(best.calibration_file)
    expected = report.calibration_provenance.get(best.calibration_file, {}).get("sha256")
    if not expected or hashlib.sha256(file.read_bytes()).hexdigest() != expected:
        raise ValueError("The archived calibration changed since the prediction.")
    model = load_model(file)
    records = []
    for candidate in model["candidates"]:
        if any(candidate.get(field) != getattr(best, field)
               for field in ("library", "grid_rows", "grid_cols", "summa_bk")):
            continue
        for observation in candidate["measurements"]:
            if observation.get("median_s") is not None:
                records.append({
                    "N": observation["size"],
                    "Median time (s)": observation["median_s"],
                    "Provenance": "MEASURED · calibration training",
                    "Source": str(file),
                })
    return pd.DataFrame.from_records(records)


def _configure(platform):
    models = calibrations(platform)
    if not models:
        st.info("Archived calibration is unavailable for this platform. Select SDumont or configure a compatible model.")
        return None
    ranks = sorted({model["ranks"] for model in models})
    with st.form("scale_problem"):
        size = int(st.number_input("Matrix dimension N", min_value=1, value=3328, step=32))
        selected_ranks = st.multiselect("GPU candidates", ranks, default=ranks)
        decomposition = st.selectbox("Decomposition", ("2d", "1d", "auto"))
        objective = st.selectbox("Objective", ("time", "gpu-seconds", "energy", "pareto"))
        power = float(st.number_input("Assumed GPU power (W)", min_value=0.0, value=0.0, step=10.0,
                                     help="Provide an assumption to enable energy estimates. Zero leaves power unavailable."))
        submitted = st.form_submit_button("Run archived prediction", type="primary")
    if submitted:
        if not selected_ranks:
            st.warning("Select at least one calibrated GPU count.")
            return None
        return PredictionRequest(platform=platform, size=size, ranks=tuple(selected_ranks),
                                 decomposition=decomposition, objective=objective, gpu_power_w=power or None)
    return None


def _observations(frame, platform):
    if frame is None or frame.empty:
        return
    archive = frame[
        frame["platform"].eq(platform)
        & frame["record_type"].eq("campaign")
        & frame["status"].eq("COMPLETE")
        & frame["time_s"].notna()
    ]
    if archive.empty:
        return
    st.subheader("Archived workbook observations")
    sizes = sorted(archive["size"].dropna().unique())
    if not sizes:
        return
    size = st.selectbox("Recorded matrix dimension N", sizes, format_func=lambda value: f"{value:,.0f}")
    points = archive[archive["size"].eq(size)].sort_values("ranks")
    figure = px.scatter(
        points, x="ranks", y="time_s", color="library", symbol="provenance", facet_col="decomposition",
        color_discrete_map=STRATEGY_COLORS, hover_data=["source", "source_sheet", "source_row", "source_sha256"],
        labels={"ranks": "GPUs", "time_s": "Workbook time (s)", "library": "Strategy",
                "provenance": "Provenance", "decomposition": "Decomposition"},
    )
    figure.update_xaxes(tickvals=sorted(points["ranks"].dropna().unique()))
    st.plotly_chart(figure)
    st.caption("Workbook observations are historical. Independent forecast metrics require a matching signed protocol "
               "and disjoint allocation evidence.")


def _validation_step(report, frame, platform):
    _observations(frame, platform)
    if report is not None:
        try:
            evidence = training_evidence(report)
        except (OSError, ValueError) as exc:
            st.warning(f"Calibration source is unavailable. {exc}")
        else:
            if not evidence.empty:
                figure = px.scatter(evidence, x="N", y="Median time (s)", color="Provenance",
                                    hover_data=["Source"], title="Archived training observations")
                st.plotly_chart(figure)
    optimization.render_validation(report)
    guide = ROOT / "dashboard/docs/SCALE_CHALLENGE_DEMO.md"
    st.download_button("Download demo guide", guide.read_bytes(), guide.name, mime="text/markdown")


def render(mode, platform, open_jobs, frame=None, *, advisor_page=None) -> None:
    st.title("From Problem Specification to Intelligent HPC Execution")
    st.caption("SCALE Challenge 2027 · archived calibration replay")
    if advisor_page and st.button("Open the Application Advisor demonstration"):
        st.session_state["application_advisor_section"] = "SCALE Demo"
        st.switch_page(advisor_page)
    step = st.select_slider("Demonstration step", STEPS)
    report = st.session_state.get("studio_scale_report")
    if report is not None and report.request.platform != platform:
        report = None

    if step == STEPS[0]:
        request = _configure(platform)
        if request is not None:
            st.session_state.pop("studio_scale_report", None)
            report = None
            try:
                with st.spinner("Evaluating the archived calibration…"):
                    report = predict(request)
                st.session_state["studio_scale_report"] = report
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(str(exc))
        if report is not None:
            st.write(f"N = {report.request.size:,} · {report.request.objective}")
        return

    if step == STEPS[-1]:
        _validation_step(report, frame, platform)
        return
    if report is None:
        st.info("Run an archived prediction in Problem definition to continue.")
        return

    if step == STEPS[1]:
        st.subheader("Configuration space")
        st.json(report.search_space, expanded=True)
        if report.ranking:
            st.write("Eligible strategies", ", ".join(sorted({item.library for item in report.ranking})))
            st.write("Eligible decompositions", ", ".join(sorted({item.decomposition for item in report.ranking})))
            st.write("Eligible memory modes", ", ".join(sorted({item.memory for item in report.ranking})))
    elif step == STEPS[2]:
        st.subheader("Reported memory feasibility")
        for item in report.ranking:
            with st.expander(f"{item.library} · {item.ranks} GPU · {item.memory}"):
                st.json(item.memory_preflight_estimate)
        if report.rejections:
            st.json(report.model_dump(mode="json")["rejections"])
    elif step == STEPS[3] or step == STEPS[4]:
        optimization.render_prediction(report, key_prefix="scale")
    elif step == STEPS[5]:
        objectives = ("time", "gpu-seconds", "energy", "pareto")
        objective = st.selectbox("Change optimization objective", objectives,
                                 index=objectives.index(report.request.objective))
        power = st.number_input("Assumed GPU power (W)", min_value=0.0,
                                value=float(report.request.gpu_power_w or 0), step=10.0)
        if st.button("Recompute with selected objective"):
            try:
                request = PredictionRequest.model_validate({
                    **report.request.model_dump(), "objective": objective, "gpu_power_w": power or None,
                })
                report = predict(request)
                st.session_state["studio_scale_report"] = report
                st.rerun()
            except (OSError, ValueError) as exc:
                st.error(str(exc))
        optimization.render_energy_pareto(report)
    elif step == STEPS[6]:
        st.subheader("Prepare a real experiment")
        if mode == LIVE and report.best is not None:
            if st.button("Review SLURM job"):
                open_jobs(report)
        else:
            st.info("A selected configuration and Live Execution are required to review a job.")

