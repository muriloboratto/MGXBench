"""Streamlit entry point for MGXBench Studio."""

from pathlib import Path
import sqlite3
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard.services import prediction
from dashboard.services.history import HistoryStore
from dashboard.services.results import empty_results, load_profiles, load_results
from dashboard.views import analytics, application_advisor, execution, home, optimization, scale_demo, studio


def _execution_configuration(report):
    return {
        **prediction.concrete_configuration(report),
        "platform": report.platform,
        "measurement_protocol": report.best.measurement_protocol,
    }


def _set_preference(name):
    st.session_state[name] = st.session_state[f"_{name}"]


def main() -> None:
    st.set_page_config(page_title="MGXBench Studio", page_icon=":material/memory:", layout="wide",
                       initial_sidebar_state="collapsed")

    try:
        profiles = load_profiles()
    except (OSError, ValueError) as exc:
        st.error(f"Platform profiles could not be loaded. {exc}")
        return

    if not profiles:
        st.error("No HPC platform profiles are available.")
        return

    available_platforms = sorted(profiles)
    initial_platform = "jupiter" if "jupiter" in profiles else available_platforms[0]
    requested_platform = st.query_params.get("platform")
    if requested_platform in profiles:
        initial_platform = requested_platform
    mode = st.session_state.setdefault("studio_mode", studio.OFFLINE)
    platform = st.session_state.get("studio_platform", initial_platform)
    if platform not in profiles:
        platform = initial_platform
    st.session_state["studio_platform"] = platform
    # Save preferences independently of the sidebar widgets, which navigation can reset.
    st.session_state["_studio_mode"] = mode
    st.session_state["_studio_platform"] = platform

    with st.sidebar:
        st.selectbox("Operating mode", studio.MODES, key="_studio_mode",
                     on_change=_set_preference, args=("studio_mode",))
        st.selectbox("Platform", available_platforms, format_func=lambda name: profiles[name].name,
                     key="_studio_platform", on_change=_set_preference, args=("studio_platform",))
        if "studio_results" not in st.session_state:
            try:
                st.session_state["studio_results"] = load_results(ROOT / "experiments")
            except (OSError, ValueError) as exc:
                st.session_state["studio_results"] = empty_results()
                st.session_state["studio_archive_error"] = str(exc)
        if st.session_state.get("studio_archive_error"):
            st.error(st.session_state["studio_archive_error"])
        frame = analytics.import_results(st, st.session_state["studio_results"])
        st.session_state["studio_results"] = frame

    report = st.session_state.get("studio_prediction")
    if report is not None and report.request.platform != platform:
        report = None

    def open_jobs(candidate_report):
        st.session_state[execution.CONFIGURATION_KEY] = _execution_configuration(candidate_report)
        st.session_state.pop(execution.DRAFT_KEY, None)
        st.session_state[execution.PREDICTION_KEY] = candidate_report.model_dump(mode="json")
        st.switch_page(jobs_page)

    def save(candidate_report):
        best = candidate_report.best
        try:
            return HistoryStore().save_experiment(
                configuration=_execution_configuration(candidate_report),
                platform=candidate_report.platform,
                predicted=candidate_report.model_dump(mode="json"),
                prediction_model=best.prediction_model,
                calibration_provenance=candidate_report.calibration_provenance,
                memory_feasibility=best.memory_preflight_estimate.get("memory_capacity_class"),
                cli=prediction.measurement_command(candidate_report),
                software_version=candidate_report.studio_version,
            )
        except sqlite3.Error as exc:
            raise OSError(f"Experimental history could not be written. {exc}") from exc

    def predictive():
        if mode == studio.OFFLINE:
            st.title("Predictive Autotuning")
            optimization.render_ucx_campaigns(platform)
            st.info("Select Predictive Mode to run the calibrated engine, or Live Execution to prepare a job.")
            return
        optimization.render_predictive_autotuning(
            platform, save=save, prepare_job=open_jobs if mode == studio.LIVE else None
        )

    jobs_page = st.Page(lambda: execution.render_jobs(mode, platform), title="SLURM Job Management",
                        url_path="jobs", icon=":material/dns:")

    def open_advisor_job(candidate_report):
        st.session_state["studio_platform"] = candidate_report.platform
        open_jobs(candidate_report)

    advisor_page = st.Page(
        lambda: application_advisor.render(
            platform, profiles, frame, prepare_job=open_advisor_job if mode == studio.LIVE else None,
        ),
        title="Application Advisor", url_path="application-advisor", icon=":material/insights:",
    )
    workspace = st.Page(
        lambda: home.render(
            mode, platform, profiles, available_platforms, frame, save=save,
            prepare_job=open_jobs if mode == studio.LIVE else None,
        ),
        title="Workspace", default=True, icon=":material/memory:",
    )
    navigation = st.navigation({
        "": [workspace],
        "Scientific analytics": [
            st.Page(lambda: analytics.overview(st, frame, profiles), title="Overview",
                    url_path="overview", icon=":material/dashboard:"),
            st.Page(lambda: analytics.platforms(st, profiles, frame), title="HPC Platforms",
                    url_path="platforms", icon=":material/storage:"),
            st.Page(lambda: analytics.performance(st, frame), title="Performance Analytics",
                    url_path="performance", icon=":material/monitoring:"),
            st.Page(lambda: analytics.scalability(st, frame, report), title="Scalability Analysis",
                    url_path="scalability", icon=":material/stacked_line_chart:"),
        ],
        "Intelligent optimization": [
            st.Page(predictive, title="Predictive Autotuning", url_path="autotuning", icon=":material/tune:"),
            st.Page(lambda: optimization.render_memory_capacity(platform), title="Memory Capacity",
                    url_path="memory", icon=":material/memory:"),
            st.Page(lambda: optimization.render_topology(platform, report), title="Topology-Aware Analysis",
                    url_path="topology", icon=":material/hub:"),
            st.Page(lambda: optimization.render_energy_pareto(report, platform=platform), title="Energy and Pareto Optimization",
                    url_path="energy", icon=":material/bolt:"),
            st.Page(lambda: optimization.render_validation(report), title="Prediction Validation",
                    url_path="validation", icon=":material/fact_check:"),
        ],
        "Application intelligence": [advisor_page],
        "Execution management": [
            jobs_page,
            st.Page(execution.render_history, title="Experimental History", url_path="history",
                    icon=":material/history:"),
        ],
        "System": [
            st.Page(lambda: scale_demo.render(mode, platform, open_jobs, frame, advisor_page=advisor_page),
                    title="SCALE Challenge Demo",
                    url_path="scale", icon=":material/slideshow:"),
            st.Page(studio.documentation, title="Documentation", url_path="documentation",
                    icon=":material/menu_book:"),
            st.Page(studio.settings, title="Settings", url_path="settings", icon=":material/settings:"),
            st.Page(studio.about, title="About MGXBench", url_path="about", icon=":material/info:"),
        ],
    }, expanded=True)

    if not navigation.url_path:
        navigation.run()
        return

    sources = set(frame["provenance"].dropna())
    visible_report = st.session_state.get("studio_scale_report") if navigation.url_path == "scale" else report
    if visible_report is not None and visible_report.platform == platform:
        sources.update(item.provenance for item in visible_report.ranking)
    studio.header(mode, profiles[platform].name, " / ".join(sorted(sources)) or "UNAVAILABLE")
    navigation.run()


if __name__ == "__main__":
    main()
