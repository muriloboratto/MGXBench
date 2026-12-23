"""Prototype-inspired landing workspace with the existing scientific views."""

from html import escape
from pathlib import Path
from textwrap import dedent

import streamlit as st

from dashboard import __version__
from dashboard.services.prediction import PredictionRequest, calibration_locations, calibrations, predict
from dashboard.views import analytics, optimization
from dashboard.views.studio import OFFLINE

SECTIONS = ("Autotuning", "Memory", "Performance", "Pareto")
GPU_COUNTS = (1, 4, 8, 16)
MEMORY_NAMES = {"explicit": "Explicit", "managed": "Managed", "unified": "Unified", "auto": "Auto"}
OBJECTIVES = {
    "time": "Minimize execution time",
    "gpu-seconds": "Minimize GPU-seconds",
    "energy": "Minimize estimated energy",
    "pareto": "Explore the Pareto frontier",
}
STYLES = """
<style>
.stMainBlockContainer:has(.st-key-studio_home) {
    max-width: 76rem;
    padding-top: clamp(3.9rem, 4.4vw, 4.2rem);
}
.st-key-studio_home {
    background: var(--st-background-color, #0b1220);
    border: 1px solid color-mix(in srgb, #94a3b8 20%, transparent);
    border-radius: 1.55rem;
    padding: clamp(1rem, 3vw, 2.05rem);
}
.st-key-studio_home .home-heading {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding-bottom: 1.45rem;
    border-bottom: 1px solid color-mix(in srgb, #94a3b8 29%, transparent);
}
.st-key-studio_home .home-identity {
    display: flex;
    align-items: center;
    gap: 1rem;
    min-width: 0;
}
.st-key-studio_home .home-identity h1 {
    padding: 0;
    margin: 0;
    font-size: clamp(1.75rem, 4vw, 2.65rem);
    line-height: 1.15;
    letter-spacing: -.035em;
    overflow-wrap: anywhere;
}
.st-key-studio_home .home-subtitle {margin: .35rem 0 0; color: #94a3b8;}
.st-key-studio_home .home-tagline {margin: .15rem 0 0; color: #38bdf8;}
.st-key-studio_home .home-chip {
    color: #38bdf8;
    font-family: "Material Symbols Rounded";
    font-size: clamp(2.2rem, 5vw, 3.45rem);
    line-height: 1;
    font-feature-settings: "liga";
    flex: none;
}
.st-key-studio_home .home-mode {
    border-radius: 2rem;
    background: color-mix(in srgb, #94a3b8 20%, transparent);
    padding: .28rem .8rem;
    font-size: .93rem;
    white-space: nowrap;
}
.st-key-studio_home [data-testid="stSelectbox"] .react-aria-ComboBox > [role="group"] {
    border-radius: 2rem;
}
.st-key-home_section [role="radiogroup"] {gap: .35rem; flex-wrap: wrap;}
.st-key-home_section button[data-variant="segmented_control"] {
    margin: 0;
    padding: .45rem .95rem;
    border: 1px solid transparent;
    border-radius: 2rem;
    background: transparent;
}
.st-key-home_section button[data-selected="true"] {
    background: color-mix(in srgb, #94a3b8 22%, transparent);
    color: var(--st-text-color, #f1f5f9);
}
.st-key-home_section button:focus-visible, .st-key-home_gpus button:focus-visible {
    outline: 2px solid #38bdf8;
    outline-offset: 2px;
}
.st-key-home_gpus button[data-variant="pills"] {padding: .27rem .78rem;}
.st-key-studio_home :is([data-testid="stWidgetLabel"], [data-testid="stRadio"], [data-testid="stButtonGroup"]) p {
    font-size: clamp(.9rem, 1.2vw, 1.06rem);
}
.st-key-studio_home .home-cards {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: .8rem;
    margin-bottom: .65rem;
}
.st-key-studio_home .home-card {
    background: var(--st-secondary-background-color, #172235);
    border-radius: .8rem;
    padding: .85rem 1rem;
}
.st-key-studio_home .home-card small {
    display: block;
    color: var(--st-text-color, #f1f5f9);
    opacity: .78;
    font-size: .91rem;
}
.st-key-studio_home .home-card strong {
    display: block;
    margin-top: .35rem;
    font-size: clamp(1.07rem, 2.2vw, 1.48rem);
    overflow-wrap: anywhere;
}
@media (max-width: 550px) {
    .st-key-studio_home .home-heading {align-items: flex-start; flex-wrap: wrap;}
    .st-key-studio_home .home-identity {gap: .65rem;}
    .st-key-studio_home .home-cards {gap: .4rem;}
    .st-key-studio_home .home-card {padding: .6rem .4rem;}
    .st-key-studio_home .home-card strong {font-size: clamp(.76rem, 3.4vw, .94rem);}
}
</style>
"""


def _header(mode, platform_name):
    badge = "Simulation" if mode == OFFLINE else mode
    st.markdown(
        STYLES + dedent(f"""
        <header class="home-heading">
            <div class="home-identity">
                <span class="home-chip" aria-hidden="true">memory</span>
                <div>
                    <h1>MGXBench Studio</h1>
                    <p class="home-subtitle">Intelligent HPC Dashboard</p>
                    <p class="home-tagline">Predict. Optimize. Scale.</p>
                </div>
            </div>
            <span class="home-mode">{escape(badge)}</span>
        </header>
        """),
        unsafe_allow_html=True,
    )
    st.caption(f"Studio {__version__} · {mode} · {platform_name}")


def _set_platform():
    st.session_state["studio_platform"] = st.session_state["home_platform"]


def _hardware(profile, models):
    capacity = profile.hardware.get("GPU memory in calibration (MiB)")
    if capacity is None:
        recorded = {record["signature"].get("memory_mib") for record in models}
        if len(recorded) == 1:
            capacity = next(iter(recorded))
    hbm = f"{float(capacity) / 1024:g} GiB" if isinstance(capacity, (int, float)) and capacity > 0 else "Unavailable"
    accelerator = profile.hardware.get("Accelerator") or profile.gpu_model or "Unavailable"
    cards = (("Architecture", accelerator), ("HBM / GPU", hbm), ("Precision", "FP64"))
    st.markdown(
        '<div class="home-cards">' + "".join(
            f'<div class="home-card"><small>{label}</small><strong>{escape(str(value))}</strong></div>'
            for label, value in cards
        ) + "</div>",
        unsafe_allow_html=True,
    )


def _autotuning(platform, size, models, save, prepare_job):
    ranks = st.pills("GPU candidates", GPU_COUNTS, selection_mode="multi", key="home_gpus",
                     format_func=lambda value: f"{value} GPU" if value == 1 else f"{value} GPUs")
    memory = st.selectbox("Memory mode", MEMORY_NAMES, format_func=MEMORY_NAMES.__getitem__, key="home_memory")
    objective = st.radio("Optimization objective", OBJECTIVES, format_func=OBJECTIVES.__getitem__,
                         key="home_objective")
    locations = calibration_locations(platform)
    calibration = None
    if len(locations) > 1:
        calibration = st.selectbox(
            "Calibration campaign", [None, *locations[1:]], key=f"home_calibration_{platform}",
            format_func=lambda path: Path(path).name.replace("-", " ") if path else "Default platform models",
        )
    power = None
    if objective == "energy":
        power = st.number_input("Assumed GPU power (W per GPU)", min_value=1.0, value=None,
                                help="Enter a power assumption to estimate GPU energy.", key="home_power")

    if not models:
        st.caption("No calibration is available for this platform. Memory and archived performance are available independently.")
    if st.button("Rank calibrated candidates", width="stretch", type="primary", key="home_run"):
        if not ranks:
            st.warning("Select at least one GPU count.")
            return
        if objective == "energy" and power is None:
            st.warning("Enter an assumed GPU power to rank candidates by estimated energy.")
            return
        request = PredictionRequest(platform=platform, size=size, ranks=tuple(ranks),
                                    memory=memory, objective=objective, gpu_power_w=power, calibration=calibration)
        with st.spinner("Screening and ranking the calibrated search space…"):
            st.session_state["studio_prediction"] = predict(request)

    report = st.session_state.get("studio_prediction")
    if (report is None or report.platform != platform or report.request.size != size
            or set(report.request.ranks) != set(ranks) or report.request.memory != memory
            or report.request.objective != objective or report.request.gpu_power_w != power
            or report.request.calibration != calibration):
        return
    optimization.render_prediction(report, key_prefix="home_prediction")
    if report.best:
        optimization.prediction_actions(report, save=save, prepare_job=prepare_job)


def render(mode, platform, profiles, platform_options, frame, *, save, prepare_job):
    models = calibrations(platform)
    platform_records = frame[frame["platform"].eq(platform)]
    available_sizes = {int(value) for value in platform_records["size"].dropna() if value > 0}
    available_sizes.update(size for model in models for size in model["calibrated_sizes"])
    sizes = sorted(available_sizes | {4096, 8192, 16384, 32768})

    st.session_state["home_platform"] = platform
    for key, initial in (("home_gpus", list(GPU_COUNTS)), ("home_memory", "explicit"),
                         ("home_objective", "time"), ("home_power", None)):
        st.session_state[key] = st.session_state.get(key, initial)

    previous_size = st.session_state.get("home_size", 32768)
    st.session_state["home_size"] = previous_size if previous_size in sizes else 32768

    with st.container(key="studio_home"):
        _header(mode, profiles[platform].name)
        active = st.segmented_control("Workspace section", SECTIONS, default=SECTIONS[0],
                                      key="home_section", label_visibility="collapsed") or SECTIONS[0]
        platform_col, size_col = st.columns(2)
        platform_col.selectbox("HPC Platform", platform_options, key="home_platform",
                               format_func=lambda name: profiles[name].name, on_change=_set_platform)
        size = size_col.selectbox("Matrix dimension (N)", sizes, format_func=lambda value: f"{value:,}", key="home_size")
        _hardware(profiles[platform], models)

        if active == "Autotuning":
            _autotuning(platform, size, models, save, prepare_job)
        elif active == "Memory":
            memory = st.session_state["home_memory"]
            optimization.render_memory_capacity(
                platform, initial_size=size, initial_memory=memory if memory != "auto" else "explicit",
                key_prefix="home_memory_capacity",
            )
        elif active == "Performance":
            records = platform_records[platform_records["size"].eq(size)]
            if records.empty:
                st.header("Performance Analytics")
                st.info(f"No archived records for {profiles[platform].name} at N = {size:,}.")
            else:
                analytics.performance(st, records)
        else:
            report = st.session_state.get("studio_prediction")
            comparable = report is not None and report.platform == platform and report.request.size == size
            optimization.render_energy_pareto(report if comparable else None, platform=platform, size=size)
