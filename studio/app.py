"""MGXBench Studio 2.0 local Streamlit entry point."""

from __future__ import annotations

from base64 import b64encode
from dataclasses import asdict
from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
GITHUB_MARK = b64encode((ROOT / "studio/assets/github-mark.png").read_bytes()).decode("ascii")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from studio import evidence_view, intro, jobs_view, monitor_view, sweep_view, workspace
from studio.history import HistoryStore, studio_home
from studio.platforms import CUSTOM_PLATFORM, PlatformCatalog
from studio.remote import load_profile
from studio.workspace import MODULES, Experiment, navigate


ACCESSIBILITY_STYLES = """
<style>
[data-testid="stCaptionContainer"] {
    opacity: 1;
    color: inherit;
    color: light-dark(#505765, #b9c0cd);
}
[data-testid="stCaptionContainer"] p {color: inherit;}
.stApp button[kind="primary"]:enabled {
    color: #fff;
    background-color: light-dark(#ad2338, #c23b49);
    border-color: light-dark(#ad2338, #c23b49);
}
.stApp button[kind="primary"]:enabled:is(:hover, :focus-visible, :active) {
    background-color: light-dark(#912032, #b53241);
    border-color: light-dark(#912032, #b53241);
}
.stApp :is(button[kind="secondary"], button[kind="tertiary"], a[kind="secondary"]):is(:hover, :focus-visible) {
    color: light-dark(#ad2338, #ff9ca5);
}
.stApp :is(button, a[href], input, textarea, summary, [role="combobox"]):focus-visible,
.stApp label:has(:is(input[type="radio"], input[type="checkbox"]):focus-visible) {
    outline: 2px solid CanvasText;
    outline-offset: 2px;
}
</style>
"""
STYLES = """
<style>
.stMainBlockContainer {max-width: 77rem; padding-top: clamp(3.2rem, 6vw, 4.4rem);}
.v2-header {display:flex; align-items:center; gap:1rem; padding-bottom:1.3rem;
            border-bottom:1px solid color-mix(in srgb, currentColor 15%, transparent);}
.v2-header h1 {font-size:clamp(1.8rem, 4.8vw, 3.1rem); letter-spacing:-.055em; margin:0; padding:0;}
.v2-header p {margin:0; font-size:1.02rem; opacity:.78;}
.v2-header-icon {display:block; font:clamp(2rem, 4vw, 3rem)/1 'Material Symbols Rounded';
                 font-feature-settings:'liga'; color:var(--st-primary-color, #6858d4);}
[class*='st-key-v2_module_'], [class*='st-key-v2_card_'] {border-radius:1.05rem;}
.platform-card-heading {display:flex; align-items:center; justify-content:space-between;
    flex-wrap:wrap; column-gap:.75rem; row-gap:.45rem;}
.platform-card-heading h3 {margin:0; padding:0; font-size:1.4rem;}
.platform-connection {--indicator:#8793a5; display:inline-flex; align-items:center; gap:.42rem;
    padding:.23rem .55rem; border-radius:99rem; font-size:.76rem; line-height:1.3; font-weight:600;
    border:1px solid color-mix(in srgb,var(--indicator) 40%,transparent);
    background:color-mix(in srgb,var(--indicator) 10%,transparent);}
.platform-connection-icon {width:.52rem; height:.52rem; border-radius:50%; background:var(--indicator);}
.platform-connection.connected {--indicator:#22a65f;}
.platform-connection.connecting {--indicator:#578ce2;}
.platform-connection.failed {--indicator:#dd5e59;}
.platform-connection.failed .platform-connection-icon {width:.74rem; height:.74rem;
    text-align:center; color:#fff; font-size:.57rem; line-height:.74rem;}
.platform-connection.failed .platform-connection-icon::before {content:"!";}
.platform-connection.connecting .platform-connection-icon {width:.62rem; height:.62rem; background:transparent;
    border:2px solid color-mix(in srgb,var(--indicator) 30%,transparent); border-top-color:var(--indicator);
    animation:platform-connection-spin .75s linear infinite;}
@keyframes platform-connection-spin {to {transform:rotate(360deg);}}
@media(prefers-reduced-motion:reduce) {.platform-connection-icon {animation:none!important;}}
[class*='st-key-v2_module_'] button {padding-inline:0; text-align:left;}
[class*='st-key-v2_module_'] button > div {justify-content:flex-start;}
[class*='st-key-v2_module_'] button p {font-size:1rem; font-weight:650;}
[class*='st-key-v2_module_'] [data-testid='stIconMaterial'] {color:var(--st-primary-color, #6858d4);}
:is(.st-key-v2_add_platform_button, .st-key-v2_remove_platform_button) button {min-width:2.5rem;}
:is(.st-key-v2_add_platform_button, .st-key-v2_remove_platform_button) button p {
    font-size:1.2rem; line-height:1; font-weight:600;
}
.st-key-v2_configuration_summary p {margin:0;}
[data-testid='stSidebarContent'] [role='radiogroup'] {gap:.5rem;}
@media(max-width:640px) {.v2-header {gap:.7rem;} .v2-header-icon {font-size:2rem;}}
</style>
"""
MODES = ("LIVE", "REPLAY", "LOCAL")
DIRECT_VIEWS = {"workspace": "Workspace", "live": "Live Monitoring", "jobs": "Remote Jobs",
                "experiments": "Experiments", "sweep": "Sweep & Advice"}


def _initial_profile(platform: str) -> dict:
    custom = studio_home() / "profiles" / f"{platform}.yaml"
    profile = asdict(load_profile(platform, custom if custom.is_file() else None))
    profile["username"] = profile.pop("ssh_username", "")
    profile["port"] = profile.pop("ssh_port", None)
    return profile


def _validate(request) -> tuple | None:
    st.session_state.pop("v2_validated_request", None)
    st.session_state.pop("v2_validation", None)
    details = jobs_view.validate(request)
    if not details.get("scheduler_validated") or not details.get("cli_verified"):
        st.warning("The remote checks did not approve this configuration for submission.")
        st.json(details, expanded=False)
        return None
    st.session_state["v2_validated_request"] = request
    st.session_state["v2_validation"] = details
    return request, details


def _home(mode, platform, profile, connections, catalog, platforms, hidden) -> None:
    st.html('<header class="v2-header"><span class="v2-header-icon" aria-hidden="true">memory</span>'
            '<div><h1>MGXBench</h1><p>HPC Intelligence</p></div></header>')
    title, actions = st.columns((3, 2), vertical_alignment="center")
    title.subheader("Platforms")
    with actions.container(horizontal=True, horizontal_alignment="right"):
        if st.button("+", help="Add platform", key="v2_add_platform_button"):
            workspace.add_platform(catalog, hidden)
        if st.button("−", help="Remove platform", disabled=not platforms,
                     key="v2_remove_platform_button"):
            workspace.remove_platform(catalog, platforms, platform)
    cards = st.container()
    connect_requested = False
    if platform is None:
        st.info("Add a platform to configure a cluster connection.")
    else:
        connected = (connections.get(platform) or {}).get("state") == "CONNECTED"
        with st.container(horizontal=True):
            connect_requested = st.button("Connect", disabled=mode != "LIVE", key="v2_connect")
            st.button("Disconnect", disabled=mode != "LIVE" or not connected, key="v2_disconnect",
                      on_click=connections.pop, args=(platform, None))
    visible_connections = {**connections, platform: {"state": "CONNECTING"}} if connect_requested else connections
    with cards:
        workspace.platform_cards(platform, mode, visible_connections, platforms)
    if connect_requested:
        connections[platform] = jobs_view.connect(profile)
        st.rerun()
    connection = connections.get(platform) or {}
    discovery = connection.get("details") if mode == "LIVE" else None
    if connection.get("error") and mode == "LIVE":
        st.error(connection["error"])
        st.caption("Authenticate using OpenSSH in your terminal. Connection settings accept your authenticated SSH control socket.")
    if discovery:
        with st.expander("Remote discovery"):
            st.json(discovery, expanded=False)
    workspace.module_cards()


def _remote_jobs(store, mode: str, experiment: Experiment, profile: dict, connections: dict, platform_name: str) -> None:
    if mode != "LIVE":
        st.info("Select LIVE mode to validate and submit a remote job.")
        return
    platform = experiment.platform
    if st.button("Connect to Platform", key="v2_connect_jobs"):
        with st.spinner("Opening the SSH connection and querying the scheduler…"):
            connections[platform] = jobs_view.connect(profile)
    connection = connections.get(platform) or {}
    if connection.get("error"):
        st.error(connection["error"])
    if connection.get("details"):
        with st.expander("Remote discovery"):
            st.json(connection["details"], expanded=False)
    recommended = st.session_state.get("v2_recommended_draft") or {}
    forecast = recommended.get("forecast") or {}
    if forecast.get("request", {}).get("platform") != platform:
        forecast = {}
    candidate = forecast.get("best")
    if candidate:
        st.info(f"Reviewing the recorded forecast for N = {candidate['size']:,} on {candidate['ranks']} GPUs.")
        experiment = Experiment(platform, candidate["ranks"], candidate["size"], forecast["request"]["objective"])
        if st.button("Configure a job manually"):
            st.session_state.pop("v2_recommended_draft", None)
            st.rerun()
    else:
        experiment = workspace.experiment_configuration(experiment, connection.get("details"), profile)
        if experiment is not None:
            st.session_state[f"v2_experiment_{platform}"] = experiment
    request = None
    if experiment is not None:
        workspace.experiment_summary(experiment, platform_name)
        try:
            request = jobs_view.make_request(experiment, profile, candidate)
            if not candidate:
                request = jobs_view.job_options(request)
        except jobs_view.ERRORS as error:
            request = None
            st.info(f"Configure the remote environment in Settings. {error}")
    if request is not None:
        st.caption("Allocation preflight uses the strict memory policy. The script runs a memory check before timed repetitions.")
        has_validation = st.session_state.get("v2_validated_request") == request
        if st.button("Validate Configuration", type="primary", key="v2_validate_jobs"):
            try:
                has_validation = _validate(request) is not None
            except jobs_view.ERRORS as error:
                has_validation = False
                st.error(str(error))
        if has_validation:
            with st.expander("Validation checks", expanded=True):
                st.json(st.session_state["v2_validation"], expanded=False)
            if st.button("Generate SLURM script", key="v2_generate_script"):
                st.session_state["v2_job_draft"] = (request, jobs_view.draft_key(), forecast or None)
        draft = st.session_state.get("v2_job_draft")
        if has_validation and draft and draft[0] == request and draft[2] == (forecast or None):
            jobs_view.render_draft(store, request, draft[1], prediction=forecast or None)
    st.subheader("Job Management")
    record = jobs_view.selected_job(store, platform, key="v2_jobs_list")
    if record is not None:
        jobs_view.render_actions(store, record)
        st.button("Open Live Monitoring", on_click=_open_job_monitor, args=(record["id"],), key="v2_monitor_jobs")


def _open_job_monitor(experiment_id: str) -> None:
    st.session_state["v2_job"] = experiment_id
    st.session_state.pop("v2_live_job", None)
    navigate("Live Monitoring")


def _settings(platform, platform_name, profile, profiles, connections, catalog) -> None:
    st.subheader(f"{platform_name} connection profile")
    st.caption("Authenticate in OpenSSH. The app uses your SSH agent or an existing control socket.")
    previous = jobs_view.profile_editor(platform, profile)
    if previous != profile:
        if CUSTOM_PLATFORM.fullmatch(platform):
            catalog.save_profile(platform, previous)
            st.success("Platform settings saved.")
        else:
            profiles[platform] = previous
            st.success("Connection settings updated for this session.")
        connections.pop(platform, None)
        st.session_state.pop("v2_validated_request", None)
    with st.expander("Appearance"):
        st.write("Use the Streamlit menu → Settings → Theme to select Light, Dark, or System preference.")
    guide = ROOT / "docs/studio_v2/SCALE_CHALLENGE_DEMO.md"
    if guide.is_file():
        st.download_button("Download SCALE Challenge guide", guide.read_bytes(), guide.name, "text/markdown")


def main() -> None:
    st.set_page_config(page_title="MGXBench", page_icon=":material/memory:", layout="wide",
                       initial_sidebar_state="expanded")
    st.html(ACCESSIBILITY_STYLES)
    requested_section = DIRECT_VIEWS.get(st.query_params.get("view"))
    if not st.session_state.get("v2_intro_seen"):
        if not requested_section and not st.query_params.get("job"):
            intro.render()
            return
        intro.dismiss()
    st.html(STYLES + f"""
<style>
.st-key-v2_github a {{
    gap: 1ch;
}}
.st-key-v2_github a::before {{
    content: "";
    flex: none;
    width: 1rem;
    height: 1rem;
    background-color: currentColor;
    mask: url("data:image/png;base64,{GITHUB_MARK}") center / contain no-repeat;
}}
</style>
""")
    profiles = st.session_state.setdefault("v2_profiles", {})
    connections = st.session_state.setdefault("v2_connections", {})
    try:
        catalog = PlatformCatalog()
        platforms, hidden = catalog.entries()
        platform = st.session_state.get("v2_platform", "sdumont")
        if platform not in platforms:
            platform = next(iter(platforms), None)
        st.session_state["v2_platform"] = platform
        details = platforms.get(platform)
        profile = {}
        if platform is not None:
            if CUSTOM_PLATFORM.fullmatch(platform):
                profile = {**catalog.profile(platform), "gpu_model": details.gpu_model}
            else:
                if platform not in profiles:
                    profiles[platform] = _initial_profile(platform)
                profile = profiles[platform]
    except jobs_view.ERRORS as error:
        st.error(f"Unable to load the platform catalog or connection profile. {error}")
        return
    next_section = st.session_state.pop("v2_next_section", None)
    if next_section:
        navigate(next_section)
    if "v2_section" not in st.session_state:
        navigate(requested_section or "Workspace")
    if platform is None:
        navigate("Workspace")
    with st.sidebar:
        st.markdown("**MGXBench**")
        mode = st.selectbox("Operating mode", MODES, key="v2_mode")
        section = st.radio("Navigation", ("Workspace", *MODULES), key="v2_section", disabled=platform is None,
                           format_func=lambda item: f":material/{MODULES[item][0] if item in MODULES else 'dashboard'}: {item}")
        with st.container(key="v2_github"):
            st.link_button("GitHub", "https://github.com/muriloboratto/MGXBench")
        st.caption(f"{mode} · {details.name}" if details else mode)
    if section == "Workspace":
        _home(mode, platform, profile, connections, catalog, platforms, hidden)
        return
    st.title(section)
    st.caption(f"{mode} · {details.name}")
    experiment = st.session_state.get(f"v2_experiment_{platform}", Experiment(platform, profile.get("gpus", 4), 8192, "pareto"))
    discovery = (connections.get(platform) or {}).get("details") if mode == "LIVE" else None
    try:
        store = HistoryStore()
        if section == "Settings":
            _settings(platform, details.name, profile, profiles, connections, catalog)
        elif section == "Remote Jobs":
            _remote_jobs(store, mode, experiment, profile, connections, details.name)
        elif section == "Sweep & Advice":
            sweep_view.render(store, mode, experiment, profile, discovery, details.name)
        elif section == "Live Monitoring":
            if mode == "LIVE":
                monitor_view.render_live(store, platform)
            elif mode == "REPLAY":
                monitor_view.render_replay(store, platform)
            else:
                st.info("Select REPLAY to inspect recorded telemetry or LIVE to monitor a remote job.")
        elif section == "Predictive Autotuning":
            options = workspace.gpu_choices(platform, discovery, profile.get("partition", ""))
            evidence_view.render_autotuning(store, experiment, mode, options, details.gpu_model or None, details.name)
        elif section == "Pareto Analysis":
            evidence_view.render_pareto(store, experiment)
        elif section == "Experiments":
            evidence_view.render_experiments(store, platform, mode)
    except jobs_view.ERRORS as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
