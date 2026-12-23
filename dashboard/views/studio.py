"""Shared Streamlit presentation and documentation pages."""

from pathlib import Path

import streamlit as st

from dashboard import __version__

ROOT = Path(__file__).resolve().parents[2]

OFFLINE = "Offline Analytics"
PREDICTIVE = "Predictive Mode"
LIVE = "Live Execution"
MODES = (OFFLINE, PREDICTIVE, LIVE)


def header(mode: str, platform: str, provenance: str) -> None:
    st.markdown(
        """
        <style>
        .block-container {max-width: 90rem; padding-top: 3.65rem;}
        .studio-banner {
            padding: 1.7rem clamp(1.15rem, 4vw, 2.5rem);
            border-radius: 1rem;
            background: linear-gradient(115deg, #122644, #182b4a 56%, #0b2940);
            border: 1px solid #325375;
            color: #f1f5f9;
        }
        .studio-banner h1 {
            font-size: clamp(2rem, 4vw, 3.3rem);
            margin: 0;
            padding: 0;
            letter-spacing: -0.035em;
            color: #f1f5f9;
        }
        .studio-banner p { margin: .45rem 0 0; color: #d3e3f6; }
        .studio-banner .studio-tagline {
            color: #7dd3fc;
            font-weight: 650;
            font-size: .88rem;
            letter-spacing: .035em;
        }
        [data-testid="stMetric"] {
            border: 1px solid #94a3b84d;
            border-radius: .75rem;
            padding: .75rem 1rem;
        }
        [data-testid="stMetricLabel"] {
            align-items: start;
            min-height: 2.5em;
        }
        [data-testid="stMetricLabel"] p,
        [data-testid="stMetricLabel"] div {
            overflow: visible;
            white-space: normal;
        }
        [data-testid="stMetricValue"] > div {
            font-size: clamp(1.38rem, 1.9vw, 1.8rem);
            overflow-wrap: anywhere;
            white-space: normal;
        }
        </style>
        <header class="studio-banner">
          <h1>MGXBench Studio</h1>
          <p>Intelligent HPC Dashboard</p>
          <p class="studio-tagline">Predict. Optimize. Scale.</p>
        </header>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Studio {__version__}  ·  {mode}  ·  {platform}  ·  {provenance}")


def settings() -> None:
    st.title("Settings")
    st.write("Select Operating mode and Platform in the sidebar. These selections apply to the current session.")
    st.markdown("Switch between dark and light appearance under **Settings** in the Streamlit menu.")
    st.markdown("Install **Kaleido** and a compatible Chrome browser to enable static Plotly export.")
    st.markdown("To add a platform, configure a JSON profile as described in the Developer Guide.")


def documentation() -> None:
    st.title("Documentation")
    docs = ROOT / "dashboard" / "docs"
    options = {
        "User Guide": docs / "USER_GUIDE.md",
        "Developer Guide": docs / "DEVELOPER_GUIDE.md",
        "Architecture": docs / "ARCHITECTURE.md",
        "SCALE Challenge Demo": docs / "SCALE_CHALLENGE_DEMO.md",
        "MGXBench CLI Guide": ROOT / "GUIDE.md",
    }
    selected = st.selectbox("Guide", options)
    path = options[selected]
    if path.is_file():
        raw = path.read_text(encoding="utf-8")
        st.download_button("Download guide", raw, path.name, mime="text/markdown")
        st.markdown(raw)


def about() -> None:
    st.title("About MGXBench")
    st.write(
        "MGXBench benchmarks distributed matrix multiplication across CUDA, MPI, NCCL and "
        "NVSHMEM implementations. Studio uses MGXBench for scientific measurements, "
        "calibrated recommendations and feasibility analysis."
    )
    st.caption(f"MGXBench Studio {__version__} · IEEE/ACM CCGrid 2027 SCALE Challenge")
