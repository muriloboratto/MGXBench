"""Animated welcome screen for MGXStudio."""

from collections import Counter
from math import atan2, cos, degrees, hypot, pi, sin
from time import monotonic

import streamlit as st

INTRO_SECONDS = 10

STYLE = """
<style>
body:has(.intro) .stMainBlockContainer {max-width:72rem; padding-top:clamp(3.5rem,9vh,7rem);}
body:has(.intro) :is([data-testid="stSidebar"], [data-testid="stExpandSidebarButton"]) {display:none;}
.intro {--cyan:#73eedb; position:relative; overflow:hidden; isolation:isolate;
    display:grid; grid-template-columns:1fr 1fr; align-items:center; gap:clamp(1.5rem,4vw,3.4rem);
    min-height:30rem; padding:clamp(1.5rem,5vw,4rem); color:#f3fbff;
    border:1px solid #294853; border-radius:1.5rem;
    background:radial-gradient(ellipse at 80% 40%,#193545 0%,transparent 62%),
               linear-gradient(135deg,#101d32,#0d2028 80%);}
.intro::before {content:""; position:absolute; inset:0; z-index:-1; opacity:.33;
    background:linear-gradient(#35555d55 1px,transparent 1px),
               linear-gradient(90deg,#35555d55 1px,transparent 1px); background-size:26px 26px;
    mask-image:linear-gradient(100deg,transparent 22%,#000 100%);}
.intro h1 {margin:0; padding:0; line-height:1.03; color:#f3fbff; font-size:clamp(2.6rem,6vw,5.8rem);
    letter-spacing:-.065em; font-weight:750;}
.intro h1 span {display:block; margin-top:.75rem; color:var(--cyan); font-size:.48em; letter-spacing:-.035em;}
.intro-caption {display:flex; align-items:center; gap:.65rem; color:#b4c9d3; margin:1.5rem 0 0;
    font:500 clamp(.69rem,1vw,.89rem)/1.4 ui-monospace,monospace;}
.intro-caption::before {content:""; flex:0 0 clamp(.8rem,2vw,1.5rem); height:1px; background:var(--cyan);}
.intro-copy {animation:intro-title 1.3s cubic-bezier(.18,.66,.3,1) .9s both;}
.intro-graph {position:relative; isolation:isolate; margin:0 auto; width:100%; max-width:28rem;
    aspect-ratio:1; background:radial-gradient(circle at center,#45a5d326 0,transparent 62%);}
.intro-graph::before,.intro-graph::after {content:""; position:absolute; border-radius:50%; z-index:-1;}
.intro-graph::before {inset:5%; border:1px dashed #84bfc23a;}
.intro-graph::after {inset:16%; border:1px solid #7db0cf20;}
.intro-node {position:absolute; z-index:2; left:var(--x); top:var(--y);
    width:var(--diameter); aspect-ratio:1; border-radius:50%; background:var(--color);
    transform:translate(-50%,-50%); box-shadow:0 0 13px var(--color);
    animation:intro-node 1.15s ease-out var(--delay) both;}
.intro-edge {position:absolute; z-index:1; left:var(--x); top:var(--y); width:var(--length); height:1px;
    transform:rotate(var(--angle)); transform-origin:left center;
    background:linear-gradient(90deg,var(--from),var(--to));
    animation:intro-edge 1.25s ease-out var(--delay) both;}
.intro-signal {position:absolute; width:22%; height:2px; top:-.5px; left:0; border-radius:1rem;
    background:linear-gradient(90deg,transparent,#fff); box-shadow:0 0 6px #7bedeb;
    animation:intro-signal 3.25s ease-in-out var(--signal-delay) both;}
@keyframes intro-node {
    0% {opacity:.2;transform:translate(-50%,-50%) scale(.55);}
    55% {opacity:1;transform:translate(-50%,-50%) scale(1.35);}
    100% {opacity:.95;transform:translate(-50%,-50%) scale(1);}
}
@keyframes intro-edge {
    0% {opacity:.04;}
    50% {opacity:.84;}
    100% {opacity:var(--rest);}
}
@keyframes intro-signal {
    0% {opacity:0;left:0;}
    24%,75% {opacity:1;}
    100% {opacity:0;left:78%;}
}
@keyframes intro-title {
    from {opacity:.14;transform:translateY(12px);}
    to {opacity:1;transform:translateY(0);}
}
@media (max-width:760px) {
    .intro {min-height:0; grid-template-columns:1fr;}
    .intro-graph {max-width:24rem;}
}
@media (prefers-reduced-motion:reduce) {
    .intro *, .intro-graph::before, .intro-graph::after {animation:none!important;}
    .intro-edge {opacity:var(--rest);}
    .intro-signal {display:none;}
}
</style>
"""

COMMUNITIES = ("#79efcf", "#7ed3ff", "#b9a0ff")
NODE_COUNT = 27
COMMUNITY_SIZE = NODE_COUNT // len(COMMUNITIES)


def _graph_markup() -> str:
    colors = [COMMUNITIES[node // COMMUNITY_SIZE] for node in range(NODE_COUNT)]
    positions = [
        (50 + 40.5 * cos(angle), 50 + 40.5 * sin(angle))
        for angle in (2 * pi * node / NODE_COUNT - pi / 2 for node in range(NODE_COUNT))
    ]
    links = [(node, (node + 1) % NODE_COUNT) for node in range(NODE_COUNT)]
    links += [(node, (node + 3) % NODE_COUNT) for node in range(0, NODE_COUNT, 2)]
    chords = [(0, 11), (2, 19), (3, 14), (5, 22), (7, 17), (8, 24), (9, 21),
              (10, 25), (12, 23), (13, 20), (16, 26), (18, 1), (21, 6), (24, 4)]
    degree = Counter(node for link in links + chords for node in link)
    edges = []
    for index, (source, target) in enumerate(links + chords):
        x, y = positions[source]
        target_x, target_y = positions[target]
        dx, dy = target_x - x, target_y - y
        is_chord = index >= len(links)
        signal = '<i class="intro-signal"></i>' if is_chord else ""
        edges.append(
            f'<span class="intro-edge" style="--x:{x:.3f}%;--y:{y:.3f}%;'
            f'--length:{hypot(dx, dy):.3f}%;--angle:{degrees(atan2(dy, dx)):.3f}deg;'
            f'--from:{colors[source]};--to:{colors[target]};--rest:{0.25 if is_chord else 0.32};'
            f'--delay:{0.4 + 0.19 * source:.3f}s;--signal-delay:{2.2 + 0.35 * (index - len(links)):.3f}s">'
            f'{signal}</span>'
        )
    nodes = [
        f'<span class="intro-node" style="--x:{x:.3f}%;--y:{y:.3f}%;--color:{colors[index]};'
        f'--diameter:{0.88 + 0.26 * degree[index]:.2f}%;--delay:{0.17 * index:.3f}s"></span>'
        for index, (x, y) in enumerate(positions)
    ]
    return "".join(edges + nodes)


def render() -> None:
    st.session_state.setdefault("v2_intro_started", monotonic())
    st.html(STYLE + f"""
<section class="intro" aria-label="MGXStudio opening animation">
    <div class="intro-copy">
        <h1>MGXStudio<span>Dashboard 2.0</span></h1>
        <p class="intro-caption">Scale . Prediction . Optimization</p>
    </div>
    <figure class="intro-graph" aria-hidden="true">{_graph_markup()}</figure>
</section>
""")
    with st.container(horizontal=True, horizontal_alignment="right"):
        st.button("Enter Workspace", type="primary", icon=":material/arrow_forward:",
                  key="v2_intro_enter", on_click=dismiss)
    _auto_enter()


def dismiss() -> None:
    st.session_state["v2_intro_seen"] = True
    st.session_state.pop("v2_intro_started", None)


@st.fragment(run_every=INTRO_SECONDS)
def _auto_enter() -> None:
    started = st.session_state.get("v2_intro_started")
    if started is not None and monotonic() - started >= INTRO_SECONDS:
        dismiss()
        st.rerun()
