"""Measured objective charts and the four-GPU SUMMA node view."""

from html import escape

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from benchmark import LIBRARY_NAMES

STRATEGY_COLORS = {
    "MMM": "#5b94ff", "YYY": "#f2ac4f", "CCC": "#ad91ff", "XXX": "#43cfe5",
    "NNN": "#38daa9", "WWW": "#f2799b", "SSS": "#c2d858",
}

REPORT_CSS = """
<style>
.sweep-report {background:linear-gradient(130deg,#101a30,#102420); color:#f2f6ff;
  border:1px solid #30445b; border-radius:1.05rem; padding:clamp(1rem,3vw,1.7rem); margin:.4rem 0 1rem;}
.sweep-report small {color:#a8c0d6; font-size:.9rem;}
.sweep-report h3 {color:#f2f6ff; font-size:clamp(1.5rem,3vw,2rem); margin:.4rem 0;}
.sweep-report strong {color:var(--winner);}
.sweep-report p {margin:.35rem 0 0;color:#dbe6f4;}
.sweep-node {position:relative;isolation:isolate;aspect-ratio:2/1;max-width:47rem;margin:.5rem auto;
  overflow:hidden;background:radial-gradient(ellipse at 50% 48%,#1d3045,#10182b 78%);
  border:1px solid #33485c;border-radius:1rem;color:#f2f6ff;min-width:0;}
.sweep-node .chip {position:absolute;z-index:2;transform:translate(-50%,-50%);
  border:1px solid var(--flow);border-radius:.6rem;padding:.5rem .75rem;background:#162337;color:#f2f6ff;
  text-align:center;min-width:5rem;font-weight:700;animation:sweep-compute 4s linear infinite;}
.sweep-node .chip span {display:block;color:#b9cbdc;font-weight:400;font-size:.7rem;}
.sweep-node .diag {position:absolute;width:61.3%;height:1px;background:#48607463;left:19.35%;top:50%;}
.sweep-node .channel {position:absolute;border-radius:1rem;background:#637e96;z-index:1;}
.sweep-node .row-channel {left:22%;width:56%;height:2px;}
.sweep-node .column-channel {top:25%;height:50%;width:2px;}
.sweep-node .channel b {position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);
  z-index:1;padding:.08rem .4rem;border-radius:.35rem;background:#1d3147;color:#d4e1ef;
  white-space:nowrap;font:600 .7rem/1.3 system-ui;}
.sweep-node .channel i {position:absolute;border-radius:1rem;background:var(--flow);opacity:0;
  box-shadow:0 0 .55rem var(--flow);}
.sweep-node .row-channel i {width:17%;height:4px;top:-1px;animation:sweep-row 4s linear infinite;}
.sweep-node .column-channel i {width:4px;height:19%;left:-1px;animation:sweep-col 4s linear infinite;}
.sweep-node.distributed {max-width:54rem;min-height:var(--min-height);aspect-ratio:2.3/1;}
.sweep-node.distributed .host {position:absolute;left:3%;width:94%;border:1px solid #405872;
  border-radius:.7rem;background:#20334e55;}
.sweep-node.distributed .host span {display:block;padding:.28rem .65rem;color:#bfd0e4;font-size:.79rem;}
.sweep-node.distributed .chip {min-width:4rem;padding:.3rem .42rem;}
.sweep-node.distributed .row-channel {left:14%;width:72%;}
.sweep-node.distributed .fabric-label {position:absolute;z-index:2;left:50%;top:50%;
  transform:translate(-50%,-50%);background:#1d3147;border-radius:.35rem;padding:.12rem .48rem;
  white-space:nowrap;font:600 .76rem/1.3 system-ui;color:#dae7f5;}
@keyframes sweep-row {0%{left:10%;opacity:0} 6%{opacity:1} 34%{left:74%;opacity:1} 39%,100%{left:74%;opacity:0}}
@keyframes sweep-col {0%,33%{top:10%;opacity:0} 41%{opacity:1} 67%{top:70%;opacity:1} 73%,100%{top:70%;opacity:0}}
@keyframes sweep-compute {0%,67%,100%{box-shadow:none} 79%,93%{box-shadow:0 0 1rem var(--flow)}}
.sweep-node.paused .chip,.sweep-node.paused .channel i{animation-play-state:paused;}
@media (max-width:560px) {.sweep-node .chip{min-width:3.7rem;padding:.22rem .37rem;font-size:.82rem;}
  .sweep-node .chip span{font-size:.6rem;} .sweep-node .channel b{font-size:.6rem;}}
@media (max-width:390px) {.sweep-node.distributed .chip{min-width:3.05rem;padding:.22rem;}}
@media (prefers-reduced-motion:reduce) {.sweep-node .chip,.sweep-node .channel i{animation:none;}
  .sweep-node .channel{background:var(--flow);}}
</style>
"""


def _difference(value, baseline, name):
    change = 100 * (value / baseline - 1)
    if abs(change) < 0.05:
        return f"{name} unchanged"
    return f"{abs(change):.1f}% {'lower' if change < 0 else 'higher'} {name}"


def advice_banner(objectives, points):
    winner = objectives["recommended"]
    if winner is None:
        st.info("Weighted advice requires usable energy readings for every validated strategy. Time and Pareto remain available.")
        return
    strategy = winner["strategy"]
    baseline = next((point for point in points if point["strategy"] == "MMM"), None)
    comparison = ""
    if baseline and strategy != "MMM" and baseline["gpu_energy_j"] > 0:
        delta = " and ".join((
            _difference(winner["median_s"], baseline["median_s"], "execution time"),
            _difference(winner["gpu_energy_j"], baseline["gpu_energy_j"], "GPU energy"),
        ))
        comparison = f"Against MMM in this run, {strategy} measured {delta}."
    st.html(f"""
        <section class="sweep-report" style="--winner:{STRATEGY_COLORS[strategy]}">
            <small>Measured recommendation</small>
            <h3><strong>{strategy}</strong> · {escape(LIBRARY_NAMES[strategy])}</h3>
            <p>{winner['median_s']:.4g} s · {winner['gpu_energy_j'] / 1000:.4g} kJ ·
                {winner['gpu_seconds']:.4g} GPU-seconds</p>
            <p>{escape(comparison)}</p>
        </section>
    """)


def comparison_table(points, objectives):
    scores = {row["strategy"]: row["weighted_score"] for row in objectives["weighted_rank"]}
    frontier = {row["strategy"] for row in objectives["frontier"]}
    ranked = objectives["recommended"]
    table = pd.DataFrame({
        point["strategy"]: [
            f"{point['median_s']:.5g}", f"{point['gpu_seconds']:.5g}",
            f"{point['gpu_energy_j'] / 1000:.5g}" if point["gpu_energy_j"] is not None else "N/A",
            "On frontier" if point["strategy"] in frontier else "Dominated",
            f"{scores[point['strategy']]:.3f}" if point["strategy"] in scores else "N/A",
        ] for point in points
    }, index=["Median Execution Time (s)", "GPU-seconds", "GPU energy (kJ)", "Pareto frontier", "Weighted score ↓"])
    if ranked:
        color = STRATEGY_COLORS[ranked["strategy"]]
        table = table.style.set_properties(subset=[ranked["strategy"]],
                                           **{"color": color, "background-color": "#19313f", "font-weight": "700"})
    st.dataframe(table, width="stretch", height="auto")


def objective_charts(points, objectives):
    measured = pd.DataFrame([
        {"Strategy": point["strategy"], "Median Execution Time (s)": point["median_s"],
         "GPU-seconds": point["gpu_seconds"],
         "GPU energy (kJ)": point["gpu_energy_j"] / 1000 if point["gpu_energy_j"] is not None else None}
        for point in points
    ])
    left, right = st.columns(2)
    with left:
        st.markdown("**Pareto frontier**")
        figure = px.scatter(measured, x="Median Execution Time (s)", y="GPU-seconds", color="Strategy",
                            text="Strategy", color_discrete_map=STRATEGY_COLORS, height=310)
        frontier = objectives["frontier"]
        if frontier:
            shape = go.Scatter(
                x=[point["median_s"] for point in frontier], y=[point["gpu_seconds"] for point in frontier],
                name="Pareto frontier", mode="lines+markers",
                marker={"symbol": "circle-open", "size": 19, "color": "#b3cada"},
                line={"color": "#b3cada", "dash": "dot", "shape": "hv"}, hoverinfo="skip",
            )
            figure.add_trace(shape)
        figure.update_traces(textposition="top center", selector={"mode": "markers+text"})
        figure.update_layout(showlegend=False, margin={"l": 0, "r": 14, "t": 12, "b": 0})
        st.plotly_chart(figure, width="stretch", key="v2_sweep_pareto")
        st.caption("A fixed GPU count makes GPU-seconds proportional to execution time.")
    with right:
        st.markdown("**GPU energy by strategy**")
        power = measured.dropna(subset=["GPU energy (kJ)"])
        if power.empty:
            st.info("No GPU energy measurements for this dimension.")
        else:
            figure = px.bar(power, x="Strategy", y="GPU energy (kJ)", color="Strategy", height=310,
                            color_discrete_map=STRATEGY_COLORS)
            figure.update_layout(showlegend=False, margin={"l": 0, "r": 14, "t": 12, "b": 0})
            st.plotly_chart(figure, width="stretch", key="v2_sweep_energy")
            st.caption("Energy integrated over the measured GPU windows, including MPI launch and cleanup.")


def node_flow(analysis, objectives, placement):
    if analysis["process_grid"] not in ([2, 2], [2, 4], [4, 4]):
        return
    st.subheader("Compute node flow")
    choices = {
        label: objectives[field] for label, field in (
            ("Weighted advice", "recommended"), ("Minimum time", "time_optimal"),
            ("Minimum energy", "energy_optimal"), ("Pareto", "pareto_balanced"),
        ) if objectives[field] is not None
    }
    selector, controls = st.columns([5, 1])
    selected = selector.radio("Show strategy", list(choices), horizontal=True,
                              format_func=lambda option: f"{option} · {choices[option]['strategy']}", key="v2_sweep_flow")
    paused = controls.toggle("Pause flow", key="v2_sweep_pause")
    st.caption("Illustrated SUMMA sequence · row broadcast → column broadcast → local GEMM. Hardware labels come from the recorded node topology.")
    strategy = choices[selected]["strategy"]
    color = STRATEGY_COLORS[strategy]
    if analysis["process_grid"][1] == 4:
        _distributed_flow(analysis, placement, strategy, color, paused)
        return
    nodes = ("GPU0", "GPU1", "GPU2", "GPU3")
    links = {(link["source"], link["target"]): link["label"] for link in analysis.get("gpu_links", [])}
    link_positions = (
        ("row-channel", "top:25%", 0, 1, "Row"),
        ("row-channel", "top:75%", 2, 3, "Row"),
        ("column-channel", "left:22%", 0, 2, "Column"),
        ("column-channel", "left:78%", 1, 3, "Column"),
    )
    channels = []
    for kind, position, source, target, label in link_positions:
        connection = links.get((nodes[source], nodes[target]))
        title = f"{label} · {connection}" if connection else label
        channels.append(f'<div class="channel {kind}" style="{position}"><b>{escape(title)}</b><i></i></div>')
    models = analysis.get("gpu_models") or []
    model = escape(models[0]) if len(models) == 1 else ""
    chips = [f'<div class="chip" style="top:{top}%;left:{left}%">{name}<span>{model}</span></div>'
             for name, (top, left) in zip(nodes, ((25, 22), (25, 78), (75, 22), (75, 78)))]
    diagonals = "".join(f'<div class="diag" style="transform:rotate({angle}deg)"></div>'
                        for (source, target), angle in (((0, 3), 24), ((1, 2), -24))
                        if (nodes[source], nodes[target]) in links)
    node = analysis.get("node") or "Compute node"
    label = escape(f"{node} · four GPUs · {strategy} · animated logical SUMMA transfers")
    state = " paused" if paused else ""
    st.html(f'<div class="sweep-node{state}" role="img" aria-label="{label}" style="--flow:{color}">'
            f'{diagonals}{"".join(channels)}{"".join(chips)}</div>')
    if links:
        with st.expander("Recorded GPU-to-GPU connections"):
            st.dataframe([{"From": a, "To": b, "Connection": link} for (a, b), link in links.items()],
                         hide_index=True, width="stretch")
            st.caption("NV2 denotes two bonded NVLinks. The animation illustrates the schedule. Runtime transport requires separate diagnostics.")


def _distributed_flow(analysis, placement, strategy, color, paused):
    rows, cols = analysis["process_grid"]
    ranks = placement.get("ranks", {}).get(strategy, [])
    hosts = [{host for _, host, _ in ranks[offset:offset + cols]} for offset in range(0, rows * cols, cols)]
    if len(ranks) != rows * cols or any(len(group) != 1 for group in hosts) or len(set().union(*hosts)) != rows:
        st.info("The archived run does not provide a stable placement for this strategy across the compute nodes.")
        return
    host_names = [next(iter(group)) for group in hosts]
    topology_node = placement.get("topology_node")
    raw_links = analysis.get("gpu_links", [])
    link_labels = {row["label"] for row in raw_links}
    uniform_link = next(iter(link_labels)) if len(raw_links) == 6 and len(link_labels) == 1 else None
    positions = (14, 38, 62, 86)
    boxes = []
    chips = []
    spacing = 100 / rows
    for index, host in enumerate(host_names):
        box_top = index * spacing + 0.08 * spacing
        top = index * spacing + 0.6 * spacing
        boxes.append(f'<div class="host" style="top:{box_top}%;height:{0.8 * spacing}%">'
                     f'<span>{escape(host)} · {cols} GPUs</span></div>')
        row_label = f"Row · {uniform_link}" if host == topology_node and uniform_link else "Row"
        boxes.append(f'<div class="channel row-channel" style="top:{top}%"><b>{escape(row_label)}</b><i></i></div>')
        for left, (rank, _, gpu) in zip(positions, ranks[index * cols:(index + 1) * cols]):
            chips.append(f'<div class="chip" style="top:{top}%;left:{left}%">GPU{gpu}<span>Rank {rank}</span></div>')
    columns = "".join(f'<div class="channel column-channel" style="left:{left}%;'
                      f'top:{0.6 * spacing}%;height:{(rows - 1) * spacing}%"><i></i></div>' for left in positions)
    state = " paused" if paused else ""
    label = escape(f"{', '.join(host_names)} · {rows * cols} GPUs · {strategy} · logical SUMMA transfers")
    st.html(f'<div class="sweep-node distributed{state}" role="img" aria-label="{label}" '
            f'style="--flow:{color};--min-height:{8.5 * rows}rem">'
            f'{"".join(boxes)}{columns}<span class="fabric-label">Inter-node column broadcasts</span>'
            f'{"".join(chips)}</div>')
    if raw_links and topology_node:
        st.caption(f"The saved hardware topology covers {topology_node}. "
                   "The cross-node arrows illustrate the SUMMA column broadcasts.")
        with st.expander(f"Recorded GPU links on {topology_node}"):
            st.dataframe(raw_links, hide_index=True, width="stretch")
