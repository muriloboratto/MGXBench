"""Topology evidence, logical placement, communication groups and interactive figures."""

from collections import Counter
from functools import lru_cache
from hashlib import sha256
from html import escape
from itertools import product
from math import ceil, prod
from pathlib import Path
import json
import re
import tarfile

import plotly.graph_objects as go

from application_advisor.workloads import stencil_distribution
from autotuning.topology import load_topology_metrics, topology_for_calibration
from dashboard.components.advisor_performance import ACCENT, AMBER, GREEN, MUTED
from dashboard.services.prediction import ROOT
from dashboard.services.results import site_allocations

UNVERIFIED = "Physical connectivity has not been verified for this placement."
STRATEGIES = {
    "MMM": "Blocking host-buffer MPI", "YYY": "Nonblocking host-buffer MPI",
    "CCC": "Blocking CUDA-aware MPI", "XXX": "Nonblocking CUDA-aware MPI",
    "NNN": "NCCL", "WWW": "Blocking NVSHMEM GET", "SSS": "Stream-ordered NVSHMEM GET",
}


def topology_sources(platform):
    keys = ("sdumont", "jureca", "jupiter") if platform == "AUTO" else (platform,)
    return {str(folder / "metrics.json"): (folder, allocation)
            for key in keys for folder, allocation in site_allocations(ROOT / "experiments", "topology", key)
            if (folder / "metrics.json").is_file()}


def placement(row, signature=None):
    """Use recorded occupancy when available. Rank ordering remains inferred."""
    signature = signature or {}
    ranks, nodes, capacity = (row.get(key) for key in ("ranks", "nodes", "ranks_per_node"))
    if not all(type(value) is int and value > 0 for value in (ranks, nodes)):
        return [], "Node allocation unknown"
    if capacity is None and nodes == 1:
        capacity = ranks
    if not capacity or not nodes <= ranks <= nodes * capacity:
        return [], "Per-node allocation unknown"
    raw = (signature.get("rank_placement") or {}).get("SLURM_TASKS_PER_NODE", "")
    counts = []
    if raw and re.fullmatch(r"\d+(?:\(x\d+\))?(?:,\d+(?:\(x\d+\))?)*", raw):
        for amount, repeat in re.findall(r"(\d+)(?:\(x(\d+)\))?", raw):
            counts.extend([int(amount)] * min(nodes + 1, int(repeat or 1)))
    known = len(counts) == nodes and sum(counts) == ranks and all(0 < n <= capacity for n in counts)
    if not known:
        counts = []
        remaining = ranks
        for i in range(nodes):
            count = min(capacity, remaining - (nodes - i - 1))
            counts.append(count)
            remaining -= count
    cursor = 0
    mapping = []
    for node, count in enumerate(counts, 1):
        mapping.extend({"rank": cursor + slot, "node": node, "slot": slot} for slot in range(count))
        cursor += count
    title = "Recorded occupancy · inferred contiguous rank order" if known else "Configured capacity · inferred occupancy and rank order"
    return mapping, title


def _int(value):
    return int(value) if value is not None and str(value).isdigit() else None


def match_probe(row, signature, allocation, metrics):
    """Require an exact calibration signature and a compatible communication scope."""
    if not signature or not signature.get("id") or allocation.get("platform") != row["platform"]:
        return None
    if (signature["id"] != row.get("calibration_signature")
            or _int(allocation.get("ranks")) != row.get("ranks")
            or _int(allocation.get("nodes")) != row.get("nodes")
            or _int(signature.get("ranks")) != row.get("ranks")
            or _int(signature.get("slurm_nodes")) != row.get("nodes")
            or _int(signature.get("gpus_per_node")) != row.get("ranks_per_node")
            or signature.get("decomposition") != row.get("decomposition")):
        return None
    coefficient = (topology_for_calibration(metrics, signature) or {}).get(row.get("strategy"))
    if not coefficient or not coefficient.get("source"):
        return None
    axes = coefficient.get("summa_sequential")
    if axes and tuple(row.get("grid") or ()) != (axes["grid_rows"], axes["grid_cols"]):
        return None
    return coefficient


def parse_gpu_matrix(text):
    lines = [line.split() for line in re.sub(r"\x1b\[[0-9;]*m", "", text).splitlines() if line.strip()]
    if not lines:
        return [], {}, []
    ids = [token for token in lines[0] if re.fullmatch(r"(?:GPU|NIC)\d+", token)]
    allowed = {"SYS", "NODE", "PHB", "PXB", "PIX", "SOC"}
    links, numa = [], {}
    for line in lines[1:]:
        if len(line) < len(ids) + 1 or line[0] not in ids:
            continue
        start = ids.index(line[0])
        for i, link in enumerate(line[1:len(ids) + 1]):
            if i > start and (link in allowed or re.fullmatch(r"NV\d+", link)):
                links.append((line[0], ids[i], link))
        if line[0].startswith("GPU") and len(line) > len(ids) + 2 and line[len(ids) + 2].isdigit():
            numa[line[0]] = int(line[len(ids) + 2])
    return ids, numa, links


@lru_cache(maxsize=32)
def _physical(archive, modified, expected_hash, binary_hash, ranks, nodes, capacity, decomposition):
    """Extract the signed local topology matrix without exposing host names, UUIDs or PCI addresses."""
    if not expected_hash:
        return None
    try:
        with tarfile.open(archive) as reports:
            for member in reports:
                if (not member.isfile() or not member.name.endswith("/benchmark.json")
                        or f"/{decomposition}/" not in member.name or member.size > 20 * 1024**2):
                    continue
                document = json.load(reports.extractfile(member))
                env, args = document["environment"], document["command_args"]
                text = env.get("gpu_topology")
                alloc = env.get("allocation", {})
                if (not isinstance(text, str) or sha256(text.encode()).hexdigest() != expected_hash
                        or env.get("binaries", {}).get(f"mm_{decomposition}") != binary_hash
                        or args.get("ranks") != ranks or _int(alloc.get("SLURM_NNODES")) != nodes
                        or _int(alloc.get("SLURM_GPUS_ON_NODE")) != capacity
                        or not any(item.get("validated") for item in document.get("results", []))):
                    continue
                ids, numa, links = parse_gpu_matrix(text)
                if not ids:
                    continue
                memory = {f"GPU{int(item['index'])}": int(item["memory_mib"])
                          for item in env.get("gpu_inventory", [])
                          if _int(item.get("index")) is not None and _int(item.get("memory_mib")) is not None}
                return {"ids": ids, "numa": numa, "links": links, "memory": memory, "sha256": expected_hash}
    except (OSError, ValueError, KeyError, tarfile.TarError):
        return None
    return None


def evidence_for(row, advice, selected_metrics=None):
    index = row.get("forecast")
    report = advice.forecasts[index] if index is not None else None
    signed = report.calibration_provenance.get(row.get("calibration_file"), {}) if report else {}
    signature = signed.get("signature") or {}
    # The predictor uses this exact signature for hardware, software, binary and recorded rank placement.
    sources = topology_sources(row["platform"])
    selected = selected_metrics or (report.request.topology_metrics if report else None)
    result = {"signature": signature, "probe": None, "physical": None, "selected": bool(selected)}
    for path, (folder, allocation) in sources.items():
        if selected and Path(path) != Path(selected):
            continue
        if (not signature or _int(allocation.get("ranks")) != row.get("ranks")
                or _int(allocation.get("nodes")) != row.get("nodes")):
            continue
        try:
            job_model = json.loads((folder / f"{row['decomposition']}.json").read_bytes())
            if job_model.get("signature") != signature:
                continue
            coefficient = match_probe(row, signature, allocation, load_topology_metrics(path))
            if coefficient:
                result["probe"] = coefficient
            archive = folder / "calibration-reports.tar.gz"
            if archive.is_file():
                result["physical"] = _physical(archive, archive.stat().st_mtime_ns,
                                               signature.get("local_topology_sha256"), signature.get("binary_sha256"), row["ranks"],
                                               row["nodes"], row.get("ranks_per_node"), row["decomposition"])
            if result["physical"] or result["probe"]:
                break
        except (OSError, ValueError, KeyError):
            continue
    return result


def workload(row, descriptor, mapping):
    ranks = row.get("ranks")
    if not ranks:
        return []
    rank_to_node = {entry["rank"]: entry["node"] for entry in mapping}
    grid = row.get("grid")
    entries = [{"Rank": r, "Node": rank_to_node.get(r)} for r in range(ranks)]
    if descriptor.application.adapter == "mgxbench_fp64_gemm" and descriptor.problem.n:
        n = descriptor.problem.n
        if row.get("decomposition") == "2d" and grid and len(grid) == 2 and prod(grid) == ranks:
            p, q = grid
            for entry in entries:
                rr, cc = divmod(entry["Rank"], q)
                entry.update({"Process coordinates": (rr, cc), "Local C block": f"{n//p} × {n//q}",
                              "C rows": f"{rr*n//p}–{(rr+1)*n//p-1}", "C columns": f"{cc*n//q}–{(cc+1)*n//q-1}",
                              "C block bytes": 8 * (n//p) * (n//q), "FLOPs": row.get("work_per_gpu")})
                if row.get("summa_bk"):
                    panel = min(row["summa_bk"], n)
                    entry.update({"A panel (maximum)": f"{n//p} × {panel}",
                                  "B panel (maximum)": f"{panel} × {n//q}"})
        elif row.get("decomposition") == "1d":
            block = n // ranks
            for entry in entries:
                start = entry["Rank"] * block
                entry.update({"Local C block": f"{block} × {n}", "C rows": f"{start}–{start+block-1}",
                              "C block bytes": 8 * block * n, "FLOPs": row.get("work_per_gpu")})
    elif descriptor.application.adapter == "distributed_3d_stencil" and grid and len(grid) == 3:
        try:
            geometry = stencil_distribution(descriptor, ranks, grid)
        except (ValueError, TypeError):
            return entries
        for entry, part in zip(entries, geometry["partitions"]):
            entry.update(part)
    return entries


def phase(label, groups=(), root=None, kind="group"):
    return {"name": label, "groups": groups, "root": root, "kind": kind}


def phases(row, descriptor):
    ranks = row.get("ranks") or 0
    local = phase("Local computation", kind="compute")
    if ranks <= 1:
        return [local]
    strategy = row.get("strategy")
    grid = row.get("grid")
    if descriptor.application.adapter == "mgxbench_fp64_gemm" and strategy in STRATEGIES:
        library = STRATEGIES[strategy]
        if strategy == "MMM" and row.get("decomposition") == "1d" and row.get("effective_memory") == "unified":
            library = "Blocking MPI · direct unified buffers"
        if row.get("decomposition") == "2d" and grid and len(grid) == 2 and prod(grid) == ranks:
            rows, cols = grid
            label = "GET" if strategy in ("WWW", "SSS") else "broadcast"
            return [phase(f"A panels · SUMMA row {label} · {library}",
                          [range(i*cols, (i+1)*cols) for i in range(rows)], root="first"),
                    phase(f"B panels · SUMMA column {label} · {library}",
                          [range(i, ranks, cols) for i in range(cols)], root="first"), local]
        group = (range(ranks),)
        if strategy == "SSS":
            return [phase("A rows initialized locally", kind="compute"),
                    phase("B chunks · NVSHMEM GET from rank 0", group, root="first"),
                    local, phase("C rows remain distributed", kind="compute")]
        a = {"NNN": "broadcast", "WWW": "GET from rank 0"}.get(strategy, "scatter")
        b = "GET from rank 0" if strategy == "WWW" else "chunked broadcast" if strategy in ("YYY", "XXX") else "broadcast"
        c = {"NNN": "allgather", "WWW": "GET by rank 0"}.get(strategy, "gather to rank 0")
        return [phase(f"A · {a} · {library}", group, root="first"),
                phase(f"B · {b} · {library}", group, root="first"), local,
                phase(f"C · {c} · {library}", group, root=None if strategy == "NNN" else "first")]
    pattern = descriptor.communication.pattern
    if pattern == "halo_exchange" and descriptor.application.adapter == "distributed_3d_stencil" and grid and len(grid) == 3:
        coordinates = list(product(*(range(size) for size in grid)))
        index = {point: i for i, point in enumerate(coordinates)}
        pairs = set()
        for rank, pos in enumerate(coordinates):
            for axis, size in enumerate(grid):
                target = list(pos)
                if size == 1 or (pos[axis] == size - 1 and descriptor.boundary_conditions != "periodic"):
                    continue
                target[axis] = (pos[axis] + 1) % size
                pairs.add(tuple(sorted((rank, index[tuple(target)]))))
        return [phase("Halo exchange · logical neighbors", sorted(pairs), kind="pair"), local]
    if pattern in {"broadcast", "allreduce", "allgather", "reducescatter", "alltoall", "point_to_point", "halo_exchange"}:
        # Without an application schedule the descriptor gives the operation only.
        return [phase(f"Declared {pattern.replace('_', ' ')} · participants unspecified", kind="unknown"), local]
    return [local]


def communication_scope(phases_, mapping):
    nodes = {row["rank"]: row["node"] for row in mapping}
    active = [group for item in phases_ for group in item["groups"] if len(group) > 1]
    if not nodes or not active:
        return "No multi-rank groups represented"
    cross = sum(len({nodes.get(rank) for rank in group}) > 1 for group in active)
    return f"{len(active) - cross} within-node groups · {cross} cross-node groups (illustrative placement)"


def _canvas(title, *, height=410):
    fig = go.Figure()
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0B1220", plot_bgcolor="#172235",
                      height=height, title=title, showlegend=False, dragmode="pan",
                      margin={"l": 12, "r": 12, "t": 65, "b": 125})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return fig


def _overlay(points, step, color):
    lines_x, lines_y, participants, roots = [], [], {}, set()
    drawn = set()
    for group in step["groups"]:
        if len(group) <= 1:
            continue
        visible = [rank for rank in group if rank in points]
        for rank in visible:
            participants[rank] = points[rank]
        if step["root"] == "first" and group[0] in points:
            root = group[0]
            roots.add(root)
            pairs = ((root, rank) for rank in visible if rank != root)
        elif step["kind"] == "pair" and len(visible) == 2:
            pairs = (visible,)
        else:
            pairs = ()
        for a, b in pairs:
            pair = tuple(sorted((points[a], points[b])))
            (x0, y0), (x1, y1) = pair
            if pair in drawn or pair[0] == pair[1]:
                continue
            drawn.add(pair)
            lines_x.extend((x0, x1, None))
            lines_y.extend((y0, y1, None))
    if step["kind"] == "compute":
        participants = points
    locations = {xy: "circle-open" for xy in participants.values()}
    locations.update({points[rank]: "diamond-open" for rank in roots})
    return [
        go.Scatter(x=lines_x, y=lines_y, mode="lines", line={"color": color, "dash": "dot", "width": 2},
                   hoverinfo="skip", name="Logical groups"),
        go.Scatter(x=[xy[0] for xy in locations], y=[xy[1] for xy in locations], mode="markers",
                   marker={"symbol": list(locations.values()),
                           "size": 29, "color": color, "line": {"width": 2}}, hoverinfo="skip", name="Phase"),
    ]


def topology_figure(row, mapping, placement_label, steps, *, expanded=False, start_node=1, focus_rank=0,
                    selected_phase=0, animate=True, recommended=False, overlays=True, process_grid=False):
    count = row.get("nodes")
    title = f"{escape(row['platform'])} · {row.get('ranks') or 'Unknown'} GPUs · {count or 'unknown'} nodes"
    if recommended:
        title += " · Recommended"
    fig = _canvas(title)
    points, summaries = {}, []
    border = GREEN if recommended else ACCENT
    if process_grid and row.get("grid") and len(row["grid"]) == 2:
        _, cols = row["grid"]
        for rank in range(focus_rank, min(focus_rank + 64, row.get("ranks") or 0)):
            rr, cc = divmod(rank, cols)
            points[rank] = (cc % 16 * 1.1, -(rr * ceil(cols / 16) + cc // 16) * 1.1)
    elif mapping:
        grouped = {}
        per_node = max(Counter(entry["node"] for entry in mapping).values())
        limit = 1 if expanded and (count > 4 or per_node > 16) else 4 if expanded else 24
        for item in mapping:
            if start_node <= item["node"] < start_node + limit:
                grouped.setdefault(item["node"], []).append(item)
        for index, (node, entries) in enumerate(grouped.items()):
            cols = 4 if expanded else 6
            width, height = ((5.8, 4.6) if expanded else (2.8, 1.5))
            x, y = index % cols * (width + 0.4), -(index // cols) * (height + 0.6)
            fig.add_shape(type="rect", x0=x, x1=x+width, y0=y-height, y1=y,
                          line={"color": border, "width": 1.35}, fillcolor="#172235", layer="below")
            summaries.append((x+width/2, y-0.45, f"Node {node} · {len(entries)} GPU" + ("s" if len(entries) != 1 else "")))
            if expanded:
                first = focus_rank if limit == 1 or count == 1 else 0
                for pos, item in enumerate(entries[first:first+16]):
                    points[item["rank"]] = (x+0.75+(pos % 4)*1.4, y-1.2-(pos//4)*0.85)
            else:
                for item in entries:
                    points[item["rank"]] = (x+width/2, y-1.0)
    if summaries:
        xs, ys, names = zip(*summaries)
        fig.add_scatter(x=xs, y=ys, text=names, mode="text", hoverinfo="skip", textfont={"size": 13})
    rank_map = {item["rank"]: item for item in mapping}
    if points and (expanded or process_grid):
        fig.add_scatter(x=[xy[0] for xy in points.values()], y=[xy[1] for xy in points.values()],
                        text=[f"R{rank}" for rank in points], mode="markers+text", textposition="bottom center",
                        marker={"symbol": "square", "color": border, "size": 12},
                        hovertext=[f"MPI rank {rank}<br>Node {rank_map[rank]['node']} · logical GPU slot {rank_map[rank]['slot']}"
                                   if rank in rank_map else f"MPI rank {rank} · node unknown" for rank in points],
                        hovertemplate="%{hovertext}<extra></extra>")
    elif points:
        fig.add_scatter(x=[xy[0] for xy in set(points.values())], y=[xy[1] for xy in set(points.values())],
                        mode="markers", marker={"symbol": "square", "color": border, "size": 11}, hoverinfo="skip")
    else:
        fig.add_annotation(text="Recorded GPU-to-node geometry unavailable", x=0.5, y=0.55,
                           xref="paper", yref="paper", showarrow=False)
    fig.add_annotation(text=f"{escape(placement_label)}<br>{UNVERIFIED}", x=0, y=1.01, xref="paper",
                       yref="paper", xanchor="left", yanchor="bottom", showarrow=False, font={"color": MUTED, "size": 11})
    if points and overlays:
        def traces(step):
            return _overlay(points, step, GREEN if step["kind"] == "compute" else AMBER)
        first_trace = len(fig.data)
        for trace in traces(steps[selected_phase]):
            fig.add_trace(trace)
        if animate and len(steps) > 1:
            frame_names = [str(i) for i in range(len(steps))]
            fig.frames = [go.Frame(name=name, data=traces(step), traces=[first_trace, first_trace+1])
                          for name, step in zip(frame_names, steps)]
            def animate_args(names, duration):
                return [names, {"frame": {"duration": duration, "redraw": False},
                                "transition": {"duration": 0}, "mode": "immediate"}]
            fig.update_layout(
                updatemenus=[{"type": "buttons", "direction": "right", "x": 0, "y": -0.25,
                              "buttons": [{"label": f"Start {speed}", "method": "animate",
                                           "args": animate_args(frame_names, duration)}
                                          for speed, duration in (("0.5×", 1800), ("1×", 900), ("2×", 450))]
                              + [{"label": "Pause", "method": "animate", "args": animate_args([None], 0)},
                                 {"label": "Reset", "method": "animate", "args": animate_args(["0"], 0)}]}],
                sliders=[{"active": selected_phase, "x": 0.02, "len": 0.96, "y": -0.04,
                          "currentvalue": {"prefix": "Phase "}, "steps": [
                              {"label": step["name"].split(" · ")[0], "method": "animate",
                               "args": animate_args([name], 0)} for name, step in zip(frame_names, steps)]}],
            )
        fig.add_annotation(text="Algorithmic illustration · animation duration is illustrative", x=1, y=1.01,
                           xref="paper", yref="paper", xanchor="right", yanchor="bottom", showarrow=False,
                           font={"color": AMBER, "size": 11})
    return fig


def physical_figure(evidence):
    fig = _canvas("Measured local connectivity · archived reference node", height=360)
    devices = evidence["ids"]
    gpu = [name for name in devices if name.startswith("GPU")]
    nic = [name for name in devices if name.startswith("NIC")]
    positions = {name: (i, 1) for i, name in enumerate(gpu)}
    positions.update({name: (i + 0.5, 0) for i, name in enumerate(nic)})
    for left, right, link in evidence["links"]:
        x0, y0 = positions[left]
        x1, y1 = positions[right]
        same_row = y0 == y1
        mid = (y0+y1)/2 + ((x1-x0)*0.25 if same_row else 0)
        fig.add_scatter(x=[x0, (x0+x1)/2, x1], y=[y0, mid, y1], mode="lines",
                        line={"color": ACCENT if link.startswith("NV") else MUTED, "shape": "spline", "width": 1.6},
                        hoverinfo="text", text=f"{left} · {right} · {link}")
    fig.add_scatter(x=[positions[name][0] for name in devices], y=[positions[name][1] for name in devices],
                    text=devices, mode="markers+text", textposition="bottom center",
                    marker={"size": 18, "color": [ACCENT if n in gpu else AMBER for n in devices]},
                    hovertext=[f"{name}<br>NUMA {evidence['numa'].get(name, 'unavailable')}<br>"
                               f"HBM (MiB): {evidence['memory'].get(name, 'unavailable')}" for name in devices],
                    hovertemplate="%{hovertext}<extra></extra>")
    fig.update_layout(margin={"l": 12, "r": 12, "t": 65, "b": 25})
    fig.update_xaxes(range=[-0.65, max(len(gpu), len(nic)) - 0.25])
    return fig
