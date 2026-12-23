"""Performance Explorer data and figures backed by the Advisor's recommendations."""

from collections import defaultdict
from hashlib import sha256
from html import escape
from math import isfinite
from pathlib import Path
import json

import plotly.graph_objects as go

from autotuning.resource_selection import ranked_candidates
from dashboard.services.results import ROOT, STRATEGY_COLORS, load_profiles

ACCENT = "#38BDF8"
GREEN = "#4ADE80"
AMBER = "#F59E0B"
RED = "#F87171"
MUTED = "#94A3B8"
METRICS = {
    "seconds": "Execution time (s)",
    "gpu_seconds": "Resource consumption (GPU-seconds)",
    "energy_j": "GPU energy (J)",
    "ranks": "GPU count",
    "efficiency_pct": "Parallel efficiency (%)",
    "memory_occupancy_pct": "Estimated HBM occupancy (%)",
}
PLANES = {
    "Time vs. GPU-seconds": ("gpu_seconds", "seconds"),
    "Time vs. Energy": ("energy_j", "seconds"),
    "GPU Count vs. Execution Time": ("ranks", "seconds"),
    "GPU Count vs. GPU-seconds": ("ranks", "gpu_seconds"),
    "GPU Count vs. Energy": ("ranks", "energy_j"),
    "GPU Count vs. Parallel Efficiency": ("ranks", "efficiency_pct"),
    "GPU Count vs. Memory Occupancy": ("ranks", "memory_occupancy_pct"),
}
OBJECTIVE_LABELS = {
    "time": "Minimum execution time", "gpu-seconds": "Minimum GPU-seconds", "energy": "Minimum estimated GPU energy",
    "min-gpus": "Minimum GPU count", "min-nodes": "Minimum node count", "deadline": "Deadline-constrained",
    "pareto": "Pareto (time and GPU-seconds)", "balanced": "Balanced (time and GPU-seconds)",
}
STYLES = {
    "Recommended": (GREEN, "star"),
    "Pareto-optimal": (ACCENT, "diamond"),
    "Dominated": (MUTED, "circle"),
    "Conditional memory": (AMBER, "triangle-up"),
    "Memory-infeasible": (RED, "x"),
    "Deadline exceeded": (RED, "triangle-down"),
    "Evidence required": (AMBER, "square-open"),
    "Excluded": (MUTED, "x-open"),
}
IDENTITY = ("platform", "calibration_file", "calibration_signature", "coefficient_id", "source", "strategy",
            "backend", "memory", "decomposition", "ranks", "nodes", "ranks_per_node", "grid", "summa_bk",
            "output_distribution")
DETAILS = {
    "id": "Candidate ID", "platform": "Platform", "architecture": "GPU architecture", "nodes": "Nodes",
    "ranks": "GPUs", "ranks_per_node": "GPUs per node (recorded capacity)", "mpi_ranks": "MPI ranks",
    "strategy": "Strategy", "decomposition": "Decomposition", "backend": "Compute backend",
    "memory": "Memory mode", "effective_memory": "Effective memory mode", "grid": "Process grid",
    "summa_bk": "SUMMA panel width", "output_distribution": "Output placement",
    **{key: value for key, value in METRICS.items() if key != "ranks"},
    "memory_gib": "Estimated peak HBM (GiB)", "memory_feasibility": "Memory feasibility",
    "prediction_model": "Model", "applicability": "Applicability", "provenance": "Data classification",
    "calibration_signature": "Calibration signature", "calibration_sha256": "Calibration SHA-256",
    "confidence": "Calibration verification", "deadline_forecast_s": "Deadline comparison value (s)",
    "rank": "Engine rank", "reason": "Reason",
}


def finite(value):
    return type(value) in (int, float) and isfinite(value)


def candidate_id(row):
    stable = row.copy()
    if stable.get("calibration_file"):
        path = Path(stable["calibration_file"])
        if path.is_relative_to(ROOT):
            stable["calibration_file"] = path.relative_to(ROOT).as_posix()
    identity = [stable.get(key) for key in IDENTITY]
    if not row.get("ranks"):
        identity.append(row.get("reason"))
    return sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


def normalize(row, *, descriptor=None, profiles=None):
    """Normalize engine rows and rejection diagnostics without manufacturing estimates."""
    result = {**row}
    for name, diagnostic in (("strategy", "library"), ("backend", "compute_backend"),
                             ("ranks_per_node", "gpus_per_node"),
                             ("calibration_signature", "calibration_signature_id")):
        if result.get(name) is None:
            result[name] = result.get(diagnostic)
    if result.get("grid") is None and row.get("grid_rows") and row.get("grid_cols"):
        result["grid"] = [row["grid_rows"], row["grid_cols"]]
    profile = (profiles or {}).get(result["platform"])
    result["architecture"] = result.get("architecture") or (profile.gpu_model if profile else None)
    evidence = result.get("memory_evidence") or result.get("memory_preflight_estimate") or {}
    if evidence:
        result.setdefault("memory_evidence", evidence)
        result.setdefault("memory_feasibility", evidence.get("memory_capacity_class"))
        result.setdefault("memory_occupancy_pct", evidence.get("profile_hbm_pressure_percent"))
        peak = evidence.get("estimated_peak_memory_bytes")
        if finite(peak):
            result.setdefault("memory_gib", peak / 1024**3)
    if finite(row.get("predicted_s")) and descriptor:
        steps = descriptor.problem.steps
        result["seconds"] = row["predicted_s"] * steps
        result["gpu_seconds"] = result["seconds"] * row["ranks"]
        if finite(row.get("deadline_forecast_s")):
            result["deadline_forecast_s"] = row["deadline_forecast_s"] * steps
    result["mpi_ranks"] = result.get("ranks")  # Registered adapters use one rank per GPU.
    result["id"] = candidate_id(result)
    return result


def analysis_rows(advice, descriptor):
    profiles = load_profiles()
    rows = []
    for item in advice.candidates:
        row = normalize(item, descriptor=descriptor, profiles=profiles)
        index = row.get("forecast")
        if index is not None:
            evidence = advice.forecasts[index].calibration_provenance.get(row.get("calibration_file"), {})
            row["calibration_sha256"] = evidence.get("sha256")
        rows.append(row)
    rejected = [normalize(item, descriptor=descriptor, profiles=profiles) for item in advice.rejected]
    return rows, rejected


def label(row):
    fields = (row.get("platform"), row.get("strategy"), f"{row['ranks']} GPUs" if row.get("ranks") else None,
              f"{row['nodes']} nodes" if row.get("nodes") else None, row.get("decomposition"), row.get("backend"),
              row.get("memory"))
    return " · ".join(str(value) for value in fields if value) + f" · {row['id'][:8]}"


def format_value(value):
    if value is None or value == "":
        return "Unavailable"
    if isinstance(value, (list, tuple)):
        return " × ".join(map(str, value))
    return f"{value:,.5g}" if isinstance(value, float) else str(value)


def deadline_status(row, descriptor):
    deadline = descriptor.optimization.deadline_s
    if deadline is None:
        return None
    bound = row.get("deadline_forecast_s")
    if not finite(bound):
        return "Evidence required"
    return "Meets deadline" if bound <= deadline else "Deadline exceeded"


def memory_infeasible(row):
    evidence = row.get("memory_evidence") or {}
    return (evidence.get("decision") == "skip" or evidence.get("exceeds_profile_budget") is True
            or "memory exceeds" in (row.get("reason") or "").lower()
            or "exceed the hbm" in (row.get("reason") or "").lower())


def conditional(row):
    return bool(row.get("eligible") and row.get("memory_feasibility") != "CONFIGURED_BUDGET")


def plane_rows(rows, axis, logarithmic=False):
    return ([row for row in rows if all(finite(row.get(key)) and (not logarithmic or row[key] > 0)
                                        for key in axis)])


def frontier(rows, axis):
    """Run the same two-metric Pareto calculation as the predictor on displayed axes."""
    x, y = axis
    eligible = [row for row in plane_rows(rows, axis) if row.get("eligible")]
    if "energy_j" in axis and len({row.get("power_source") for row in eligible}) > 1:
        return None
    sign = -1 if y == "efficiency_pct" else 1
    projected = [{"predicted_s": sign * row[y], "predicted_gpu_seconds": row[x],
                  "calibration_file": row.get("calibration_file") or "", "candidate": row} for row in eligible]
    return [point["candidate"] for point in ranked_candidates(projected, "pareto") if point["pareto_optimal"]]


def status(row, recommended, pareto_ids, descriptor):
    if row["id"] == recommended:
        return "Recommended"
    if memory_infeasible(row):
        return "Memory-infeasible"
    deadline = deadline_status(row, descriptor)
    if deadline == "Deadline exceeded":
        return deadline
    if conditional(row):
        return "Conditional memory"
    if row.get("eligible"):
        if pareto_ids is None:
            return "Eligible"
        return "Pareto-optimal" if row["id"] in pareto_ids else "Dominated"
    return "Evidence required" if deadline or row.get("seconds") is None else "Excluded"


def scatter(rows, axis, descriptor, *, recommended=None, inspected=None, logarithmic=False, frontier_only=False):
    x, y = axis
    plotted = plane_rows(rows, axis, logarithmic)
    boundary = frontier(rows, axis)
    pareto_ids = None if boundary is None else {row["id"] for row in boundary}
    fig = go.Figure()
    if boundary:
        trace = sorted({(row[x], row[y]) for row in plane_rows(boundary, axis, logarithmic)})
        if trace:
            fig.add_scatter(x=[a for a, _ in trace], y=[b for _, b in trace], mode="lines+markers",
                            name="Eligible Pareto frontier", line={"color": ACCENT, "dash": "dot"},
                            marker={"symbol": "diamond-open", "size": 9}, hoverinfo="skip")
    groups = defaultdict(list)
    for row in plotted:
        if not frontier_only or (pareto_ids is not None and row["id"] in pareto_ids):
            groups[status(row, recommended, pareto_ids, descriptor)].append(row)
    for name in (*STYLES, "Eligible"):
        points = groups[name]
        if not points:
            continue
        color, symbol = STYLES.get(name, (MUTED, "circle"))
        outline = [STRATEGY_COLORS.get(row.get("strategy"), "#CBD5E1") for row in points]
        if name == "Recommended":
            outline = [GREEN] * len(points)
        fig.add_scatter(
            x=[row[x] for row in points], y=[row[y] for row in points], mode="markers", name=name,
            customdata=[[row["id"]] for row in points],
            hovertext=["<br>".join([escape(label(row)), escape(name), *(
                f"{DETAILS[k]}: {escape(format_value(row.get(k)))}" for k in
                ("architecture", "ranks_per_node", "grid", "seconds", "gpu_seconds", "energy_j",
                 "memory_feasibility", "prediction_model", "applicability", "provenance", "calibration_signature",
                 "deadline_forecast_s"))]) for row in points],
            hovertemplate="%{hovertext}<extra></extra>",
            marker={"symbol": symbol, "color": color, "opacity": 0.83,
                    "size": 16 if name == "Recommended" else 11, "line": {"color": outline, "width": 1.6}},
            selected={"marker": {"opacity": 1}}, unselected={"marker": {"opacity": 0.83}},
        )
    current = next((row for row in plotted if row["id"] == inspected), None)
    if current and (not frontier_only or pareto_ids and current["id"] in pareto_ids):
        fig.add_scatter(x=[current[x]], y=[current[y]], name="Inspected", mode="markers",
                        marker={"symbol": "circle-open", "color": "#F1F5F9", "size": 24, "line": {"width": 2}},
                        customdata=[[current["id"]]], hoverinfo="skip")
    deadline = descriptor.optimization.deadline_s
    if deadline is not None and y == "seconds":
        fig.add_hline(y=deadline, line_dash="dash", line_color=AMBER, annotation_text=f"Deadline {deadline:g} s")
    if not plotted:
        fig.add_annotation(text="No candidates have both metrics for these axes.", x=0.5, y=0.5,
                           xref="paper", yref="paper", showarrow=False)
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0B1220", plot_bgcolor="#172235", height=510,
                      dragmode="pan", margin={"l": 18, "r": 20, "t": 20, "b": 30},
                      legend={"orientation": "h", "y": -0.24}, uirevision=f"{axis}/{logarithmic}")
    fig.update_xaxes(title=METRICS[x], type="log" if logarithmic else "linear", zeroline=False)
    fig.update_yaxes(title=METRICS[y], type="log" if logarithmic else "linear", zeroline=False)
    return fig
