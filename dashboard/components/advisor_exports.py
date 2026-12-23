"""Self-contained visualization reports using an allowlist of scientific metadata."""

from datetime import datetime, timezone
from hashlib import sha256
from html import escape
import csv
import io
import json
import re

from dashboard import __version__
from dashboard.components.advisor_performance import DETAILS, deadline_status, format_value, memory_infeasible


def classification(row, descriptor):
    if row.get("eligible"):
        return "Engine rank " + str(row.get("rank") or "unavailable")
    if memory_infeasible(row):
        return "Memory limit"
    status = deadline_status(row, descriptor)
    if status == "Deadline exceeded":
        return status
    return "Excluded by Advisor"


def safe_evidence(evidence):
    signature, probe, physical = (evidence.get(key) or {} for key in ("signature", "probe", "physical"))
    out = {"calibration_signature": signature.get("id"), "local_connectivity": "measured archive" if physical else "unavailable"}
    if physical:
        out["physical"] = physical
    if probe:
        out["communication_probe"] = {key: probe.get(key) for key in ("probe_sha256", "sample_kind", "latency_us", "bandwidth_gb_s")}
        axes = probe.get("summa_sequential", {})
        out["communication_probe"]["grid"] = [axes["grid_rows"], axes["grid_cols"]] if axes else None
        for axis in ("row", "column"):
            if axis in axes:
                out["communication_probe"][axis] = {key: axes[axis][key] for key in ("latency_us", "bandwidth_gb_s")}
    return out


def _safe_name(value):
    # Export human labels without paths, login strings or credential-shaped content.
    if value is None:
        return None
    return value if re.fullmatch(r"[\w .+×(),–-]{1,160}", str(value)) else "Withheld"


def export_rows(rows, descriptor):
    exported = []
    for row in rows:
        record = {key: row.get(key) for key in DETAILS if key != "reason"}
        for key, value in record.items():
            if isinstance(value, str):
                record[key] = _safe_name(value)
        record.update(reason=classification(row, descriptor), eligible=bool(row.get("eligible")),
                      energy_basis=("constant GPU power assumption" if row.get("power_source") in
                                    ("cli:--gpu-power-w", "assumption") else "calibrated GPU power"
                                    if row.get("energy_j") is not None else None),
                      mean_gpu_power_w=row.get("mean_gpu_power_w"))
        source = row.get("power_source")
        record["power_source_sha256"] = sha256(source.encode()).hexdigest() if source else None
        exported.append(record)
    return exported


def metadata(descriptor, rows, best, evidence, *, inspected=None, comparison=None):
    d = descriptor
    return {
        "schema": "mgxbench.application-analysis/1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "studio_version": __version__,
        "application_descriptor": {"schema_version": d.schema_version,
                                   "application": {**d.application.model_dump(), "name": _safe_name(d.application.name)},
                                   "problem": d.problem.model_dump(exclude_none=True),
                                   "memory": d.memory.model_dump(exclude_none=True),
                                   "communication": d.communication.model_dump(exclude={"algorithm"}),
                                   "compute": d.compute.model_dump(exclude={"complexity"}),
                                   "capabilities": d.capabilities.model_dump(exclude={"communication_backends", "compute_backends"}),
                                   "resources": d.resources.model_dump(exclude_none=True),
                                   "optimization": d.optimization.model_dump(exclude_none=True),
                                   "provenance": {"classification": d.provenance.classification}},
        "platforms": sorted({row["platform"] for row in rows}),
        "selected_objective": d.optimization.objective,
        "selected_configuration": best["id"] if best else None,
        "inspected_candidate": inspected,
        "comparison_candidate": comparison,
        "topology_evidence": {identifier: safe_evidence(item) for identifier, item in evidence.items()},
        "candidates": export_rows(rows, descriptor),
    }


def csv_export(record):
    out = io.StringIO()
    descriptor = record["application_descriptor"]
    context = {
        "application_name": descriptor["application"]["name"],
        "problem": json.dumps(descriptor["problem"], sort_keys=True),
        "objective": record["selected_objective"],
        "deadline_s": descriptor["optimization"].get("deadline_s"),
        "deadline_policy": descriptor["optimization"].get("deadline_policy"),
        "studio_version": record["studio_version"],
        "generated_at_utc": record["generated_at_utc"],
    }
    rows = []
    for candidate in record["candidates"]:
        evidence = record["topology_evidence"].get(candidate["id"], {})
        probe = evidence.get("communication_probe") or {}
        physical = evidence.get("physical") or {}
        rows.append({**candidate, **context, "recommended": candidate["id"] == record["selected_configuration"],
                     "topology_probe_sha256": probe.get("probe_sha256"), "local_topology_sha256": physical.get("sha256")})
    writer = csv.DictWriter(out, fieldnames=list(rows[0]) if rows else ["id"])
    writer.writeheader()
    for row in rows:
        # Keep spreadsheet programs from interpreting descriptor labels as formulas.
        writer.writerow({k: "'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v
                         for k, v in row.items()})
    return out.getvalue()


def html_export(title, figures, record, *, image_format="svg"):
    figures = tuple(figures)
    plots = [fig.to_html(full_html=False, include_plotlyjs=i == 0, include_mathjax=False, auto_play=False,
                         config={"responsive": True, "displaylogo": False, "scrollZoom": True,
                                 "toImageButtonOptions": {"format": image_format}})
             for i, fig in enumerate(figures)]
    scientific = {k: v for k, v in record.items() if k != "candidates"}
    rows = record["candidates"]
    headings = ("id", "platform", "strategy", "ranks", "nodes", "seconds", "gpu_seconds",
                "energy_j", "memory_feasibility", "provenance", "reason")
    body = "".join("<tr>" + "".join(f"<td>{escape(format_value(row.get(k)))}</td>" for k in headings)
                   + "</tr>" for row in rows)
    header = "".join(f"<th>{escape(DETAILS[k])}</th>" for k in headings)
    layout = "grid" if len(figures) == 2 else ""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{escape(title)} · MGXBench</title><style>
body{{margin:0;padding:clamp(12px,4vw,44px);background:#0B1220;color:#F1F5F9;font:16px system-ui}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:16px}}
section{{min-width:0}} .table{{overflow-x:auto}} table{{border-collapse:collapse;width:100%}}
td,th{{border-bottom:1px solid #36445c;padding:9px;text-align:left}} pre{{white-space:pre-wrap}}
summary{{cursor:pointer;margin:1rem 0}} h1{{margin-top:0}}
</style></head><body><h1>{escape(title)}</h1>
<div class="{layout}">{''.join(f'<section>{plot}</section>' for plot in plots)}</div>
<details open><summary>Scientific metadata</summary><pre>{escape(json.dumps(scientific, indent=2))}</pre></details>
<details><summary>Candidate data</summary><div class="table"><table><thead><tr>{header}</tr></thead>
<tbody>{body}</tbody></table></div></details></body></html>"""
