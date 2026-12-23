"""Software fixtures and signed archived-data integrations for Advisor explorers."""

from collections import Counter
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
import json

import pytest
from streamlit.testing.v1 import AppTest

from application_advisor.descriptor import template
from application_advisor.engine import advise
from dashboard.components.advisor_explorers import inspect_event
from dashboard.components.advisor_exports import csv_export, html_export, metadata
from dashboard.components.advisor_performance import (
    PLANES, analysis_rows, candidate_id, conditional, deadline_status, frontier, normalize, scatter, status,
)
from dashboard.components.advisor_topology import (
    UNVERIFIED, evidence_for, match_probe, phases, placement, topology_figure, topology_sources, workload,
)
from dashboard.services.prediction import calibration_locations


@pytest.fixture(scope="module")
def archive():
    descriptor = template("Distributed Dense GEMM")
    descriptor.problem.n = 4096
    descriptor.resources.gpu_candidates = (8, 16)
    descriptor.resources.allow_unknown_memory = True
    calibration = next(path for path in calibration_locations("sdumont") if "2D-external-warmup" in path)
    advice = advise(descriptor, ["sdumont"], calibration=calibration)
    rows, _ = analysis_rows(advice, descriptor)
    return descriptor, calibration, advice, rows


def record(strategy, time, ranks=4, **fields):
    return normalize({"platform": "sdumont", "strategy": strategy, "seconds": time, "ranks": ranks,
                      "gpu_seconds": time * ranks if time else None, "eligible": bool(time),
                      "memory_feasibility": "CONFIGURED_BUDGET", **fields})


def test_normalization_identity_and_selection():
    row = normalize(dict(platform="sdumont", library="MMM", compute_backend="cublas", ranks=8, nodes=2,
                         grid_rows=2, grid_cols=4, gpus_per_node=4, calibration_signature_id="fixture"))
    assert row["grid"] == [2, 4] and row["mpi_ranks"] == 8 and row["strategy"] == "MMM"
    assert candidate_id(dict(row, seconds=3, rank=1)) == candidate_id(dict(row, seconds=20, rank=3))
    assert candidate_id(dict(row, ranks_per_node=2)) != row["id"]
    event = {"selection": {"points": [{}, {"customdata": [row["id"]]}]}}
    assert inspect_event(event, [row["id"]]) == row["id"]
    assert inspect_event(event, []) is None


def test_axes_frontier_missing_and_status():
    descriptor = template("Distributed Dense GEMM")
    fast = record("MMM", 2, ranks=8, efficiency_pct=74)
    cheap = record("YYY", 3, ranks=4, efficiency_pct=89)
    dominated = record("CCC", 4, ranks=4, efficiency_pct=47)
    bad = normalize(dict(platform="sdumont", library="SSS", ranks=8,
                         memory_preflight_estimate={"decision": "skip"}))
    missing = record("XXX", None)
    rows = [fast, cheap, dominated, bad, missing]
    time_axes = PLANES["Time vs. GPU-seconds"]
    assert frontier(rows, time_axes) == [fast, cheap]
    assert frontier(rows, PLANES["GPU Count vs. Parallel Efficiency"]) == [cheap]
    chart = scatter(rows, time_axes, descriptor, recommended=fast["id"], inspected=cheap["id"])
    assert {trace.name for trace in chart.data} >= {"Recommended", "Pareto-optimal", "Dominated", "Inspected"}
    assert len({entry[0] for trace in chart.data if trace.customdata is not None for entry in trace.customdata}) == 3
    assert status(bad, None, set(), descriptor) == "Memory-infeasible"
    assert status(missing, None, set(), descriptor) == "Evidence required"
    assert conditional(dict(fast, memory_feasibility="UNKNOWN"))
    energy = [dict(fast, energy_j=120, power_source="fixture A"), dict(cheap, energy_j=130, power_source="fixture B")]
    assert frontier(energy, PLANES["Time vs. Energy"]) is None


def test_deadline_retains_forecast_and_engine_decides(archive):
    d, calibration, _, rows = archive
    original = sorted(row["seconds"] for row in rows)
    deadline = (original[0] + original[-1]) / 2
    request = d.model_copy(deep=True)
    request.optimization.objective = "deadline"
    request.optimization.deadline_s = deadline
    result = advise(request, ["sdumont"], calibration=calibration)
    qualified, excluded = analysis_rows(result, request)
    assert result.recommendations
    assert all(deadline_status(row, request) == "Meets deadline" for row in qualified)
    measured_deadline_rejections = [row for row in excluded if row.get("seconds")]
    assert measured_deadline_rejections
    assert all(deadline_status(row, request) == "Deadline exceeded" for row in measured_deadline_rejections)
    assert result.recommendations[0]["gpu_seconds"] == min(r["gpu_seconds"] for r in qualified if r["eligible"])
    request.optimization.deadline_policy = "upper-bound"
    strict = advise(request, ["sdumont"], calibration=calibration)
    assert not strict.recommendations
    qualified, excluded = analysis_rows(strict, request)
    assert not qualified and any(deadline_status(row, request) == "Evidence required" for row in excluded
                                 if row.get("seconds"))


@pytest.mark.parametrize("ranks,nodes,capacity,expected", [
    (1, 1, 1, [1]), (4, 1, 4, [4]), (4, 2, 2, [2, 2]), (8, 2, 4, [4, 4]),
    (16, 4, 4, [4, 4, 4, 4]), (6, 2, 4, [4, 2]), (96, 8, 12, [12] * 8),
])
def test_allocations(ranks, nodes, capacity, expected):
    mapping, classification = placement({"ranks": ranks, "nodes": nodes, "ranks_per_node": capacity})
    assert [r["rank"] for r in mapping] == list(range(ranks))
    assert list(Counter(r["node"] for r in mapping).values()) == expected
    assert "inferred" in classification


def test_scope_and_physical_reference_use_signed_archive(archive):
    d, _, advice, rows = archive
    candidate = next(row for row in rows if row["strategy"] == "CCC" and row["ranks"] == 8)
    e = evidence_for(candidate, advice)
    assert e["probe"] and e["physical"]
    assert e["physical"]["links"] and e["physical"]["numa"]
    raw = {e["signature"]["id"]: {"CCC": e["probe"]}}
    alloc = {"platform": "sdumont", "ranks": 8, "nodes": 2}
    assert match_probe(candidate, e["signature"], alloc, raw)
    assert match_probe(dict(candidate, grid=[4, 2]), e["signature"], alloc, raw) is None
    assert match_probe(candidate, dict(e["signature"], id="different"), alloc, raw) is None
    assert match_probe(candidate, e["signature"], dict(alloc, platform="jureca"), raw) is None
    wrong = next(path for path, (_, alloc) in topology_sources("sdumont").items() if alloc["ranks"] == 16)
    assert evidence_for(candidate, advice, wrong)["probe"] is None
    mapping, origin = placement(candidate, e["signature"])
    steps = phases(candidate, d)
    assert list(steps[0]["groups"][1]) == [4, 5, 6, 7]
    assert list(steps[1]["groups"][1]) == [1, 5]
    fig = topology_figure(candidate, mapping, origin, steps, expanded=True, process_grid=True)
    assert len(fig.frames) == 3 and UNVERIFIED in fig.layout.annotations[0].text
    assert workload(candidate, d, mapping)[5]["Process coordinates"] == (1, 1)


def test_1d_strategy_semantics_and_stencil(archive):
    d, _, _, _ = archive
    for strategy, a, b, c in (
            ("MMM", "scatter", "broadcast", "gather"), ("YYY", "scatter", "chunked broadcast", "gather"),
            ("CCC", "scatter", "broadcast", "gather"), ("XXX", "scatter", "chunked broadcast", "gather"),
            ("NNN", "broadcast", "broadcast", "allgather"), ("WWW", "GET", "GET", "GET"),
            ("SSS", "initialized locally", "GET", "remain distributed")):
        items = phases({"ranks": 4, "strategy": strategy, "decomposition": "1d"}, d)
        assert all(expected in items[index]["name"] for index, expected in zip((0, 1, 3), (a, b, c)))
    d = template("Distributed 3D Stencil")
    d.problem.nx = 33
    row = {"ranks": 4, "grid": [2, 2, 1]}
    assert len(phases(row, d)[0]["groups"]) == 4
    workloads = workload(row, d, [])
    assert workloads[0]["Owned points"] > workloads[-1]["Owned points"]


class ScriptSources(HTMLParser):
    def __init__(self):
        super().__init__()
        self.sources = []

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.sources.extend(v for k, v in attrs if k == "src")


def test_export_includes_metadata_without_external_scripts_and_private_fields(archive):
    d, _, advice, rows = archive
    row = dict(rows[0], calibration_file="/private/home/private-token", reason="private-token")
    record = metadata(d, [row, rows[1]], row, {row["id"]: evidence_for(rows[0], advice)})
    serialized = json.dumps(record)
    assert row["id"] in serialized and "private-token" not in serialized and "software" not in serialized
    assert row["id"] in csv_export(record)
    figure = scatter(rows, PLANES["Time vs. GPU-seconds"], d, recommended=row["id"])
    html = html_export("Offline", [figure, figure], record)
    parser = ScriptSources()
    parser.feed(html)
    assert not parser.sources and html.count("plotly.js v") == 1
    assert "generated_at_utc" in html and "<title>Offline · MGXBench</title>" in html


def test_live_objective_and_topology_inspection(archive):
    app = AppTest.from_string("""
from application_advisor.descriptor import template
from dashboard.services.prediction import calibration_locations
from dashboard.views.application_advisor import _live_analysis, _output, _run_analysis
import streamlit as st
if "fixture" not in st.session_state:
    d = template('Distributed Dense GEMM')
    d.problem.n = 4096
    d.resources.gpu_candidates = (8, 16)
    d.resources.allow_unknown_memory = True
    campaign = next(p for p in calibration_locations("sdumont") if "2D-external-warmup" in p)
    st.session_state.fixture = d, _run_analysis(d, "sdumont", campaign, None), campaign
d, original, campaign = st.session_state.fixture
active, result, topology = _live_analysis(d, original, "sdumont", campaign, None)
st.session_state.recommendations = result.recommendations
_output(result, active, "application_advisor", topology=topology)
""").run(timeout=25)
    assert not app.exception
    app.selectbox(key="application_advisor_live_goal").select("gpu-seconds").run(timeout=25)
    assert not app.exception
    assert app.session_state["application_advisor_live_result"][1].objective == "gpu-seconds"
    selector = app.selectbox(key="application_advisor_topology_candidate")
    initial = selector.value
    alternatives = [row["id"] for row in archive[3] if row["id"] != initial]
    recommendation = app.session_state["recommendations"][0]
    selector.select(alternatives[0]).run(timeout=25)
    assert not app.exception
    assert app.session_state["application_advisor_inspected"] == alternatives[0]
    assert app.session_state["recommendations"][0] == recommendation
    app.button(key="application_advisor_restore").click().run(timeout=25)
    assert app.session_state["application_advisor_inspected"] == initial
    app.selectbox(key="application_advisor_live_goal").select("deadline").run(timeout=25)
    assert not app.exception
    app.number_input(key="application_advisor_live_deadline").set_value(.001).run(timeout=25)
    assert not app.exception
    assert not app.session_state["recommendations"]
