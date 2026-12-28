"""Streamlit workflow checks using synthetic fixtures and mocked remote calls."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest

from studio import jobs_view
from studio.monitor_view import _benchmark_rows, parse_replay
from studio.workspace import MODULES, gpu_choices

ROOT = Path(__file__).resolve().parents[1]


def test_workspace_defaults_and_mode_navigation(tmp_path, monkeypatch):
    monkeypatch.setenv("MGXBENCH_STUDIO_HOME", str(tmp_path))
    app = AppTest.from_file(ROOT / "studio/app.py").run(timeout=15)
    assert not app.exception
    assert not any(widget.key == "v2_mode" for widget in app.selectbox)
    assert any("MGXStudio<span>Dashboard 2.0" in item.proto.body for item in app.get("html"))
    app.button(key="v2_intro_enter").click().run()
    assert app.selectbox(key="v2_mode").value == "LIVE"
    assert not any(widget.label == "GPU allocation" for widget in app.selectbox)
    descriptions = {caption.value for caption in app.caption}
    for name, (icon, description) in MODULES.items():
        assert app.button(key=f"v2_navigate_{icon}").label == name
        assert description in descriptions
    app.button(key="v2_platform_jupiter").click().run()
    app.button(key="v2_navigate_dns").click().run()
    assert app.selectbox(key="v2_ranks_jupiter").value == 1
    assert app.selectbox(key="v2_size").value == 8192
    app.radio(key="v2_section").set_value("Workspace").run()
    app.selectbox(key="v2_mode").select("REPLAY").run()
    assert app.button(key="v2_connect").disabled
    app.button(key="v2_navigate_monitoring").click().run()
    assert not app.exception
    assert app.radio(key="v2_section").value == "Live Monitoring"
    assert app.selectbox(key="v2_mode").value == "REPLAY"
    assert app.selectbox[0].label == "Recorded source"


def test_direct_monitor_route_does_not_change_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("MGXBENCH_STUDIO_HOME", str(tmp_path))
    app = AppTest.from_file(ROOT / "studio/app.py")
    app.query_params["view"] = "live"
    app.run()
    assert not app.exception
    assert app.radio(key="v2_section").value == "Live Monitoring"
    app.selectbox(key="v2_mode").select("LOCAL").run()
    assert app.selectbox(key="v2_mode").value == "LOCAL"
    assert any("Select REPLAY" in info.value for info in app.info)


def test_script_review_requires_explicit_confirmation(tmp_path, monkeypatch):
    monkeypatch.setenv("MGXBENCH_STUDIO_HOME", str(tmp_path))
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "sdumont.yaml").write_text(
        "platform: sdumont\nhostname: local-test\nremote_repository: /tmp/mgx\n"
        "partition: fixture\naccount: test\nmodules: []\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(jobs_view, "validate", lambda request: {"cli_verified": True, "scheduler_validated": True})
    app = AppTest.from_file(ROOT / "studio/app.py")
    app.query_params["view"] = "jobs"
    app.run()
    assert not app.exception
    app.button(key="v2_validate_jobs").click().run()
    app.button(key="v2_generate_script").click().run()
    request, draft, prediction = app.session_state["v2_job_draft"]
    assert request.size == 8192 and request.ranks == 4 and request.memory_preflight == "strict"
    assert request.libraries == ("MMM",) and prediction is None
    assert app.button(key=f"v2_sbatch_{draft}").disabled
    assert "--grid-rows 2 --grid-cols 2" in app.code[0].value
    app.checkbox(key=f"v2_submit_{draft}").check().run()
    assert not app.button(key=f"v2_sbatch_{draft}").disabled


def test_gpu_options_use_verified_partition_capacity():
    inventory = {"partitions": [
        {"name": "gpu", "available": True, "gpus_per_node": 4},
        {"name": "gpu", "available": False, "gpus_per_node": 8},
        {"name": "offline", "available": False, "gpus_per_node": 4},
    ]}
    assert gpu_choices("sdumont", inventory, "gpu") == (1, 2, 4)
    assert gpu_choices("sdumont", inventory, "offline") == ()


def test_replay_keeps_distinct_run_sequences_and_progress_metrics():
    event = {"schema_version": "1.0", "event_type": "benchmark_progress", "platform": "sdumont",
             "stream": "benchmark", "job_id": "123", "sequence": 1, "timestamp": "2026-01-01T12:00:00Z",
             "run_id": "fixture-a", "library": "MMM", "stage": "run", "iteration": 3,
             "status": "completed", "metrics": {"seconds": 0.4, "gflops": 80}}
    other = {**event, "run_id": "fixture-b", "timestamp": "2026-01-01T12:00:01Z", "metrics": {}}
    payload = "\n".join(json.dumps(item) for item in [event, event, other]).encode()
    rows = _benchmark_rows(parse_replay(payload))
    assert len(rows) == 2
    assert rows[0]["gflops"] == 80 and rows[0]["completed"] == 3 and rows[0]["phase"] == "MMM run"
    assert "gflops" not in rows[1]


def test_sweep_workspace_previews_the_exact_approved_script(tmp_path, monkeypatch):
    from studio import sweep_view

    monkeypatch.setenv("MGXBENCH_STUDIO_HOME", str(tmp_path))
    profiles = tmp_path / "profiles"
    profiles.mkdir()
    (profiles / "sdumont.yaml").write_text(
        "platform: sdumont\nhostname: local-test\nremote_repository: /tmp/mgx\n"
        "partition: fixture\naccount: test\nmodules: []\n",
        encoding="utf-8",
    )
    reviewed = []

    def validate(ssh, request, *, experiment_id, reviewed_script):
        reviewed.append(reviewed_script)
        return {"checks": {"scheduler": "Synthetic admission fixture"}}

    monkeypatch.setattr(sweep_view, "validate_configuration", validate)
    app = AppTest.from_file(ROOT / "studio/app.py")
    app.query_params["view"] = "sweep"
    app.run()
    assert not app.exception
    assert app.radio(key="v2_section").value == "Sweep & Advice"
    app.button[0].click().run()
    assert not app.exception
    request, identifier, script, _ = app.session_state["v2_sweep_draft"]
    assert request.sweep_sizes == (2048, 4096, 8192, 16384)
    assert reviewed == [script]
    assert app.button(key=f"v2_sbatch_{identifier}").disabled
    app.selectbox(key="v2_mode").select("REPLAY").run()
    assert not app.exception and not app.button


def test_replay_sweep_renders_three_measured_choices_and_frontier(tmp_path, monkeypatch):
    from studio.history import HistoryStore

    monkeypatch.setenv("MGXBENCH_STUDIO_HOME", str(tmp_path))
    store = HistoryStore()
    identifier = store.save_experiment(configuration={"sweep_sizes": [2048, 4096]}, platform="sdumont")
    points = [
        {"strategy": code, "status": "MEASURED", "median_s": seconds, "gpu_energy_j": joules,
         "effective_memory": "explicit", "energy_coverage": {}}
        for code, seconds, joules in (("MMM", 1, 12), ("YYY", 10, 2), ("XXX", 3, 5))
    ]
    store.update(identifier, status="COMPLETED", job_id="999", sweep_analysis={
        "job_id": "999", "node": "fixture", "gpu_count": 4, "energy_scope": "Synthetic fixture",
        "results": [{"size": size, "points": points} for size in (2048, 4096)],
    })
    app = AppTest.from_file(ROOT / "studio/app.py")
    app.query_params["view"] = "sweep"
    app.run()
    app.selectbox(key="v2_mode").select("REPLAY").run()
    assert not app.exception and not app.error
    assert {metric.label: metric.value for metric in app.metric} == {
        "Minimum time": "MMM", "Minimum GPU energy": "YYY", "Pareto balanced": "MMM",
    }
    charts = [item.proto.spec for item in app.get("plotly_chart")]
    assert any("Median Execution Time (s)" in chart and "GPU-seconds" in chart for chart in charts)
    assert any("GPU energy (kJ)" in chart for chart in charts)
    assert any("GPU3" in item.proto.body and "XXX" in item.proto.body for item in app.get("html"))
    app.radio(key="v2_sweep_flow").set_value("Minimum energy").run()
    assert not app.exception and not app.error
    assert any("GPU3" in item.proto.body and "YYY" in item.proto.body for item in app.get("html"))
