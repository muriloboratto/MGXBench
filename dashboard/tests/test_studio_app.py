"""Exercise the Streamlit entry point and real archived demo without an allocation."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.services.prediction import PredictionRequest, predict
from dashboard.views.scale_demo import training_evidence

ROOT = Path(__file__).resolve().parents[2]


def test_studio_starts_in_offline_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("MGXBENCH_STUDIO_HOME", str(tmp_path))
    app = AppTest.from_file(ROOT / "dashboard/app.py").run(timeout=15)
    assert not app.exception
    assert app.selectbox(key="_studio_mode").value == "Offline Analytics"
    assert any("MGXBench Studio" in item.value for item in app.markdown)
    assert any("Offline Analytics" in item.value for item in app.caption)
    assert app.selectbox(key="home_platform").value == "jupiter"
    assert app.selectbox(key="home_size").value == 32768
    assert app.selectbox(key="home_memory").value == "explicit"
    assert any("GH200" in item.value and "Unavailable" in item.value for item in app.markdown)
    app.selectbox(key="_studio_mode").select("Predictive Mode").run()
    assert app.session_state["studio_mode"] == "Predictive Mode"
    app.selectbox(key="_studio_platform").select("jureca").run()
    assert app.session_state["studio_platform"] == "jureca"
    assert app.selectbox(key="home_platform").value == "jureca"


def test_workspace_uses_selected_platform_calibration():
    app = AppTest.from_file(ROOT / "dashboard/app.py").run(timeout=15)
    app.button(key="home_run").click().run(timeout=15)
    assert app.session_state["studio_prediction"].best is None
    assert app.warning

    app.selectbox(key="home_platform").select("sdumont").run(timeout=15)
    assert app.selectbox(key="_studio_platform").value == "sdumont"
    app.selectbox(key="home_size").select(4096).run(timeout=15)
    app.button(key="home_run").click().run(timeout=15)
    assert not app.exception
    report = app.session_state["studio_prediction"]
    assert report.request.size == 4096
    assert report.request.memory == "explicit"
    assert report.best is not None
    assert report.best.ranks in (1, 4)


def test_workspace_ranks_compatible_sdumont_calibration_campaign():
    app = AppTest.from_file(ROOT / "dashboard/app.py").run(timeout=15)
    app.selectbox(key="home_platform").select("sdumont").run(timeout=15)
    app.selectbox(key="home_size").select(4096).run(timeout=15)
    campaign = ROOT / "experiments/SDUMONT-V100/calibration/2D-external-warmup"
    app.selectbox(key="home_calibration_sdumont").select(str(campaign)).run(timeout=15)
    app.button(key="home_run").click().run(timeout=15)
    assert not app.exception
    ranking = app.session_state["studio_prediction"].ranking
    assert {candidate.decomposition for candidate in ranking} == {"2d"}
    assert {candidate.ranks for candidate in ranking} >= {8}
    assert all(candidate.measurement_protocol["warmup_mode"] == "external" for candidate in ranking)


def test_scale_uses_archived_observations_as_training_only():
    report = predict(PredictionRequest(platform="sdumont", size=3328, decomposition="2d"))
    assert report.best is not None
    assert report.measured_validation is None
    evidence = training_evidence(report)
    assert not evidence.empty
    assert set(evidence["Provenance"]) == {"MEASURED · calibration training"}
    assert set(evidence["Source"]) == {report.best.calibration_file}
    assert report.request.size not in set(evidence["N"])


def test_scale_form_runs_archived_prediction():
    app = AppTest.from_string(
        "from dashboard.views.scale_demo import render\n"
        "render('Offline Analytics', 'sdumont', None)"
    ).run(timeout=15)
    assert not app.exception
    next(button for button in app.button if button.label == "Run archived prediction").click().run(timeout=15)
    assert not app.exception
    assert app.session_state["studio_scale_report"].best is not None
    app.select_slider[0].set_value("Configuration space").run(timeout=15)
    assert not app.exception
    assert any("Configuration space" in title.value for title in app.subheader)
