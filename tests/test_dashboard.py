"""Exercise the viewer with isolated runs. No browser or server port is required."""

import json
from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from src.engine.trainer import train
from src.engine.utils import load_config


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("SCIML_RUNS_DIR", str(tmp_path))
    script = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    return AppTest.from_file(str(script), default_timeout=60)


def chart(app, title):
    for obj in app.get("plotly_chart"):
        proto = obj.proto
        spec = json.loads(proto.spec if hasattr(proto, "spec") else proto.figure.spec)
        if spec["layout"]["title"]["text"] == title:
            return spec
    pytest.fail(f"Missing chart {title}")


def test_launch_and_bilingual_load(app, tmp_path):
    app.run()
    assert len(app.tabs) == 4 and not app.exception
    assert not app.dataframe
    for field in app.number_input:
        if field.label in ("Adam 步数", "均匀预热步数", "重采样间隔"):
            field.set_value(6 if field.label == "Adam 步数" else 2)
    app.text_input[0].set_value("双语")
    app.text_input[1].set_value("11, 23")
    next(b for b in app.button if b.label == "启动训练").click().run()
    assert not app.exception and not app.error
    assert app.success and len(app.dataframe[1].value) == 2
    run = sorted((tmp_path / "双语").iterdir())[0]
    next(w for w in app.selectbox if w.label == "运行记录（UTC）").set_value(run.name).run()
    app.radio[0].set_value("wall_time_sec").run()
    app.selectbox(key="language").set_value("English").run()
    assert not app.exception and not app.error
    assert app.tabs[1].label == "Subdomain starvation"
    assert app.radio[0].value == "wall_time_sec"
    assert app.session_state["diagnosis_run"] == run.name
    load = chart(app, "Normalized load ratio")
    reference = load["layout"]["shapes"][0]
    assert reference["y0"] == reference["y1"] == 1 and reference["line"]["dash"] == "dash"
    with np.load(run / "sampling_history.npz") as h:
        actual = np.array([trace["y"] for trace in load["data"]]).T
        np.testing.assert_allclose(actual, h["counts"] / h["uniform_expected_counts"])
    summary, raw = [item.value for item in app.dataframe]
    assert raw["Seed"].tolist() == [11, 23]
    assert summary["Rel-L2"].iloc[0] == pytest.approx(raw["Rel-L2"].median())
    assert any("do not report evaluation" in c.value for c in app.caption)


def test_problem_filter_repeats_and_eval_time(app, tmp_path):
    cfg = load_config()
    cfg["training"].update(adam_steps=2, num_points=12)
    cfg["model"]["name"] = "single_pinn"
    for problem, group in [
        ("poisson_1d", "A"),
        ("poisson_1d", "A"),
        ("poisson_1d", "B"),
        ("burgers_1d", "A"),
    ]:
        cfg["problem"]["name"] = problem
        cfg["exp_group"] = group
        path = train(cfg, tmp_path) / "config.json"
        if problem == "poisson_1d":
            meta = json.loads(path.read_text(encoding="utf-8"))
            meta["total_eval_time_sec"] = 0.001
            path.write_text(json.dumps(meta), encoding="utf-8")
    app.run()
    assert not app.exception and not app.error
    assert len(app.dataframe[1].value) == 1
    assert "评估耗时 (s)" not in app.dataframe[0].value
    next(w for w in app.selectbox if w.label == "问题（Problem）").set_value("poisson_1d").run()
    assert set(app.multiselect[0].value) == {"A", "B"}
    app.multiselect[0].set_value(["A"]).run()
    app.selectbox(key="language").set_value("English").run()
    assert app.multiselect[0].value == ["A"]
    summary, raw = [item.value for item in app.dataframe]
    assert len(summary) == 1 and len(raw) == 2
    assert raw["Included"].sum() == summary["Seeds"].iloc[0] == 1
    assert summary["Evaluation (s)"].iloc[0] == 0.001
    dots = chart(app, "Accuracy vs. wall time")["data"][0]
    assert dots["name"] == "A" and len(dots["x"]) == 1
    np.testing.assert_allclose(dots["y"], raw.loc[raw["Included"], "Rel-L2"])
    app.multiselect[0].set_value([]).run()
    assert not app.dataframe and not app.exception
