"""The accuracy, activity and alert-audience views render from a published snapshot."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def _snapshot(tmp_path) -> Path:
    base = json.loads((ROOT / "reports" / "forecast_snapshot.json").read_text())
    stamps = pd.date_range("2026-12-22T00:00:00Z", periods=6, freq="h")
    base["history"] = [{"city": c, "timestamp": t.isoformat(), "generated_at": (
        t - pd.Timedelta(hours=24)).isoformat(), "aqi": 100.0 + i, "temperature": 10.0}
        for c in ("islamabad", "lahore") for i, t in enumerate(stamps)]
    base["observed"] = [{"city": c, "timestamp": t.isoformat(), "aqi": 105.0, "temperature": 9.0}
                        for c in ("islamabad", "lahore") for t in stamps]
    base["activity"] = {
        "daily": [{"day": "2026-12-22", "calls": 4, "ok": 3, "failed": 1,
                   "median_latency_ms": 1500.0, "template_fallbacks": 1}],
        "by_agent": [{"agent": "report", "calls": 4, "ok": 3, "failed": 1,
                      "median_latency_ms": 1500.0, "p95_latency_ms": 2000.0}]}
    base["alerts"] = [
        {"city": "lahore", "metric": "aqi", "severity": "severe", "audience": "sensitive",
         "message": "Stay indoors.", "value": 300.0},
        {"city": "islamabad", "metric": "aqi", "severity": "severe", "audience": "sensitive",
         "message": "Stay indoors.", "value": 300.0}]
    path = tmp_path / "snap.json"
    path.write_text(json.dumps(base))
    return path


def test_accuracy_activity_and_audience_views_render(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("SNAPSHOT_URL", str(_snapshot(tmp_path)))
    monkeypatch.setenv("REPORTS_URL", "")
    st.cache_data.clear()
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90).run()
    assert not app.exception
    assert "accuracy_metric" in [s.key for s in app.selectbox]
    assert "Template fallbacks" in [m.label for m in app.metric]
    assert any("Sensitive groups (1)" in t.label for t in app.tabs)


def test_cards_are_plain_and_the_page_has_five_top_level_tabs(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("SNAPSHOT_URL", str(_snapshot(tmp_path)))
    monkeypatch.setenv("REPORTS_URL", "")
    st.cache_data.clear()
    app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90).run()
    import re
    cards = [m.value for m in app.markdown if "border-left:5px" in m.value]
    assert len(cards) == 8
    text = re.sub(r"title='[^']*'", "", " ".join(cards))     # the hover text may name the model
    assert "linear model" not in text and "carried forward" not in text
    labels = [t.label for t in app.tabs]
    for label in ("Compare & map", "Trend & accuracy", "Report & alerts", "Data & models",
                  "Monitoring", "EDA", "Drift", "Agent activity", "Health"):
        assert label in labels


def test_the_health_tab_reports_the_hugging_face_copy(tmp_path, monkeypatch):
    base = json.loads(_snapshot(tmp_path).read_text())
    path = tmp_path / "hf.json"
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("REPORTS_URL", "")
    monkeypatch.setenv("SNAPSHOT_URL", str(path))
    for status, expected in (({"consecutive_failures": 0, "last_ok_at": "2026-12-28T12:00:00+00:00"},
                              "Last Hugging Face copy: 28 Dec 12:00 UTC"),
                             ({"consecutive_failures": 3}, "failed for 3 hourly run(s)")):
        path.write_text(json.dumps({**base, "hf_status": status}))
        st.cache_data.clear()
        app = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90).run()
        assert not app.exception
        text = " ".join(m.value for m in [*app.caption, *app.warning])
        assert expected in text
