"""Headless run of the whole dashboard: every tab renders from the committed reports."""

from pathlib import Path

import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def _run(monkeypatch) -> AppTest:
    monkeypatch.chdir(ROOT)                       # the app reads ./reports
    monkeypatch.delenv("SNAPSHOT_URL", raising=False)
    st.cache_data.clear()
    return AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=90).run()


def test_every_tab_renders_without_an_exception(monkeypatch):
    app = _run(monkeypatch)
    assert not app.exception
    labels = [t.label for t in app.tabs]
    assert "EDA" in labels and "Health" in labels


def test_the_eda_tab_shows_statistics_and_responds_to_the_metric_choice(monkeypatch):
    app = _run(monkeypatch)
    picker = next(s for s in app.selectbox if s.key == "eda_metric")
    for metric in ("aqi", "precipitation", "wind_direction"):
        picker.set_value(metric).run()
        assert not app.exception
    text = " ".join(m.value for m in app.markdown)
    assert "What the data shows" in text and "prevailing direction" in text
