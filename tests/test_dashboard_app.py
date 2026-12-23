"""Headless run of the whole dashboard: every tab renders from the committed reports."""

from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from agentweather.config import settings
from agentweather.dashboard import app as dashboard_app

ROOT = Path(__file__).resolve().parents[1]


def _run(monkeypatch) -> AppTest:
    monkeypatch.chdir(ROOT)                       # the app reads ./reports
    monkeypatch.setenv("REPORTS_URL", "")
    monkeypatch.setenv("SNAPSHOT_URL", "")      # no network: use the committed snapshot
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


def _stored(rows_by_group):
    def frames():
        return {name: pd.DataFrame(rows) for name, rows in rows_by_group.items()}
    return frames


def _all_cells(app: AppTest) -> str:
    return " ".join(df.value.to_string() for df in app.dataframe)


def test_the_health_tab_lists_failures_from_every_run_not_only_the_latest(monkeypatch):
    # Two failures from two different earlier runs, and none in the snapshot's own ledger.
    monkeypatch.setattr(dashboard_app, "_stored_logs", _stored({
        settings.FG_FAILURE_LOG: [
            {"timestamp": "2026-12-20T05:00:00+00:00", "city": "system", "component": "llm",
             "message": "gpt-oss-120b error: TimeoutError: slow"},
            {"timestamp": "2026-12-18T05:00:00+00:00", "city": "lahore", "component": "forecast",
             "message": "lahore live data is stale (74.1h old)"}],
        settings.FG_AGENT_CALLS: [
            {"timestamp": "2026-12-20T05:00:01+00:00", "city": "system", "agent": "report",
             "model": "gpt-oss-120b", "status": "error", "latency_ms": 30012.0,
             "error": "TimeoutError: slow", "prompt": "p", "response": ""}]}))
    app = _run(monkeypatch)
    assert not app.exception
    cells = _all_cells(app)
    assert "TimeoutError: slow" in cells and "lahore live data is stale" in cells
    assert "Failures logged (all runs)" in [m.label for m in app.metric]
    assert next(m.value for m in app.metric if m.label == "Failures logged (all runs)") == "2"


def test_the_drift_tab_shows_logged_events_and_model_drift(monkeypatch):
    monkeypatch.setattr(dashboard_app, "_stored_logs", _stored({
        settings.FG_DRIFT_LOG: [
            {"timestamp": "2026-12-20T05:00:00+00:00", "city": "lahore", "metric": "aqi",
             "drift_type": "model", "score": 2.4, "threshold": 1.5,
             "action": "team_alerted; retrain_requested"}]}))
    app = _run(monkeypatch)
    assert not app.exception
    assert "retrain_requested" in _all_cells(app)


def test_logs_attached_to_the_ledger_are_the_fallback_when_the_store_is_empty(monkeypatch):
    monkeypatch.setattr(dashboard_app, "_stored_logs", dict)
    ledger_logs = {settings.FG_FAILURE_LOG: [
        {"timestamp": "2026-12-20T05:00:00+00:00", "city": "system", "component": "drift",
         "message": "no raw observations available"}]}
    monkeypatch.setattr(dashboard_app, "_ledger", lambda: {
        "forecasts": {}, "alerts": [], "reports": {}, "drift": {}, "errors": [],
        "logs": ledger_logs})
    app = _run(monkeypatch)
    assert not app.exception
    assert "no raw observations available" in _all_cells(app)
