"""Forecast vs actual, the agent activity summary and the snapshot sections that feed them."""
import json
from datetime import UTC, datetime, timedelta

import pandas as pd

from agentweather.agents import graph
from agentweather.config import settings
from agentweather.dashboard import charts, snapshot
from agentweather.monitoring import activity


def _history():
    return pd.DataFrame({
        "city": ["lahore"] * 3,
        "timestamp": ["2026-12-24T01:00:00+00:00", "2026-12-24T02:00:00+00:00",
                      "2026-12-24T03:00:00+00:00"],
        "aqi": [100.0, 120.0, 140.0], "wind_direction": [350.0, 10.0, 90.0]})


def _observed():
    return pd.DataFrame({
        "city": ["lahore", "lahore", "islamabad"],
        "timestamp": ["2026-12-24T01:00:00+00:00", "2026-12-24T02:00:00+00:00",
                      "2026-12-24T01:00:00+00:00"],
        "aqi": [110.0, 100.0, 5.0], "wind_direction": [10.0, 350.0, 0.0]})


def test_only_forecasts_whose_target_hour_was_observed_are_scored():
    out = charts.forecast_vs_actual(_history(), _observed(), "lahore", "aqi")
    assert list(out["forecast"]) == [100.0, 120.0]          # the 03:00 target has no actual yet
    assert list(out["error"]) == [-10.0, 20.0]


def test_wind_direction_error_wraps_around_the_compass():
    out = charts.forecast_vs_actual(_history(), _observed(), "lahore", "wind_direction")
    assert list(out["error"]) == [-20.0, 20.0]              # 350 vs 10 is 20 degrees off, not 340


def test_the_error_table_summarises_each_scored_metric():
    table = charts.forecast_error_table(_history(), _observed(), "lahore")
    aqi = table[table["metric"].str.startswith("aqi")].iloc[0]
    assert aqi["forecasts scored"] == 2 and aqi["mean abs error"] == 15.0
    assert aqi["bias (forecast - actual)"] == 5.0


def test_nothing_is_scored_without_observations():
    assert charts.forecast_vs_actual(_history(), pd.DataFrame(), "lahore", "aqi").empty
    assert charts.forecast_actual_figure(pd.DataFrame(), "aqi") is None
    assert charts.forecast_error_table(_history(), pd.DataFrame(), "lahore").empty


def test_observed_rows_keep_recent_values_only():
    raw = pd.DataFrame({"city": ["lahore", "lahore"],
                        "timestamp": ["2026-12-01T00:00:00+00:00", "2026-12-24T00:00:00+00:00"],
                        "aqi": [1.0, 2.0], "temperature": [3.0, 4.0], "extra": [0, 0]})
    rows = snapshot.observed_rows(raw, days=2)
    assert len(rows) == 1 and rows[0]["aqi"] == 2.0 and "extra" not in rows[0]
    assert snapshot.observed_rows(None) == []


def _calls():
    now = datetime.now(UTC)
    rows = [{"timestamp": now - timedelta(hours=1), "city": "lahore", "agent": "report",
             "status": "ok", "latency_ms": 1000.0},
            {"timestamp": now - timedelta(hours=2), "city": "lahore", "agent": "report",
             "status": "ok", "latency_ms": 3000.0},
            {"timestamp": now - timedelta(hours=3), "city": "lahore", "agent": "report",
             "status": "unavailable", "latency_ms": 0.0},
            {"timestamp": now - timedelta(days=40), "city": "lahore", "agent": "report",
             "status": "ok", "latency_ms": 9.0}]
    return pd.DataFrame(rows)


def _failures():
    now = datetime.now(UTC)
    return pd.DataFrame([
        {"timestamp": now - timedelta(hours=3), "city": "lahore", "component": "report",
         "message": "LLM output rejected for lahore (missing value 1); used template"},
        {"timestamp": now - timedelta(hours=3), "city": "lahore", "component": "forecast",
         "message": "stale data"}])


def test_activity_counts_calls_latency_and_template_fallbacks():
    summary = activity.summarize(_calls(), _failures())
    totals = charts.activity_totals(summary)
    assert totals["calls"] == 3 and totals["fallbacks"] == 1      # the 40 day old call is out
    assert round(totals["success_rate"], 2) == 0.67
    agent = summary["by_agent"][0]
    assert agent["agent"] == "report" and agent["failed"] == 1
    assert charts.activity_figure(summary["daily"]) is not None


def test_activity_with_no_logs_is_empty():
    assert activity.summarize(None, None) == {"daily": [], "by_agent": []}
    assert charts.activity_totals({})["success_rate"] is None


class _Store:
    def __init__(self, broken=()):
        self.broken = broken

    def read(self, name):
        if name in self.broken:
            raise RuntimeError("store down")


def test_one_failing_section_does_not_lose_the_snapshot(tmp_path, monkeypatch):
    target = tmp_path / "snap.json"
    monkeypatch.setenv("SNAPSHOT_OUT", str(target))
    ledger = {"forecasts": {}, "alerts": []}
    graph.publish_snapshot(ledger, _Store(broken={settings.FG_RAW}))
    saved = json.loads(target.read_text())
    assert "observed" not in saved and saved["activity"] == {"daily": [], "by_agent": []}
    assert "history" in saved


def test_the_next_scoring_time_is_the_first_target_not_yet_observed():
    first = charts.next_scoring_time(_history(), _observed(), "lahore")
    assert first == pd.Timestamp("2026-12-24T03:00:00Z")
    later = _observed().iloc[:0]
    assert charts.next_scoring_time(_history(), later, "lahore") == pd.Timestamp(
        "2026-12-24T01:00:00Z")
    assert charts.next_scoring_time(pd.DataFrame(), _observed(), "lahore") is None
