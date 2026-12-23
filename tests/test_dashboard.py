"""Dashboard chart and table builders, and the snapshot round-trip (no Streamlit runtime)."""

import pandas as pd
import plotly.graph_objects as go

from agentweather.config import settings
from agentweather.dashboard import charts, snapshot


def _metrics() -> pd.DataFrame:
    rows = [
        {"city": "islamabad", "metric": "aqi", "model": "ridge", "rmse": 19.1, "r2": 0.6,
         "is_best": True, "beats_baseline": True, "beats_climatology": True, "low_skill": False},
        {"city": "islamabad", "metric": "aqi", "model": "baseline", "rmse": 20.0, "r2": 0.5,
         "is_best": False, "beats_baseline": False, "beats_climatology": False,
         "low_skill": False},
        {"city": "lahore", "metric": "wind_direction", "model": "ridge", "rmse": 80.0,
         "r2": 0.05, "is_best": True, "beats_baseline": True, "beats_climatology": False,
         "low_skill": True},
    ]
    return pd.DataFrame(rows)


def test_best_metrics_keeps_only_the_champion_row():
    best = charts.best_metrics(_metrics())
    assert len(best) == 2
    assert set(best["model"]) == {"ridge"}


def test_skill_figure_plots_one_bar_series_per_city():
    fig = charts.skill_figure(_metrics())
    assert isinstance(fig, go.Figure)
    assert {t.name for t in fig.data} == {"Islamabad", "Lahore"}


def test_importance_figure_returns_none_when_no_rows_match():
    imp = pd.DataFrame({"city": ["islamabad"], "metric": ["aqi"], "model": ["ridge"],
                        "rank": [1], "feature": ["uv_index"], "mean_abs_shap": [1.0]})
    assert charts.importance_figure(imp, "lahore", "aqi") is None
    assert isinstance(charts.importance_figure(imp, "islamabad", "aqi"), go.Figure)


def test_drift_table_flattens_the_ledger_section():
    drift = {"islamabad": {"aqi": {"psi": 0.1, "status": "ok"},
                           "temperature": {"psi": None, "status": "insufficient_data"}}}
    table = charts.drift_table(drift)
    assert list(table["status"]) == ["ok", "insufficient_data"]
    assert set(table["metric"]) == {"aqi", "temperature"}


def test_aqi_color_follows_the_us_aqi_bands():
    assert charts.aqi_color(30) == charts.STATUS_COLORS["good"]
    assert charts.aqi_color(160) == charts.STATUS_COLORS["critical"]
    assert charts.aqi_color(None) == "#9c9c9c"


def _ledger():
    return {"forecasts": {
        "islamabad": {"metrics": {"aqi": {"value": 150.0}, "temperature": {"value": 10.0}}},
        "lahore": {"metrics": {"aqi": {"value": 180.0}, "temperature": {"value": 12.0}}}}}


def test_comparison_table_has_one_column_per_city():
    table = charts.comparison_table(_ledger())
    assert "Islamabad" in table.columns and "Lahore" in table.columns
    assert len(table) == len(settings.TARGET_METRICS)


def test_city_map_figure_plots_both_cities():
    fig = charts.city_map_figure(_ledger(), "aqi")
    assert isinstance(fig, go.Figure)
    assert len(fig.data[0].lat) == 2


def test_history_figure_needs_matching_rows():
    assert charts.history_figure(pd.DataFrame(), "aqi") is None
    hist = pd.DataFrame({"city": ["islamabad", "islamabad"],
                         "generated_at": ["2026-01-01T00:00:00+00:00", "2026-01-02T00:00:00+00:00"],
                         "aqi": [150.0, 160.0]})
    assert isinstance(charts.history_figure(hist, "aqi"), go.Figure)


def test_snapshot_round_trips_through_a_file(tmp_path):
    ledger = {"forecasts": {"islamabad": {"metrics": {"aqi": {"value": 150.0}}}},
              "alerts": [], "errors": []}
    path = snapshot.write_snapshot(ledger, tmp_path / "snap.json")
    loaded = snapshot.load_snapshot(path)
    assert loaded["forecasts"]["islamabad"]["metrics"]["aqi"]["value"] == 150.0
    assert "snapshot_at" in loaded


def test_load_snapshot_returns_none_when_missing(tmp_path):
    assert snapshot.load_snapshot(tmp_path / "nope.json") is None


def test_log_tables_are_tidy_and_tolerate_empty_input():
    failures = pd.DataFrame({"timestamp": ["2026-12-20T05:00:00+00:00"], "city": ["system"],
                             "component": ["llm"], "message": ["boom"]})
    assert list(charts.failures_table(failures).columns) == ["time (UTC)", "component", "city", "message"]
    assert charts.failures_table(failures).loc[0, "time (UTC)"] == "2026-12-20 05:00"
    calls = pd.DataFrame({"timestamp": ["2026-12-20T05:00:00+00:00"], "agent": ["report"],
                          "model": ["m"], "status": ["ok"], "latency_ms": [123.4], "error": [None]})
    assert charts.calls_table(calls).loc[0, "latency (ms)"] == 123.0
    events = pd.DataFrame({"timestamp": ["2026-12-20T05:00:00+00:00"], "city": ["lahore"],
                           "metric": ["aqi"], "drift_type": ["data"], "score": [9.1234],
                           "threshold": [3.0], "action": ["team_alerted"]})
    assert charts.drift_events_table(events).loc[0, "score"] == 9.123
    for builder in (charts.failures_table, charts.calls_table, charts.drift_events_table):
        assert builder(pd.DataFrame()).empty and builder(None).empty


def test_model_drift_table_flattens_the_ledger_section():
    section = {"lahore": {"aqi": {"recent_rmse": 40.0, "expected_rmse": 20.0, "ratio": 2.0,
                                  "threshold": 1.5, "n": 48, "status": "drift"}}}
    table = charts.model_drift_table(section)
    assert table.loc[0, ["city", "metric", "ratio", "status"]].tolist() == ["Lahore", "aqi", 2.0, "drift"]
    assert charts.model_drift_table({}).empty


def test_history_rows_keep_the_newest_forecast_per_target_within_the_window():
    stored = pd.DataFrame({
        "city": ["lahore", "lahore", "lahore"],
        "timestamp": ["2026-12-24T01:00:00+00:00", "2026-12-24T02:00:00+00:00",
                      "2026-12-10T01:00:00+00:00"],
        "generated_at": ["2026-12-23T01:00:00+00:00", "2026-12-23T02:00:00+00:00",
                         "2026-12-09T01:00:00+00:00"],
        "aqi": [100.0, 110.0, 50.0]})
    current = pd.DataFrame({"city": ["lahore"], "timestamp": ["2026-12-24T02:00:00+00:00"],
                            "generated_at": ["2026-12-23T02:00:00+00:00"], "aqi": [120.0]})
    rows = snapshot.history_rows(stored, current)
    assert [r["aqi"] for r in rows] == [100.0, 120.0]       # old row dropped, newest wins
    assert snapshot.history_rows(None, None) == []


def test_history_rows_survive_a_json_round_trip(tmp_path):
    frame = pd.DataFrame({"city": ["lahore"], "timestamp": ["2026-12-24T02:00:00+00:00"],
                          "generated_at": ["2026-12-23T02:00:00+00:00"], "aqi": [1.5]})
    ledger = {"history": snapshot.history_rows(frame)}
    loaded = snapshot.load_snapshot(snapshot.write_snapshot(ledger, tmp_path / "s.json"))
    assert loaded["history"][0]["aqi"] == 1.5


def test_metric_labels_are_readable_and_carry_the_unit():
    assert charts.metric_label("aqi") == "AQI (US AQI)"
    assert charts.metric_label("precipitation_probability") == "Precipitation probability (%)"
    assert charts.metric_label("uv_index").startswith("UV index")


def test_the_comparison_table_tints_only_the_aqi_row():
    table = charts.comparison_table(_ledger())
    html_text = charts.style_comparison(table).to_html()
    assert html_text.count("background-color") == 2           # one cell per city, AQI row only
    assert charts.aqi_color(180.0)[1:].lower() in html_text.lower()
