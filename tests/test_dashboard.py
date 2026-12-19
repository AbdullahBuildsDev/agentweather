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
