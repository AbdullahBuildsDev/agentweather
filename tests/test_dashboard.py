"""Dashboard chart and table builders (pure, no Streamlit runtime)."""

import pandas as pd
import plotly.graph_objects as go

from agentweather.dashboard import charts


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
