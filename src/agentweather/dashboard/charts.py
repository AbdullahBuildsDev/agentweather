"""Pure chart and table builders for the dashboard, kept free of Streamlit so they test.

Colours come from the data-viz categorical slots (blue, orange) for the two cities and the
reserved status ramp for drift and alerts; magnitude uses a single hue. Every figure uses
one axis.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from agentweather.config import settings

# Categorical slots 1-2 (validated) for the two cities; a single hue for magnitude.
CITY_COLORS = {"islamabad": "#257de0", "lahore": "#f47230"}
MAGNITUDE_HUE = "#257de0"
# Reserved status ramp - never reused as a series colour.
STATUS_COLORS = {"good": "#008a17", "warning": "#f2a600", "serious": "#f47230",
                 "critical": "#ec4647", "insufficient_data": "#9c9c9c", "drift": "#ec4647",
                 "ok": "#008a17"}
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e6e6e6"

LOW_SKILL_R2 = settings.LOW_SKILL_R2


def _city_name(city_key: str) -> str:
    city = settings.CITIES.get(city_key)
    return city.name if city else city_key


def _base_layout(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        height=height, margin={"l": 10, "r": 10, "t": 30, "b": 10},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"color": TEXT_PRIMARY, "size": 13},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
    )
    fig.update_xaxes(showgrid=False, color=TEXT_SECONDARY, linecolor=GRID)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, color=TEXT_SECONDARY)
    return fig


def best_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    """The champion (best) row per city and metric from the model-metrics report."""
    if metrics.empty or "is_best" not in metrics.columns:
        return metrics
    return metrics[metrics["is_best"]].copy()


def skill_figure(metrics: pd.DataFrame) -> go.Figure:
    """R2 of the champion per target, by city - one unitless axis, comparable across metrics."""
    best = best_metrics(metrics)
    fig = go.Figure()
    for city_key in settings.CITIES:
        sub = best[best["city"] == city_key].sort_values("metric")
        fig.add_bar(name=_city_name(city_key), x=sub["metric"], y=sub["r2"],
                    marker_color=CITY_COLORS.get(city_key, MAGNITUDE_HUE),
                    marker_line_width=0)
    fig.add_hline(y=LOW_SKILL_R2, line_dash="dot", line_color=TEXT_SECONDARY,
                  annotation_text="low-skill threshold", annotation_position="top left",
                  annotation_font_color=TEXT_SECONDARY)
    fig.update_layout(barmode="group", yaxis_title="R² (higher is better)")
    return _base_layout(fig)


def importance_figure(importance: pd.DataFrame, city_key: str, metric: str,
                      top: int = 10) -> go.Figure | None:
    """Top SHAP features (mean |SHAP|) for one city and metric - magnitude, single hue."""
    sub = importance[(importance["city"] == city_key) & (importance["metric"] == metric)]
    if sub.empty:
        return None
    sub = sub.nsmallest(top, "rank").sort_values("mean_abs_shap")
    fig = go.Figure(go.Bar(
        x=sub["mean_abs_shap"], y=sub["feature"], orientation="h",
        marker_color=MAGNITUDE_HUE, marker_line_width=0))
    fig.update_layout(xaxis_title="mean |SHAP|")
    return _base_layout(fig, height=max(320, 28 * len(sub)))


def drift_table(drift: dict) -> pd.DataFrame:
    """Flatten the ledger's drift section into a tidy per-metric table."""
    rows = []
    for city_key, metrics in (drift or {}).items():
        for metric, result in metrics.items():
            rows.append({"city": _city_name(city_key), "metric": metric,
                         "psi": result.get("psi"), "status": result.get("status")})
    return pd.DataFrame(rows)
