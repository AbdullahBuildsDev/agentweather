"""Pure chart and table builders for the dashboard, kept free of Streamlit so they test.

Colours come from the data-viz categorical slots (blue, orange) for the two cities and the
reserved status ramp for drift and alerts; magnitude uses a single hue. Every figure uses
one axis.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from agentweather.agents.report_agent import _UNITS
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


def aqi_color(value: float | None) -> str:
    """US-AQI band colour: green / yellow / orange / red (grey when unknown)."""
    if value is None:
        return "#9c9c9c"
    if value <= 50:
        return STATUS_COLORS["good"]
    if value <= 100:
        return STATUS_COLORS["warning"]
    if value <= 150:
        return STATUS_COLORS["serious"]
    return STATUS_COLORS["critical"]


def unit(metric: str) -> str:
    return _UNITS.get(metric, "")


def comparison_table(ledger: dict) -> pd.DataFrame:
    """Current forecast value per metric, one column per city, for a side-by-side view."""
    forecasts = ledger.get("forecasts", {})
    rows = []
    for metric in settings.TARGET_METRICS:
        row = {"metric": metric.replace("_", " ")}
        for city_key in settings.CITIES:
            reading = forecasts.get(city_key, {}).get("metrics", {}).get(metric, {})
            value = reading.get("value")
            row[_city_name(city_key)] = ("n/a" if value is None
                                         else f"{round(value, 1)}{unit(metric)}")
        rows.append(row)
    return pd.DataFrame(rows)


def history_figure(history: pd.DataFrame, metric: str) -> go.Figure | None:
    """One metric's forecast value over time, by city - one axis, one line per city."""
    if history is None or history.empty or metric not in history.columns:
        return None
    hist = history.copy()
    hist["generated_at"] = pd.to_datetime(hist["generated_at"], utc=True)
    fig = go.Figure()
    drawn = False
    for city_key in settings.CITIES:
        sub = hist[hist["city"] == city_key].sort_values("generated_at")
        if sub.empty:
            continue
        drawn = True
        fig.add_scatter(x=sub["generated_at"], y=sub[metric], mode="lines+markers",
                        name=_city_name(city_key),
                        line={"color": CITY_COLORS.get(city_key, MAGNITUDE_HUE), "width": 2},
                        marker={"size": 6})
    if not drawn:
        return None
    fig.update_layout(yaxis_title=f"{metric.replace('_', ' ')}{unit(metric)}")
    return _base_layout(fig)


def city_map_figure(ledger: dict, metric: str = "aqi") -> go.Figure | None:
    """The two cities on a map, each marker coloured by its forecast value."""
    forecasts = ledger.get("forecasts", {})
    lats, lons, names, colors, hover = [], [], [], [], []
    for city_key, city in settings.CITIES.items():
        reading = forecasts.get(city_key, {}).get("metrics", {}).get(metric, {})
        value = reading.get("value")
        lats.append(city.latitude)
        lons.append(city.longitude)
        names.append(city.name)
        colors.append(aqi_color(value) if metric == "aqi" else MAGNITUDE_HUE)
        shown = "n/a" if value is None else f"{round(value, 1)}{unit(metric)}"
        hover.append(f"{city.name}: {shown}")
    if not lats:
        return None
    fig = go.Figure(go.Scattermap(
        lat=lats, lon=lons, text=names, mode="markers+text",
        marker={"size": 20, "color": colors}, textposition="top center",
        textfont={"color": TEXT_PRIMARY, "size": 13}, hovertext=hover, hoverinfo="text"))
    fig.update_layout(
        map={"style": "carto-positron",
             "center": {"lat": sum(lats) / len(lats), "lon": sum(lons) / len(lons)},
             "zoom": 4.2},
        height=420, margin={"l": 0, "r": 0, "t": 0, "b": 0})
    return fig


def drift_table(drift: dict) -> pd.DataFrame:
    """Flatten the ledger's drift section into a tidy per-metric table."""
    rows = []
    for city_key, metrics in (drift or {}).items():
        for metric, result in metrics.items():
            rows.append({"city": _city_name(city_key), "metric": metric,
                         "psi": result.get("psi"), "status": result.get("status")})
    return pd.DataFrame(rows)
