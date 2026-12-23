"""Pure chart and table builders for the dashboard, kept free of Streamlit so they test.

Colours come from the data-viz categorical slots (blue, orange) for the two cities and the
reserved status ramp for drift and alerts; magnitude uses a single hue. Every figure uses
one axis.
"""

from __future__ import annotations

import itertools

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
# Alert severities (settings.ALERT_RULES use advisory / warning / severe) mapped onto the
# status ramp, so each level has its own colour rather than falling back to grey.
SEVERITY_COLORS = {"advisory": "#f2a600", "warning": "#f47230", "severe": "#ec4647"}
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


# Full US-AQI scale: the six official bands, each with its colour and category name. The
# earlier version stopped at red (>150), but Lahore's winter smog reaches ~500.
_AQI_BANDS = [
    (50, "#008a17", "Good"),
    (100, "#f2a600", "Moderate"),
    (150, "#f47230", "Unhealthy (sensitive)"),
    (200, "#ec4647", "Unhealthy"),
    (300, "#8f3f97", "Very unhealthy"),
    (float("inf"), "#7e0023", "Hazardous"),
]


def aqi_color(value: float | None) -> str:
    """US-AQI band colour across all six official bands (grey when unknown)."""
    if value is None:
        return "#9c9c9c"
    return next(colour for ceiling, colour, _ in _AQI_BANDS if value <= ceiling)


def aqi_category(value: float | None) -> str:
    """US-AQI category name (empty when unknown), e.g. 'Unhealthy'."""
    if value is None:
        return ""
    return next(name for ceiling, _, name in _AQI_BANDS if value <= ceiling)


def unit(metric: str) -> str:
    return settings.METRIC_UNITS.get(metric, "")


def metric_label(metric: str) -> str:
    """A display name with its unit, e.g. 'Precipitation probability (%)' or 'AQI (US AQI)'."""
    name = metric.replace("_", " ").capitalize().replace("Aqi", "AQI").replace("Uv", "UV")
    suffix = unit(metric).strip()
    return f"{name} ({suffix})" if suffix else name


def style_comparison(table: pd.DataFrame):
    """The comparison table with one decimal and the AQI row tinted by its US AQI band."""
    cities = [c for c in table.columns if c != "Metric"]

    def tint(row: pd.Series) -> list[str]:
        if row["Metric"] != metric_label("aqi"):
            return [""] * len(row)
        return ["" if c == "Metric" or pd.isna(row[c]) else
                f"background-color:{aqi_color(row[c])}33;font-weight:600" for c in row.index]

    return table.style.apply(tint, axis=1).format(
        {c: "{:.1f}" for c in cities}, na_rep="n/a")


def comparison_table(ledger: dict) -> pd.DataFrame:
    """Current forecast value per metric, one numeric column per city, for a side-by-side view.

    Values stay numeric (the unit moves into the metric label) so the city columns sort.
    """
    forecasts = ledger.get("forecasts", {})
    rows = []
    for metric in settings.TARGET_METRICS:
        row = {"Metric": metric_label(metric)}
        for city_key in settings.CITIES:
            reading = forecasts.get(city_key, {}).get("metrics", {}).get(metric, {})
            value = reading.get("value")
            row[_city_name(city_key)] = None if value is None else round(value, 1)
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


def _error(forecast: pd.Series, actual: pd.Series, metric: str) -> pd.Series:
    """Forecast minus actual; a wind direction error wraps around the compass."""
    diff = forecast - actual
    return (diff + 180) % 360 - 180 if metric == "wind_direction" else diff


def forecast_vs_actual(history: pd.DataFrame, observed: pd.DataFrame, city_key: str,
                       metric: str) -> pd.DataFrame:
    """Forecasts for one city and metric beside what was later observed at the target time.

    Only forecasts whose target hour has been observed are kept. Columns: time, forecast,
    actual, error.
    """
    empty = pd.DataFrame(columns=["time", "forecast", "actual", "error"])
    if (history is None or history.empty or observed is None or observed.empty
            or metric not in history.columns or metric not in observed.columns):
        return empty
    f = history[history["city"] == city_key][["timestamp", metric]].copy()
    o = observed[observed["city"] == city_key][["timestamp", metric]].copy()
    f["timestamp"] = pd.to_datetime(f["timestamp"], utc=True)
    o["timestamp"] = pd.to_datetime(o["timestamp"], utc=True)
    joined = f.merge(o, on="timestamp", suffixes=("_f", "_a")).dropna()
    if joined.empty:
        return empty
    joined = joined.sort_values("timestamp")
    out = pd.DataFrame({"time": joined["timestamp"], "forecast": joined[f"{metric}_f"],
                        "actual": joined[f"{metric}_a"]})
    out["error"] = _error(out["forecast"], out["actual"], metric)
    return out.reset_index(drop=True)


def next_scoring_time(history: pd.DataFrame, observed: pd.DataFrame,
                      city_key: str) -> pd.Timestamp | None:
    """The target hour of the earliest forecast that has not been observed yet, if any."""
    if history is None or history.empty:
        return None
    targets = pd.to_datetime(history.loc[history["city"] == city_key, "timestamp"], utc=True)
    if observed is not None and not observed.empty:
        seen = pd.to_datetime(observed.loc[observed["city"] == city_key, "timestamp"], utc=True)
        if not seen.empty:
            targets = targets[targets > seen.max()]
    return None if targets.empty else targets.min()


def forecast_error_table(history: pd.DataFrame, observed: pd.DataFrame,
                         city_key: str) -> pd.DataFrame:
    """Per metric: how many forecasts were scored, their mean absolute error and bias."""
    rows = []
    for metric in settings.TARGET_METRICS:
        frame = forecast_vs_actual(history, observed, city_key, metric)
        if frame.empty:
            continue
        rows.append({"metric": f"{metric.replace('_', ' ')}{unit(metric)}",
                     "forecasts scored": len(frame),
                     "mean abs error": round(float(frame["error"].abs().mean()), 2),
                     "bias (forecast - actual)": round(float(frame["error"].mean()), 2)})
    return pd.DataFrame(rows)


def forecast_actual_figure(frame: pd.DataFrame, metric: str) -> go.Figure | None:
    """Forecast and observed value of one metric at the same target hours."""
    if frame is None or frame.empty:
        return None
    fig = go.Figure()
    fig.add_scatter(x=frame["time"], y=frame["actual"], mode="lines", name="Observed",
                    line={"color": TEXT_PRIMARY, "width": 2})
    fig.add_scatter(x=frame["time"], y=frame["forecast"], mode="lines+markers",
                    name="Forecast made 24h earlier",
                    line={"color": MAGNITUDE_HUE, "width": 2, "dash": "dot"},
                    marker={"size": 6})
    fig.update_layout(yaxis_title=f"{metric.replace('_', ' ')}{unit(metric)}")
    return _base_layout(fig)


def activity_figure(daily: list[dict]) -> go.Figure | None:
    """LLM calls per day, split into usable and failed, with the template fallbacks."""
    if not daily:
        return None
    frame = pd.DataFrame(daily)
    fig = go.Figure()
    fig.add_bar(x=frame["day"], y=frame["ok"], name="Usable", marker_color=STATUS_COLORS["good"])
    fig.add_bar(x=frame["day"], y=frame["failed"], name="Failed",
                marker_color=SEVERITY_COLORS["severe"])
    fig.add_scatter(x=frame["day"], y=frame["template_fallbacks"], mode="lines+markers",
                    name="Template fallbacks", line={"color": SEVERITY_COLORS["advisory"]})
    fig.update_layout(barmode="stack", yaxis_title="calls per day")
    return _base_layout(fig, height=300)


def activity_totals(activity: dict) -> dict:
    """Headline numbers for the activity panel from the published summary."""
    daily = activity.get("daily") or []
    calls = sum(d["calls"] for d in daily)
    ok = sum(d["ok"] for d in daily)
    weights = [(d["median_latency_ms"], d["calls"]) for d in daily
               if d.get("median_latency_ms") is not None]
    latency = (sum(v * w for v, w in weights) / sum(w for _, w in weights)) if weights else None
    return {"calls": calls, "success_rate": (ok / calls) if calls else None,
            "latency_ms": latency,
            "fallbacks": sum(d["template_fallbacks"] for d in daily)}


AUDIENCES = {"public": "General public", "sensitive": "Sensitive groups",
             "outdoor_workers": "Outdoor workers"}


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
                         "psi": result.get("psi"), "threshold": result.get("threshold"),
                         "status": result.get("status")})
    return pd.DataFrame(rows)


def drift_status_color(status: str) -> str:
    """Colour for a drift status, from the reserved status ramp."""
    if status == "drift":
        return STATUS_COLORS["drift"]
    if status == "insufficient_data":
        return STATUS_COLORS["insufficient_data"]
    return STATUS_COLORS["ok"]


# --- EDA ----------------------------------------------------------------------

_MONTH_LABELS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def eda_stats_table(summary: dict, metric: str) -> pd.DataFrame:
    """One row per city: the distribution and persistence facts for a metric."""
    rows = []
    for city_key, data in summary.get("metrics", {}).get(metric, {}).items():
        s = data["stats"]
        rows.append({"city": _city_name(city_key), "mean": s["mean"], "std": s["std"],
                     "min": s["min"], "median": s["median"], "p95": s["p95"], "max": s["max"],
                     "missing %": s["missing_pct"], "zero share": s["zero_share"],
                     "beyond 1.5 IQR": s["outlier_share"], "24h autocorrelation": s["autocorr_24h"]})
    return pd.DataFrame(rows)


def eda_histogram_figure(summary: dict, metric: str) -> go.Figure | None:
    """Distribution of a metric for both cities on shared bins."""
    per_city = summary.get("metrics", {}).get(metric, {})
    if not per_city:
        return None
    fig = go.Figure()
    for city_key, data in per_city.items():
        edges = data["histogram"]["edges"]
        centres = [(a + b) / 2 for a, b in itertools.pairwise(edges)]
        total = sum(data["histogram"]["counts"]) or 1
        fig.add_bar(name=_city_name(city_key), x=centres,
                    y=[c / total for c in data["histogram"]["counts"]],
                    marker_color=CITY_COLORS.get(city_key, MAGNITUDE_HUE), opacity=0.65,
                    marker_line_width=0)
    fig.update_layout(barmode="overlay", yaxis_title="share of hours",
                      xaxis_title=f"{metric.replace('_', ' ')}{unit(metric)}")
    return _base_layout(fig)


def eda_profile_figure(summary: dict, metric: str, kind: str) -> go.Figure | None:
    """Average by hour of day (UTC) or by month, one line per city."""
    per_city = summary.get("metrics", {}).get(metric, {})
    if not per_city or kind not in ("hourly", "monthly"):
        return None
    labels = list(range(24)) if kind == "hourly" else _MONTH_LABELS
    fig = go.Figure()
    for city_key, data in per_city.items():
        fig.add_scatter(x=labels, y=data[kind], mode="lines+markers", name=_city_name(city_key),
                        line={"color": CITY_COLORS.get(city_key, MAGNITUDE_HUE), "width": 2},
                        marker={"size": 5})
    fig.update_layout(xaxis_title="hour of day (UTC)" if kind == "hourly" else "month",
                      yaxis_title=f"mean {metric.replace('_', ' ')}{unit(metric)}")
    return _base_layout(fig, height=320)


def eda_correlation_figure(summary: dict, city_key: str) -> go.Figure | None:
    """Pearson correlation between the metrics for one city."""
    block = summary.get("correlations", {}).get(city_key)
    if not block:
        return None
    names = [m.replace("_", " ") for m in block["metrics"]]
    fig = go.Figure(go.Heatmap(z=block["matrix"], x=names, y=names, zmin=-1, zmax=1,
                               colorscale="RdBu_r", text=block["matrix"],
                               texttemplate="%{text:.2f}", showscale=True))
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return _base_layout(fig, height=460)


# --- stored logs ----------------------------------------------------------------

def _stamp(frame: pd.DataFrame) -> pd.Series:
    return pd.to_datetime(frame["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M")


def failures_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Failed LLM calls and agent steps, newest first, from the persisted failure log."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"time (UTC)": _stamp(frame), "component": frame["component"],
                        "city": frame["city"], "message": frame["message"]})
    return out.reset_index(drop=True)


def calls_table(frame: pd.DataFrame) -> pd.DataFrame:
    """LLM calls with status and latency, from the persisted agent-call log."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"time (UTC)": _stamp(frame), "agent": frame["agent"],
                        "model": frame["model"], "status": frame["status"],
                        "latency (ms)": frame["latency_ms"].round(0),
                        "note": frame["error"].fillna("")})
    return out.reset_index(drop=True)


def drift_events_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Drift events with the action taken, from the persisted drift log."""
    if frame is None or frame.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"time (UTC)": _stamp(frame), "city": frame["city"],
                        "metric": frame["metric"], "type": frame["drift_type"],
                        "score": frame["score"].round(3), "threshold": frame["threshold"].round(3),
                        "action": frame["action"]})
    return out.reset_index(drop=True)


def model_drift_table(model_drift: dict) -> pd.DataFrame:
    """Recent forecast error against the champion's registered error, per city and metric."""
    rows = []
    for city_key, metrics in (model_drift or {}).items():
        for metric, r in metrics.items():
            rows.append({"city": _city_name(city_key), "metric": metric,
                         "recent RMSE": r.get("recent_rmse"), "expected RMSE": r.get("expected_rmse"),
                         "ratio": r.get("ratio"), "limit": r.get("threshold"),
                         "pairs": r.get("n"), "status": r.get("status")})
    return pd.DataFrame(rows)
