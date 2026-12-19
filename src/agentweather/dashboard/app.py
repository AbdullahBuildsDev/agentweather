"""AgentWeather dashboard: live forecasts, alerts, the report, model skill and monitoring.

Run with ``streamlit run streamlit_app.py`` locally, or deploy that entrypoint. The page reads
a published snapshot when one exists and otherwise runs the agent graph; every number is the
one the agents produced, and a stale or low-skill value is labelled, never hidden.
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from agentweather.config import settings
from agentweather.dashboard import charts, snapshot

st.set_page_config(page_title="AgentWeather", layout="wide")

SNAPSHOT_FILE = settings.REPORTS_DIR / "forecast_snapshot.json"


@st.cache_data(ttl=900, show_spinner="Loading the latest forecasts...")
def _ledger() -> dict:
    """The latest ledger: a published snapshot if one exists, else a live local run."""
    snap = snapshot.load_snapshot(os.getenv("SNAPSHOT_URL") or SNAPSHOT_FILE)
    if snap is not None:
        return snap
    from agentweather.agents import graph
    from agentweather.store import model_store
    model_store.load()               # restore champions if a cloud bundle exists
    return dict(graph.run())


@st.cache_data(ttl=900)
def _report_csv(name: str) -> pd.DataFrame:
    path = settings.REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(ttl=900)
def _history() -> pd.DataFrame:
    """Past forecasts for the trend view, from the local buffer (grows as runs accumulate)."""
    from agentweather.store.local_store import LocalStore
    frame = LocalStore().read(settings.FG_FORECASTS)
    return frame if frame is not None else pd.DataFrame()


def _label(metric: str) -> str:
    return metric.replace("_", " ").title().replace("Aqi", "AQI").replace("Uv", "UV")


def _card(label: str, number: str, unit: str, tag: str, accent: str) -> str:
    unit_html = f"<span style='font-size:13px;color:#666;font-weight:500'> {unit}</span>" if unit else ""
    return (
        f"<div style='border:1px solid #e6e6e6;border-left:5px solid {accent};"
        f"border-radius:8px;padding:12px 14px;height:120px;margin-bottom:12px;background:#fff;"
        f"display:flex;flex-direction:column;justify-content:space-between'>"
        f"<div style='color:#666;font-size:12px'>{label}</div>"
        f"<div style='font-size:25px;font-weight:600;color:#191919;white-space:nowrap'>"
        f"{number}{unit_html}</div>"
        f"<div style='color:#999;font-size:11px;min-height:14px'>{tag}</div></div>")


def _forecast_cards(forecast: dict) -> None:
    items = list(forecast.get("metrics", {}).items())
    for start in range(0, len(items), 4):
        cols = st.columns(4)
        for col, (metric, reading) in zip(cols, items[start:start + 4]):
            value = reading.get("value")
            number = "n/a" if value is None else f"{round(value, 1)}"
            unit = "" if value is None else charts.unit(metric).strip()
            if metric == "aqi":
                accent = charts.aqi_color(value)
            elif reading.get("low_skill"):
                accent = charts.STATUS_COLORS["warning"]
            else:
                accent = charts.CITY_COLORS.get("islamabad", "#257de0")
            tags = []
            if reading.get("model") == "baseline":
                tags.append("carried forward")
            elif reading.get("model"):
                tags.append(reading["model"])
            if reading.get("low_skill"):
                tags.append("low-skill")
            col.markdown(_card(_label(metric), number, unit, " · ".join(tags), accent),
                         unsafe_allow_html=True)


def _alerts_panel(alerts: list[dict], city_key: str) -> None:
    city_alerts = [a for a in alerts if a.get("city") == city_key]
    if not city_alerts:
        st.success("No weather alerts in effect.")
        return
    for a in city_alerts:
        colour = charts.STATUS_COLORS.get(a.get("severity"), "#666666")
        skill = " · low-skill" if a.get("low_skill") else ""
        st.markdown(
            f"<div style='border-left:4px solid {colour};padding:8px 12px;margin:6px 0;"
            f"background:rgba(0,0,0,0.03)'><b>{a.get('severity', '').upper()}</b> — "
            f"{a.get('message')} <span style='color:#666'>({a.get('audience')}{skill})</span>"
            f"</div>", unsafe_allow_html=True)


def main() -> None:
    st.title("AgentWeather")
    st.caption("24-hour forecasts for Islamabad and Lahore, with alerts, a written outlook "
               "and model monitoring.")

    with st.sidebar:
        st.header("Controls")
        if st.button("Refresh now", use_container_width=True):
            st.cache_data.clear()
        names = {settings.CITIES[k].name: k for k in settings.CITIES}
        city_key = names[st.radio("City", list(names))]

    ledger = _ledger()
    forecasts = ledger.get("forecasts", {})
    forecast = forecasts.get(city_key)
    city_name = settings.CITIES[city_key].name

    if forecast is None:
        st.warning(f"No forecast available for {city_name}. See the health panel below.")
    else:
        if forecast.get("stale"):
            st.warning(f"Live data is {forecast.get('data_age_hours')}h old (stale) — "
                       "the forecast may not reflect current conditions.")
        as_of = pd.to_datetime(forecast["as_of"]).strftime("%Y-%m-%d %H:%M UTC")
        st.subheader(f"{city_name} — next 24 hours")
        st.caption(f"from data as of {as_of}")
        _forecast_cards(forecast)

    tabs = st.tabs(["Compare & map", "Trend", "Report & alerts",
                    "Model skill", "Explainability", "Drift", "Health"])

    with tabs[0]:
        st.subheader("Both cities, next 24 hours")
        st.dataframe(charts.comparison_table(ledger), use_container_width=True, hide_index=True)
        metric = st.selectbox("Map metric", settings.TARGET_METRICS, key="map_metric")
        fig = charts.city_map_figure(ledger, metric)
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)

    with tabs[1]:
        st.subheader("Forecast history")
        history = _history()
        if history.empty:
            st.info("No forecast history yet — it builds up as the hourly agent runs land.")
        else:
            metric = st.selectbox("Metric", settings.TARGET_METRICS, key="trend_metric")
            fig = charts.history_figure(history, metric)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Not enough history for this metric yet.")

    with tabs[2]:
        st.subheader("Alerts")
        _alerts_panel(ledger.get("alerts", []), city_key)
        st.subheader("Outlook")
        st.write(ledger.get("reports", {}).get(city_key) or "No report produced.")

    with tabs[3]:
        metrics = _report_csv("model_metrics.csv")
        if metrics.empty:
            st.info("No model-metrics report found.")
        else:
            st.plotly_chart(charts.skill_figure(metrics), use_container_width=True)
            best = charts.best_metrics(metrics)
            cols = ["city", "metric", "model", "rmse", "r2",
                    "beats_baseline", "beats_climatology", "low_skill"]
            st.dataframe(best[[c for c in cols if c in best.columns]].round(3),
                         use_container_width=True, hide_index=True)
            st.caption("RMSE and R² are on the held-out test window; low-skill marks R² "
                       "below the threshold.")

    with tabs[4]:
        importance = _report_csv("feature_importance.csv")
        metric = st.selectbox("Metric", settings.TARGET_METRICS, key="imp_metric")
        fig = (None if importance.empty
               else charts.importance_figure(importance, city_key, metric))
        if fig is not None:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No SHAP importance available for this city and metric.")

    with tabs[5]:
        table = charts.drift_table(ledger.get("drift", {}))
        if table.empty:
            st.info("No drift results (needs raw history in the store).")
        else:
            st.dataframe(table.round(4), use_container_width=True, hide_index=True)
            st.caption("PSI compares the last week against the same season in earlier years; "
                       "'insufficient_data' means it cannot tell, not that there is no drift.")

    with tabs[6]:
        errors = ledger.get("errors", [])
        c1, c2 = st.columns(2)
        c1.metric("Cities forecast", len(forecasts))
        c2.metric("Issues this run", len(errors))
        if errors:
            for err in errors:
                st.write(f"- {err}")
        else:
            st.success("No issues recorded this run.")


if __name__ == "__main__":
    main()
