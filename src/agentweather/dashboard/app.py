"""AgentWeather dashboard: live forecasts, alerts, the report, model skill and monitoring.

Run with ``streamlit run src/agentweather/dashboard/app.py`` (PYTHONPATH=src). The page runs
the agent graph once per refresh and reads the committed model-skill and SHAP reports; every
number shown is the one the agents produced - a stale or low-skill value is labelled, never
hidden.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from agentweather.agents import graph
from agentweather.agents.report_agent import _UNITS
from agentweather.config import settings
from agentweather.dashboard import charts
from agentweather.store import model_store

st.set_page_config(page_title="AgentWeather", page_icon="⛅", layout="wide")


@st.cache_data(ttl=900, show_spinner="Running the agents...")
def _ledger() -> dict:
    model_store.load()               # restore champions if a cloud bundle exists
    return dict(graph.run())


@st.cache_data(ttl=900)
def _report_csv(name: str) -> pd.DataFrame:
    path = settings.REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _metric_unit(metric: str) -> str:
    return _UNITS.get(metric, "")


def _forecast_tiles(forecast: dict) -> None:
    metrics = forecast.get("metrics", {})
    cols = st.columns(4)
    for i, (metric, reading) in enumerate(metrics.items()):
        value = reading.get("value")
        shown = "n/a" if value is None else f"{round(value, 1)}{_metric_unit(metric)}"
        tags = []
        if reading.get("model") == "baseline":
            tags.append("carried forward")
        elif reading.get("model"):
            tags.append(reading["model"])
        if reading.get("low_skill"):
            tags.append("low-skill")
        cols[i % 4].metric(metric.replace("_", " "), shown)
        cols[i % 4].caption(" · ".join(tags) or " ")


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
        city_name = st.radio("City", list(names))
        city_key = names[city_name]

    ledger = _ledger()
    forecasts = ledger.get("forecasts", {})
    forecast = forecasts.get(city_key)

    if forecast is None:
        st.warning(f"No forecast available for {city_name}. Check the health panel below.")
    else:
        if forecast.get("stale"):
            st.warning(f"Live data is {forecast.get('data_age_hours')}h old (stale) — "
                       "the forecast may not reflect current conditions.")
        as_of = pd.to_datetime(forecast["as_of"]).strftime("%Y-%m-%d %H:%M UTC")
        st.subheader(f"{city_name} — next 24 hours")
        st.caption(f"from data as of {as_of}")
        _forecast_tiles(forecast)

    tabs = st.tabs(["Report & alerts", "Model skill", "Explainability", "Drift", "Health"])

    with tabs[0]:
        st.subheader("Alerts")
        _alerts_panel(ledger.get("alerts", []), city_key)
        st.subheader("Outlook")
        report = ledger.get("reports", {}).get(city_key)
        st.write(report or "No report produced.")

    with tabs[1]:
        metrics = _report_csv("model_metrics.csv")
        if metrics.empty:
            st.info("No model-metrics report found.")
        else:
            st.plotly_chart(charts.skill_figure(metrics), use_container_width=True)
            best = charts.best_metrics(metrics)
            cols = ["city", "metric", "model", "rmse", "r2",
                    "beats_baseline", "beats_climatology", "low_skill"]
            st.dataframe(best[[c for c in cols if c in best.columns]]
                         .round(3), use_container_width=True, hide_index=True)
            st.caption("RMSE and R² are reported on the held-out test window; "
                       "low-skill marks R² below the threshold.")

    with tabs[2]:
        importance = _report_csv("feature_importance.csv")
        metric = st.selectbox("Metric", settings.TARGET_METRICS, key="imp_metric")
        fig = (None if importance.empty
               else charts.importance_figure(importance, city_key, metric))
        if fig is None:
            st.info("No SHAP importance available for this city and metric.")
        else:
            st.plotly_chart(fig, use_container_width=True)

    with tabs[3]:
        table = charts.drift_table(ledger.get("drift", {}))
        if table.empty:
            st.info("No drift results (needs raw history in the store).")
        else:
            st.dataframe(table.round(4), use_container_width=True, hide_index=True)
            st.caption("PSI compares the last week against the same season in earlier years; "
                       "'insufficient_data' means it cannot tell, not that there is no drift.")

    with tabs[4]:
        errors = ledger.get("errors", [])
        st.metric("Cities forecast", len(forecasts))
        st.metric("Issues this run", len(errors))
        if errors:
            for err in errors:
                st.write(f"- {err}")
        else:
            st.success("No issues recorded this run.")


if __name__ == "__main__":
    main()
