"""AgentWeather dashboard: live forecasts, alerts, the report, model skill and monitoring.

Run with ``streamlit run streamlit_app.py`` locally, or deploy that entrypoint. The page reads
a published snapshot when one exists and otherwise runs the agent graph; every number is the
one the agents produced, and a stale or low-skill value is labelled, never hidden.
"""

from __future__ import annotations

import html
import json
import os

import pandas as pd
import streamlit as st

from agentweather.analysis import eda
from agentweather.config import settings
from agentweather.dashboard import charts, snapshot
from agentweather.utils.compass import bearing_name

SNAPSHOT_FILE = settings.REPORTS_DIR / "forecast_snapshot.json"
HORIZON = settings.FORECAST_HORIZON_HOURS
PKT = "Asia/Karachi"


@st.cache_data(ttl=900, show_spinner="Loading the latest forecasts...")
def _ledger() -> dict:
    """The latest ledger: a published snapshot (URL, then the committed file), else a live run.

    The committed file is tried even when a ``SNAPSHOT_URL`` is set but fails to load, and the
    live fallback is guarded so a deploy without a backend shows a message, not a traceback.
    """
    for source in (os.getenv("SNAPSHOT_URL", settings.SNAPSHOT_URL), SNAPSHOT_FILE):
        if not source:
            continue
        snap = snapshot.load_snapshot(source)
        if snap is not None:
            return snap
    try:
        from agentweather.agents import graph
        from agentweather.store import model_store
        model_store.load()           # restore champions if a cloud bundle exists
        return dict(graph.run())
    except Exception as exc:          # noqa: BLE001 - never show a traceback to visitors
        return {"forecasts": {}, "alerts": [], "reports": {}, "drift": {},
                "errors": [f"live forecast unavailable ({type(exc).__name__})"]}


def _freshness(ledger: dict) -> tuple[str, bool]:
    """A human 'updated N ago' label from ``snapshot_at`` and whether it is older than 3h."""
    stamp = ledger.get("snapshot_at")
    if not stamp:
        return "", False
    age = pd.Timestamp.now(tz="UTC") - pd.to_datetime(stamp, utc=True)
    minutes = max(int(age.total_seconds() // 60), 0)
    if minutes < 60:
        label = f"{minutes} min ago"
    elif minutes < 60 * 48:
        label = f"{minutes // 60}h ago"
    else:
        label = f"{minutes // (60 * 24)}d ago"
    return label, age > pd.Timedelta(hours=3)


def _explained_model(importance: pd.DataFrame, city_key: str, metric: str) -> str | None:
    """The model the SHAP file was computed for, for one city and metric."""
    if "model" not in importance.columns:
        return None
    sub = importance[(importance["city"] == city_key) & (importance["metric"] == metric)]
    return None if sub.empty else str(sub["model"].iloc[0])


def _champion_model(metrics: pd.DataFrame, city_key: str, metric: str) -> str | None:
    """The current champion model for one city and metric, from the metrics report."""
    if metrics.empty or "is_best" not in metrics.columns:
        return None
    sub = metrics[(metrics["city"] == city_key) & (metrics["metric"] == metric)
                  & metrics["is_best"]]
    return None if sub.empty else str(sub["model"].iloc[0])


@st.cache_data(ttl=900)
def _report_csv(name: str) -> pd.DataFrame:
    """A model report: the published copy from the daily run, else the committed file."""
    base = os.getenv("REPORTS_URL", settings.REPORTS_URL)
    frame = snapshot.load_csv(base + name) if base else None
    if frame is None:
        frame = snapshot.load_csv(settings.REPORTS_DIR / name)
    return frame if frame is not None else pd.DataFrame()


def _history(ledger: dict) -> pd.DataFrame:
    """Past forecasts for the trend view: the snapshot's rows, else the local buffer."""
    rows = ledger.get("history") or []
    if rows:
        return pd.DataFrame(rows)
    from agentweather.store.local_store import LocalStore
    frame = LocalStore().read(settings.FG_FORECASTS)
    return frame if frame is not None else pd.DataFrame()


@st.cache_data(ttl=3600)
def _eda_summary() -> dict:
    """The EDA facts the dashboard shows, from the committed ``reports/eda_summary.json``."""
    path = settings.REPORTS_DIR / eda.SUMMARY_FILE
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


@st.cache_data(ttl=300)
def _stored_logs() -> dict[str, pd.DataFrame]:
    """The persisted agent-call, drift and failure logs, newest first (empty when none)."""
    try:
        from agentweather.monitoring import logging as run_log
        from agentweather.store.feature_store import FeatureStore
        store = FeatureStore()
        return {name: run_log.read_log(name, store=store, limit=200) for name in run_log.GROUPS}
    except Exception:  # noqa: BLE001 - a log view must never take the page down
        return {}


def _log_frame(ledger: dict, name: str) -> pd.DataFrame:
    """A log group: the store's rows, else the newest rows the agent run attached to the ledger."""
    frame = _stored_logs().get(name)
    if frame is not None and not frame.empty:
        return frame
    rows = (ledger.get("logs") or {}).get(name) or []
    return pd.DataFrame(rows)


def _label(metric: str) -> str:
    return metric.replace("_", " ").title().replace("Aqi", "AQI").replace("Uv", "UV")


# Plain-language names so a public card does not show model jargon.
_MODEL_NAMES = {"ridge": "linear model", "random_forest": "random forest",
                "mlp": "neural net", "sarimax": "statistical"}


def _card(label: str, number: str, unit: str, tag: str, accent: str, tooltip: str = "") -> str:
    unit_html = f"<span style='font-size:13px;color:#666;font-weight:500'> {unit}</span>" if unit else ""
    return (
        f"<div title='{html.escape(tooltip, quote=True)}' style='border:1px solid #e6e6e6;"
        f"border-left:5px solid {accent};"
        f"border-radius:8px;padding:12px 14px;height:120px;margin-bottom:12px;background:#fff;"
        f"display:flex;flex-direction:column;justify-content:space-between'>"
        f"<div style='color:#666;font-size:12px'>{label}</div>"
        f"<div style='font-size:25px;font-weight:600;color:#191919;white-space:nowrap'>"
        f"{number}{unit_html}</div>"
        f"<div style='color:#999;font-size:11px;min-height:14px'>{tag}</div></div>")


def _forecast_cards(forecast: dict, city_key: str) -> None:
    items = list(forecast.get("metrics", {}).items())
    any_low = False
    for start in range(0, len(items), 4):
        cols = st.columns(4)
        for col, (metric, reading) in zip(cols, items[start:start + 4], strict=False):
            value = reading.get("value")
            unit = "" if value is None else charts.unit(metric).strip()
            if value is None:
                number = "n/a"
            elif metric == "wind_direction":
                number = f"{bearing_name(value)} {round(value)}"
            else:
                number = f"{round(value, 1)}"
            low = bool(reading.get("low_skill"))
            any_low = any_low or low
            if metric == "aqi":
                accent = charts.aqi_color(value)
            elif low:
                accent = charts.STATUS_COLORS["warning"]
            else:
                accent = charts.CITY_COLORS.get(city_key, "#257de0")
            # One short line on the card; the model behind it is in the hover text and in the
            # Model skill tab, and the amber edge is explained once under the cards.
            model = reading.get("model")
            if metric == "aqi" and value is not None:
                tag = charts.aqi_category(value)
            elif model == "baseline":
                tag = "Same as the latest reading"
            else:
                tag = ""
            tip = ("No model: repeats the latest reading" if model == "baseline"
                   else f"Model: {_MODEL_NAMES.get(model, model)}" if model else "")
            if low:
                tip += ". Low confidence." if tip else "Low confidence."
            col.markdown(_card(_label(metric), number, unit, html.escape(tag), accent, tip),
                         unsafe_allow_html=True)
    if any_low:
        st.caption("Cards with an amber edge are low confidence: the model explains little of "
                   "how this value changes from day to day, so treat it as a rough guide.")


def _eda_tab(city_key: str) -> None:
    summary = _eda_summary()
    if not summary.get("metrics"):
        st.info("No EDA summary found. Create it with `python -m agentweather.analysis.eda`.")
        return
    metric = st.selectbox("Metric", settings.TARGET_METRICS, key="eda_metric",
                          format_func=_label)
    period = summary.get("period", {})
    if period:
        st.caption("Hourly history, " + "; ".join(
            f"{settings.CITIES[c].name}: {p['rows']:,} rows from {p['start'][:10]} to "
            f"{p['end'][:10]}" for c, p in period.items() if c in settings.CITIES))
    st.dataframe(charts.eda_stats_table(summary, metric), width="stretch",
                 hide_index=True)
    left, right = st.columns(2)
    for column, fig in ((left, charts.eda_histogram_figure(summary, metric)),
                        (right, charts.eda_profile_figure(summary, metric, "hourly"))):
        if fig is not None:
            column.plotly_chart(fig, width="stretch")
    monthly = charts.eda_profile_figure(summary, metric, "monthly")
    if monthly is not None:
        st.plotly_chart(monthly, width="stretch")
    st.markdown("**What the data shows**\n" + "\n".join(
        f"- {line}" for line in eda.findings(summary, metric)))
    corr = charts.eda_correlation_figure(summary, city_key)
    if corr is not None:
        st.subheader(f"How the metrics move together ({settings.CITIES[city_key].name})")
        st.plotly_chart(corr, width="stretch")


def _alert_card(a: dict) -> None:
    colour = charts.SEVERITY_COLORS.get(a.get("severity"), "#666666")
    skill = " (low confidence)" if a.get("low_skill") else ""
    severity = html.escape(str(a.get("severity", "")).upper())
    message = html.escape(str(a.get("message", "")))
    if a.get("detail"):
        message += f" ({html.escape(str(a['detail']))})"
    metric = html.escape(str(a.get("metric", "")).replace("_", " "))
    st.markdown(
        f"<div style='border-left:6px solid {colour};padding:10px 14px;margin:8px 0;"
        f"background:{colour}14;border-radius:4px'><b style='color:{colour}'>{severity}</b>"
        f" ({metric}): {message}"
        f"<span style='color:#666'>{skill}</span></div>",
        unsafe_allow_html=True)


def _alerts_panel(alerts: list[dict], city_key: str, forecast: dict | None) -> None:
    city_alerts = [a for a in alerts if a.get("city") == city_key]
    if city_alerts:
        labels = [f"{name} ({sum(1 for a in city_alerts if a.get('audience') == key)})"
                  for key, name in charts.AUDIENCES.items()]
        for tab, key in zip(st.tabs(labels), charts.AUDIENCES, strict=True):
            with tab:
                mine = [a for a in city_alerts if a.get("audience") == key]
                mine.sort(key=lambda a: -settings.SEVERITY_RANK.get(a.get("severity"), 0))
                if not mine:
                    st.caption("No alerts for this group.")
                for a in mine:
                    _alert_card(a)
        return
    # No alerts listed: say whether that is a genuine all-clear or that the alert rules could
    # not run, so an empty list is never shown as a false all-clear.
    has_values = forecast is not None and any(
        r.get("value") is not None for r in forecast.get("metrics", {}).values())
    if not has_values:
        st.warning("Alerts unavailable — no usable forecast for this city.")
    elif forecast.get("stale"):
        st.warning("No active alerts, but the latest data is stale, so this may be incomplete.")
    else:
        st.success("No weather alerts in effect.")


def main() -> None:
    # Inside main(): this module is imported once per server process, so a call at import time
    # would apply the wide layout to the first visitor only.
    st.set_page_config(page_title="AgentWeather", page_icon="⛅", layout="wide")
    st.title("AgentWeather")
    st.caption("24-hour forecasts for Islamabad and Lahore, with alerts, a written outlook "
               "and model monitoring.")

    with st.sidebar:
        st.header("Controls")
        if st.button("Refresh now", width="stretch"):
            st.cache_data.clear()
        names = {settings.CITIES[k].name: k for k in settings.CITIES}
        city_key = names[st.radio("City", list(names))]

    ledger = _ledger()
    forecasts = ledger.get("forecasts", {})
    forecast = forecasts.get(city_key)
    city_name = settings.CITIES[city_key].name

    updated, stale_snapshot = _freshness(ledger)
    if updated:
        st.caption(f"Updated {updated}")
    if stale_snapshot:
        st.warning("This snapshot is over 3 hours old — the hourly pipeline may have stopped, "
                   "so the forecasts below may be out of date.")

    if forecast is None:
        st.warning(f"No forecast available for {city_name}. See the health panel below.")
    else:
        if forecast.get("stale"):
            st.warning(f"Live data is {forecast.get('data_age_hours')}h old (stale) — "
                       "the forecast may not reflect current conditions.")
        target = pd.to_datetime(forecast["as_of"], utc=True) + pd.Timedelta(hours=HORIZON)
        as_of_pkt = pd.to_datetime(forecast["as_of"], utc=True).tz_convert(PKT)
        st.subheader(f"{city_name} — forecast for {target.tz_convert(PKT).strftime('%d %b %H:%M')}"
                     " PKT")
        st.caption(f"{target.strftime('%Y-%m-%d %H:%M')} UTC · from data as of "
                   f"{as_of_pkt.strftime('%d %b %H:%M')} PKT")
        _forecast_cards(forecast, city_key)

    tab_compare, tab_trend, tab_report, tab_models, tab_monitor = st.tabs(
        ["Compare & map", "Trend & accuracy", "Report & alerts", "Data & models", "Monitoring"])
    with tab_models:
        tab_eda, tab_skill, tab_shap = st.tabs(["EDA", "Model skill", "Explainability"])
    with tab_monitor:
        tab_drift, tab_activity, tab_health = st.tabs(["Drift", "Agent activity", "Health"])
    with tab_compare:
        st.subheader("Both cities, next 24 hours")
        st.dataframe(charts.style_comparison(charts.comparison_table(ledger)),
                     width="stretch", hide_index=True)
        metric = st.selectbox("Map metric", settings.TARGET_METRICS, key="map_metric")
        fig = charts.city_map_figure(ledger, metric)
        if fig is not None:
            st.plotly_chart(fig, width="stretch")

    with tab_trend:
        st.subheader("Forecast history")
        history = _history(ledger)
        if history.empty:
            st.info("No forecast history yet — it builds up as the hourly agent runs land.")
        else:
            metric = st.selectbox("Metric", settings.TARGET_METRICS, key="trend_metric")
            fig = charts.history_figure(history, metric)
            if fig is not None:
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("Not enough history for this metric yet.")
        st.subheader("Forecast vs what happened")
        observed = pd.DataFrame(ledger.get("observed") or [])
        scored = charts.forecast_error_table(history, observed, city_key)
        if scored.empty:
            first = charts.next_scoring_time(history, observed, city_key)
            if first is None:
                st.info("No forecast has been scored yet. A forecast is scored once the hour "
                        "it was made for has been observed.")
            else:
                wait = max((first - pd.Timestamp.now(tz="UTC")).total_seconds() / 3600, 0)
                pending = int((pd.to_datetime(history.loc[history["city"] == city_key,
                                                          "timestamp"], utc=True) >= first).sum())
                st.info(f"No forecast has been scored yet ({pending} waiting). The first is for "
                        f"{first.tz_convert(PKT).strftime('%d %b %H:%M')} PKT and will be "
                        f"scored once that hour has been observed, in about {wait:.0f} "
                        f"hour(s). This view fills in as the hourly runs continue.")
        else:
            pick = st.selectbox("Metric", settings.TARGET_METRICS, key="accuracy_metric",
                                format_func=_label)
            fig = charts.forecast_actual_figure(
                charts.forecast_vs_actual(history, observed, city_key, pick), pick)
            if fig is None:
                st.info(f"No scored forecasts for {_label(pick).lower()} yet.")
            else:
                st.plotly_chart(fig, width="stretch")
            st.caption(f"{city_name}: each forecast was made 24 hours before the hour it is "
                       "compared with. Error is forecast minus observed.")
            st.dataframe(scored, width="stretch", hide_index=True)

    with tab_report:
        st.subheader("Alerts")
        _alerts_panel(ledger.get("alerts", []), city_key, forecast)
        st.subheader("Outlook")
        st.write(ledger.get("reports", {}).get(city_key) or "No report produced.")
        written = (ledger.get("report_meta") or {}).get(city_key, {}).get("written_at")
        if written:
            st.caption("Report written "
                       f"{pd.to_datetime(written, utc=True).tz_convert(PKT).strftime('%d %b %H:%M')}"
                       " PKT. A new one is written daily, or sooner when a new alert appears.")

    with tab_eda:
        _eda_tab(city_key)

    with tab_skill:
        metrics = _report_csv("model_metrics.csv")
        if metrics.empty:
            st.info("No model-metrics report found.")
        else:
            st.plotly_chart(charts.skill_figure(metrics), width="stretch")
            best = charts.best_metrics(metrics)
            cols = ["city", "metric", "model", "rmse", "r2",
                    "beats_baseline", "beats_climatology", "low_skill"]
            st.dataframe(best[[c for c in cols if c in best.columns]].round(3),
                         width="stretch", hide_index=True)
            st.caption("RMSE and R² are on the held-out test window; low-skill marks R² "
                       "below the threshold.")

    with tab_shap:
        importance = _report_csv("feature_importance.csv")
        metric = st.selectbox("Metric", settings.TARGET_METRICS, key="imp_metric")
        fig = (None if importance.empty
               else charts.importance_figure(importance, city_key, metric))
        if fig is not None:
            # Guard against a stale SHAP file: if it was computed for a different model than the
            # current champion, say so rather than attributing it to the wrong model.
            shap_model = _explained_model(importance, city_key, metric)
            champ_model = _champion_model(_report_csv("model_metrics.csv"), city_key, metric)
            if shap_model and champ_model and shap_model != champ_model:
                st.warning(f"This explains the {_MODEL_NAMES.get(shap_model, shap_model)}; the "
                           f"current champion is the {_MODEL_NAMES.get(champ_model, champ_model)}. "
                           "Re-run the explainability step after training.")
            st.plotly_chart(fig, width="stretch")
        else:
            st.info("No SHAP importance available for this city and metric.")

    with tab_drift:
        notice = ledger.get("drift_notice")
        if notice:
            st.warning(notice)
        st.subheader("Data drift")
        table = charts.drift_table(ledger.get("drift", {}))
        if table.empty:
            st.info("No drift results (needs raw history in the store).")
        else:
            styled = table.round(4).style.map(
                lambda s: f"color:{charts.drift_status_color(s)};font-weight:600",
                subset=["status"])
            st.dataframe(styled, width="stretch", hide_index=True)
            st.caption("PSI compares the last week against the same season in earlier years. "
                       "The limit is calibrated on that history, so an ordinary week is not "
                       "drift; 'insufficient_data' means it cannot tell, not that there is no drift.")
        st.subheader("Model drift")
        model_table = charts.model_drift_table(ledger.get("model_drift", {}))
        if model_table.empty:
            st.info("No champion forecasts to check yet.")
        else:
            st.dataframe(model_table, width="stretch", hide_index=True)
            st.caption("Recent forecast error against the error each champion was registered "
                       "with; drift is a ratio above the limit.")
        st.subheader("Drift events (all runs)")
        events = charts.drift_events_table(_log_frame(ledger, settings.FG_DRIFT_LOG))
        if events.empty:
            st.success("No drift events recorded.")
        else:
            st.dataframe(events, width="stretch", hide_index=True)

    with tab_activity:
        activity = ledger.get("activity") or {}
        totals = charts.activity_totals(activity)
        if not totals["calls"]:
            st.info("No LLM calls in the published activity summary yet.")
        else:
            a1, a2, a3, a4 = st.columns(4)
            a1.metric("LLM calls (14 days)", totals["calls"])
            a2.metric("Usable replies", f"{totals['success_rate']:.0%}")
            a3.metric("Median latency",
                      "n/a" if totals["latency_ms"] is None else f"{totals['latency_ms'] / 1000:.1f} s")
            a4.metric("Template fallbacks", totals["fallbacks"])
            fig = charts.activity_figure(activity.get("daily") or [])
            if fig is not None:
                st.plotly_chart(fig, width="stretch")
            st.caption("A template fallback is a report written from the numbers alone because "
                       "the LLM was unavailable or changed a number. Alerts always come from "
                       "fixed rules, not the LLM.")
            by_agent = pd.DataFrame(activity.get("by_agent") or [])
            if not by_agent.empty:
                st.dataframe(by_agent, width="stretch", hide_index=True)
    with tab_health:
        errors = ledger.get("errors", [])
        failures = charts.failures_table(_log_frame(ledger, settings.FG_FAILURE_LOG))
        calls = charts.calls_table(_log_frame(ledger, settings.FG_AGENT_CALLS))
        c1, c2, c3 = st.columns(3)
        c1.metric("Cities forecast", len(forecasts))
        c2.metric("Issues this run", len(errors))
        c3.metric("Failures logged (all runs)", len(failures))
        cloud = ledger.get("cloud_status") or {}
        if cloud.get("consecutive_failures"):
            st.warning(f"Hopsworks writes have failed for {cloud['consecutive_failures']} hourly "
                       "run(s) in a row. The forecasts are unaffected: the data is kept in the "
                       "local buffer and this snapshot is current.")
        elif cloud.get("last_ok_at"):
            st.caption("Last successful Hopsworks write: "
                       f"{pd.to_datetime(cloud['last_ok_at'], utc=True).strftime('%d %b %H:%M')} UTC.")
        sync = ledger.get("hopsworks_sync") or {}
        if sync.get("consecutive_failures"):
            st.warning(f"The Hopsworks batch sync has failed for {sync['consecutive_failures']} "
                       "run(s) in a row. Forecasts use the local buffer and are unaffected.")
        elif sync.get("last_ok_at"):
            lag = (pd.Timestamp.now(tz="UTC") - pd.to_datetime(sync["last_ok_at"], utc=True))
            st.caption("Hopsworks is updated in batches every few hours; the last batch was "
                       f"{int(lag.total_seconds() // 3600)}h ago.")
        hub = ledger.get("hf_status") or {}
        if hub.get("consecutive_failures"):
            st.warning(f"The Hugging Face copy has failed for {hub['consecutive_failures']} "
                       "hourly run(s) in a row. Hopsworks and the snapshot are unaffected.")
        elif hub.get("last_ok_at"):
            st.caption("Last Hugging Face copy: "
                       f"{pd.to_datetime(hub['last_ok_at'], utc=True).strftime('%d %b %H:%M')} UTC.")
        if errors:
            for err in errors:
                st.write(f"- {err}")
        else:
            st.success("No issues recorded this run.")
        st.subheader("Failed agent calls and steps (all runs)")
        if failures.empty:
            st.success("No failures recorded.")
        else:
            st.dataframe(failures, width="stretch", hide_index=True)
        st.subheader("Recent LLM calls")
        if calls.empty:
            st.info("No LLM calls recorded yet.")
        else:
            ok = float((calls["status"] == "ok").mean())
            st.caption(f"{len(calls)} recent call(s); {ok:.0%} returned usable text.")
            st.dataframe(calls, width="stretch", hide_index=True)

    st.divider()
    st.caption("Demo project, not an official forecast. Weather and air-quality data from "
               "Open-Meteo (open-meteo.com); values shown are 24-hour model estimates and can "
               "be wrong, with low-confidence targets labelled.")


if __name__ == "__main__":
    main()
