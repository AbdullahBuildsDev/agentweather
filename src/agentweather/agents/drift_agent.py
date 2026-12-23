"""Drift agent: detect data and model drift, alert the team and ask for extra training.

Data drift compares the last week of raw observations with older history from the *same
season* (the current window's months and the month on either side, across all earlier
years); the threshold is calibrated on that reference (see ``monitoring.drift``), so an
ordinary week does not count as drift.

Model drift compares the error of the forecasts the champions actually made over the last
week with the error each champion was registered with (``settings.MODEL_DRIFT_FACTOR``).

When anything drifts the agent
  * writes each event to the drift log (metric, drift type, score, threshold, action),
  * puts a team notice in the ledger, which the run prints as a workflow warning, and
  * asks for an extra training run when the drift is serious enough (``monitoring.retrain``).

A metric with too little data is reported as ``insufficient_data`` rather than a false "no
drift".
"""

from __future__ import annotations

import pandas as pd

from agentweather.agents.state import ForecastLedger
from agentweather.config import settings
from agentweather.models import registry
from agentweather.monitoring import drift, retrain
from agentweather.monitoring import logging as run_log
from agentweather.store.feature_store import FeatureStore

RECENT_DAYS = 7
TEAM_ALERTED = "team_alerted"


def _season_months(months: set[int]) -> set[int]:
    """The given months widened by one on each side, wrapping December to January."""
    out: set[int] = set()
    for m in months:
        out |= {(m - 2) % 12 + 1, m, m % 12 + 1}
    return out


def _expected_rmse(city_key: str) -> dict[str, float]:
    """The registered hold-out error of each champion the city has."""
    expected = {}
    for metric in settings.TARGET_METRICS:
        entry = registry.champion_entry(city_key, metric)
        if entry and entry.get("rmse") is not None:
            expected[metric] = float(entry["rmse"])
    return expected


def _events(data_drift: dict, model_drift: dict) -> list[dict]:
    """One event per drifted metric, with the score and the threshold it crossed."""
    events = []
    for city, metrics in data_drift.items():
        for metric, r in metrics.items():
            if r.get("status") == "drift":
                events.append({"city": city, "metric": metric, "drift_type": "data",
                               "score": r["psi"], "threshold": r["threshold"]})
    for city, metrics in model_drift.items():
        for metric, r in metrics.items():
            if r.get("status") == "drift":
                events.append({"city": city, "metric": metric, "drift_type": "model",
                               "score": r["ratio"], "threshold": r["threshold"]})
    return events


def _respond(data_drift: dict, model_drift: dict, store) -> tuple[list[dict], str]:
    """Log the drift events, decide on retraining and build the team notice."""
    events = _events(data_drift, model_drift)
    if not events:
        return [], ""
    reason = retrain.should_retrain(data_drift, model_drift)
    outcome = retrain.request_retrain(reason, store) if reason else None
    action = TEAM_ALERTED if outcome is None else f"{TEAM_ALERTED}; {outcome}"
    for event in events:
        run_log.record_drift_event(action=action, **event)
    notice = (f"Drift detected in {len(events)} metric(s): "
              + ", ".join(f"{e['city']}/{e['metric']} ({e['drift_type']})" for e in events)
              + (f". Retraining: {outcome}." if outcome else "."))
    return [{**e, "action": action} for e in events], notice


def drift_node(state: ForecastLedger) -> dict:
    errors = list(state.get("errors", []))
    empty = {"drift": {}, "model_drift": {}, "drift_actions": [], "drift_notice": ""}
    try:
        store = FeatureStore()
        raw = store.read(settings.FG_RAW)
        forecasts = store.read(settings.FG_FORECASTS)
    except Exception as exc:  # noqa: BLE001 - surface in the ledger
        errors.append(f"drift: could not load raw observations ({exc})")
        return {**empty, "errors": errors}

    if raw is None or raw.empty or "city" not in raw.columns:
        errors.append("drift: no raw observations available")
        return {**empty, "errors": errors}

    raw = raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
    data_results: dict[str, dict] = {}
    model_results: dict[str, dict] = {}
    for city_key in settings.CITIES:
        sub = raw[raw["city"] == city_key].sort_values("timestamp")
        if sub.empty:
            continue
        cutoff = sub["timestamp"].max() - pd.Timedelta(days=RECENT_DAYS)
        current = sub[sub["timestamp"] >= cutoff]
        older = sub[sub["timestamp"] < cutoff]
        if current.empty:
            continue
        season = _season_months(set(current["timestamp"].dt.month))
        reference = older[older["timestamp"].dt.month.isin(season)]
        data_results[city_key] = drift.data_drift(reference, current)

        expected = _expected_rmse(city_key)
        if expected:
            made = None
            if forecasts is not None and not forecasts.empty and "city" in forecasts.columns:
                made = forecasts[forecasts["city"] == city_key]
            model_results[city_key] = drift.model_drift(made, sub, expected)

    try:
        actions, notice = _respond(data_results, model_results, store)
    except Exception as exc:  # noqa: BLE001 - detection results are still worth returning
        errors.append(f"drift: could not act on drift ({exc})")
        actions, notice = [], ""
    return {"drift": data_results, "model_drift": model_results, "drift_actions": actions,
            "drift_notice": notice, "errors": errors}
