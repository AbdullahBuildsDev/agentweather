"""Drift agent: compare recent observations against older history per city and metric.

Uses the PSI check in ``monitoring.drift``: the last week of raw observations is the current
window, and the reference is older history from the *same season* (the current window's
months and the month on either side, across all earlier years). The drift threshold is
calibrated on that reference (see ``monitoring.drift``), so an ordinary week does not count
as drift. A metric with too little data is reported as ``insufficient_data`` rather than a
false "no drift".
"""

from __future__ import annotations

import pandas as pd

from agentweather.agents.state import ForecastLedger
from agentweather.config import settings
from agentweather.monitoring import drift
from agentweather.store.feature_store import FeatureStore

RECENT_DAYS = 7


def _season_months(months: set[int]) -> set[int]:
    """The given months widened by one on each side, wrapping December to January."""
    out: set[int] = set()
    for m in months:
        out |= {(m - 2) % 12 + 1, m, m % 12 + 1}
    return out


def drift_node(state: ForecastLedger) -> dict:
    errors = list(state.get("errors", []))
    results: dict[str, dict] = {}
    try:
        raw = FeatureStore().read(settings.FG_RAW)
    except Exception as exc:  # noqa: BLE001 - surface in the ledger
        errors.append(f"drift: could not load raw observations ({exc})")
        return {"drift": results, "errors": errors}

    if raw is None or raw.empty or "city" not in raw.columns:
        errors.append("drift: no raw observations available")
        return {"drift": results, "errors": errors}

    raw = raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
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
        results[city_key] = drift.data_drift(reference, current)
    return {"drift": results, "errors": errors}
