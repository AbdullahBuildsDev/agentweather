"""Persist the agent forecasts so a dashboard (and later runs) can read them.

Each city's forecast becomes one row keyed by the time it is for (the run time plus the
horizon), carrying the predicted value and the model behind it per metric, whether the
inputs were stale, and when it was generated. Rows go through the feature store, so they
land in the local buffer always and in Hopsworks when it is reachable.
"""

from __future__ import annotations

import pandas as pd

from agentweather.config import settings
from agentweather.store.feature_store import FeatureStore


def forecast_rows(ledger: dict) -> pd.DataFrame:
    """Flatten the ledger's forecasts into one row per city, keyed by the target time."""
    rows = []
    for city_key, fc in ledger.get("forecasts", {}).items():
        as_of = pd.to_datetime(fc.get("as_of"), utc=True)
        horizon = fc.get("horizon_hours", settings.FORECAST_HORIZON_HOURS)
        row = {
            "city": city_key,
            "timestamp": as_of + pd.Timedelta(hours=horizon),
            "generated_at": as_of.isoformat(),
            "stale": bool(fc.get("stale", False)),
            "data_age_hours": fc.get("data_age_hours"),
        }
        for metric, reading in fc.get("metrics", {}).items():
            row[metric] = reading.get("value")
            row[f"{metric}_model"] = reading.get("model")
        rows.append(row)
    return pd.DataFrame(rows)


def persist(ledger: dict, store: FeatureStore | None = None) -> int:
    """Write the ledger's forecasts to the forecasts group; return the row count written."""
    frame = forecast_rows(ledger)
    if frame.empty:
        return 0
    store = store or FeatureStore()
    return store.write(settings.FG_FORECASTS, frame, description="24h-ahead agent forecasts")
