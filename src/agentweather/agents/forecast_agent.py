"""Forecast agent: load the latest live features and forecast all metrics 24h ahead.

Reads the live feature group, splits it per city and delegates to the inference path (which
uses the champion model where available and the baseline otherwise). Any city that cannot
be forecast is recorded in ``errors`` rather than dropped silently.
"""

from __future__ import annotations

import pandas as pd

from agentweather.agents.state import ForecastLedger
from agentweather.config import settings
from agentweather.models import inference
from agentweather.store.feature_store import FeatureStore


def load_live_frames(store: FeatureStore | None = None) -> dict[str, pd.DataFrame]:
    """The live feature group split into one engineered frame per city."""
    store = store or FeatureStore()
    frame = store.read(settings.FG_LIVE)
    frames: dict[str, pd.DataFrame] = {}
    if frame is None or frame.empty or "city" not in frame.columns:
        return frames
    for city_key in settings.CITIES:
        sub = frame[frame["city"] == city_key]
        if not sub.empty:
            frames[city_key] = sub
    return frames


def forecast_node(state: ForecastLedger) -> dict:
    errors = list(state.get("errors", []))
    forecasts: dict[str, dict] = {}
    try:
        frames = load_live_frames()
    except Exception as exc:  # noqa: BLE001 - surface the failure in the ledger
        errors.append(f"forecast: could not load live features ({exc})")
        return {"forecasts": forecasts, "errors": errors}

    if not frames:
        errors.append("forecast: no live features available")
    for city_key, frame in frames.items():
        try:
            result = inference.forecast_city(frame, city_key)
            forecasts[city_key] = result
            if result.get("stale"):
                errors.append(f"forecast: {city_key} live data is stale "
                              f"({result['data_age_hours']}h old)")
        except Exception as exc:  # noqa: BLE001 - one city's failure does not stop the rest
            errors.append(f"forecast: {city_key} failed ({exc})")
    return {"forecasts": forecasts, "errors": errors}
