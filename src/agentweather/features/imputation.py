"""Impute gaps with a documented, past-only strategy and flag anomalies.

Short gaps (up to ``max_ffill_hours``) are forward-filled from known past values.
Longer gaps, and values outside a physical range, are left empty and the row is
flagged so the drift log and the models can treat it as suspect. Nothing reads a
future value, so this adds no leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentweather.config import settings

# Physically plausible range per metric; values outside are treated as errors.
VALID_RANGES = {
    "aqi": (0, 1000),
    "temperature": (-30, 60),
    "precipitation": (0, 500),
    "precipitation_probability": (0, 100),
    "humidity": (0, 100),
    "uv_index": (0, 20),
    "wind_speed": (0, 200),
    "wind_direction": (0, 360),
}


def impute(frame: pd.DataFrame, max_ffill_hours: int = 3) -> pd.DataFrame:
    """Forward-fill short gaps, flag long gaps and out-of-range values."""
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    metrics = [m for m in settings.TARGET_METRICS if m in frame.columns]

    flag = pd.Series(False, index=frame.index)
    for metric in metrics:
        low, high = VALID_RANGES[metric]
        out_of_range = ((frame[metric] < low) | (frame[metric] > high)).fillna(False)
        flag |= out_of_range
        frame.loc[out_of_range, metric] = np.nan

    frame[metrics] = frame[metrics].ffill(limit=max_ffill_hours)

    unfilled = frame[metrics].isna().any(axis=1)
    flag |= unfilled

    frame["anomaly_flag"] = flag
    frame["source"] = "primary"
    return frame
