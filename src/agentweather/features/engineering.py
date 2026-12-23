"""Feature engineering and target construction.

Calendar fields (hour, day of week, day of year, month), lags, rolling statistics and
rate of change describe the state at each hour. Circular fields (wind direction, hour,
day of week, day of year, month) are encoded as sin/cos so the model sees 23:00 next to
00:00 and 359 degrees next to 1. Every feature uses the
current hour or earlier, so nothing leaks from the future. Targets are each metric
shifted 24 hours ahead; the newest 24 rows have no target and are forecast-only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentweather.config import settings

LAGS = [1, 3, 24]
ROLLING_WINDOWS = [6, 24]


def _cyclical(values: pd.Series, period: int) -> tuple[pd.Series, pd.Series]:
    radians = 2 * np.pi * values / period
    return np.sin(radians), np.cos(radians)


def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, cyclical, lag, rolling and rate-of-change features."""
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    ts = pd.to_datetime(frame["timestamp"], utc=True)

    frame["hour"] = ts.dt.hour
    frame["month"] = ts.dt.month
    frame["day_of_week"] = ts.dt.dayofweek
    frame["day_of_year"] = ts.dt.dayofyear
    frame["hour_sin"], frame["hour_cos"] = _cyclical(frame["hour"], 24)
    frame["month_sin"], frame["month_cos"] = _cyclical(frame["month"], 12)
    frame["dow_sin"], frame["dow_cos"] = _cyclical(frame["day_of_week"], 7)
    frame["doy_sin"], frame["doy_cos"] = _cyclical(frame["day_of_year"], 366)
    frame["wind_dir_sin"], frame["wind_dir_cos"] = _cyclical(frame["wind_direction"], 360)

    for metric in [m for m in settings.TARGET_METRICS if m in frame.columns]:
        for lag in LAGS:
            frame[f"{metric}_lag{lag}"] = frame[metric].shift(lag)
        for window in ROLLING_WINDOWS:
            rolling = frame[metric].rolling(window)
            frame[f"{metric}_roll{window}_mean"] = rolling.mean()
            frame[f"{metric}_roll{window}_std"] = rolling.std()
        frame[f"{metric}_rate"] = frame[metric].diff()

    return frame


def add_targets(frame: pd.DataFrame,
                horizon: int = settings.FORECAST_HORIZON_HOURS) -> pd.DataFrame:
    """Add a ``target_<metric>`` column shifted ``horizon`` hours into the future."""
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    for metric in [m for m in settings.TARGET_METRICS if m in frame.columns]:
        frame[f"target_{metric}"] = frame[metric].shift(-horizon)
    return frame
