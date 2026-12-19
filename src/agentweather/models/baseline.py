"""Naive references every trained model is measured against.

Two baselines: persistence (the value now, carried 24 hours forward) and an hour-of-day
climatology (the training mean for that hour). The 24h horizon lands on the same hour of
day, so the hour-of-day mean is the natural seasonal reference. A model that only edges
out persistence but not climatology, or that scores near-zero R2, has little real skill —
reported honestly rather than counted as a win.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentweather.config import settings


def predict(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Persistence: the 24h-ahead value is the current value of the metric."""
    return frame[metric]


def _circular_hour_mean(train: pd.DataFrame, train_hours: pd.Series,
                        metric: str) -> tuple[pd.Series, float]:
    """Per-hour and overall circular mean direction (degrees) of an angular metric."""
    rad = np.deg2rad(train[metric])
    parts = pd.DataFrame({"hour": train_hours.to_numpy(),
                          "sin": np.sin(rad), "cos": np.cos(rad)})
    grouped = parts.groupby("hour")[["sin", "cos"]].mean()
    hour_dir = np.rad2deg(np.arctan2(grouped["sin"], grouped["cos"])) % 360
    overall = float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360)
    return hour_dir, overall


def climatology(train: pd.DataFrame, test: pd.DataFrame, metric: str) -> pd.Series:
    """Hour-of-day climatology: the training central value of the metric for each row's hour.

    For a circular metric (wind direction) the per-hour central value is the circular mean
    of the angles, not their arithmetic mean, so the reference is a sensible direction rather
    than an averaged-across-the-wrap value that no real reading would take.
    """
    train_hours = pd.to_datetime(train["timestamp"], utc=True).dt.hour
    test_hours = pd.to_datetime(test["timestamp"], utc=True).dt.hour
    if metric in settings.CIRCULAR_METRICS:
        hour_dir, overall = _circular_hour_mean(train, train_hours, metric)
        return test_hours.map(hour_dir).fillna(overall)
    hour_means = train.groupby(train_hours)[metric].mean()
    overall = train[metric].mean()
    return test_hours.map(hour_means).fillna(overall)
