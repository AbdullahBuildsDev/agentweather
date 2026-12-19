"""Naive references every trained model is measured against.

Two baselines: persistence (the value now, carried 24 hours forward) and an hour-of-day
climatology (the training mean for that hour). The 24h horizon lands on the same hour of
day, so the hour-of-day mean is the natural seasonal reference. A model that only edges
out persistence but not climatology, or that scores near-zero R2, has little real skill —
reported honestly rather than counted as a win.
"""

from __future__ import annotations

import pandas as pd


def predict(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Persistence: the 24h-ahead value is the current value of the metric."""
    return frame[metric]


def climatology(train: pd.DataFrame, test: pd.DataFrame, metric: str) -> pd.Series:
    """Hour-of-day climatology: the training mean of the metric for each row's hour."""
    train_hours = pd.to_datetime(train["timestamp"], utc=True).dt.hour
    hour_means = train.groupby(train_hours)[metric].mean()
    overall = train[metric].mean()
    test_hours = pd.to_datetime(test["timestamp"], utc=True).dt.hour
    return test_hours.map(hour_means).fillna(overall)
