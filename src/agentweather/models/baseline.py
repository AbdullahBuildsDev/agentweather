"""Naive persistence baseline.

The forecast for 24 hours ahead is simply the value now. Every trained model must
beat this on the hold-out period to be worth keeping.
"""

from __future__ import annotations

import pandas as pd


def predict(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Predict the 24h-ahead value as the current value of the metric."""
    return frame[metric]
