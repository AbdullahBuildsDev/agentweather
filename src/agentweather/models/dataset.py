"""Load processed features into model-ready (X, y) with a time-based split.

The split is by time and never shuffled: a model trains on the older period and is
scored on the most recent one, matching how it is used in production. Identity,
metadata and target columns are excluded from the features. Residual NaNs (the warm-up
rows that lags and rolling windows leave) are handled inside each model's pipeline,
with the imputer fitted on the training part only, so no future information leaks in.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from agentweather.config import schema, settings

_EXCLUDED = set(schema.ID_COLUMNS) | set(schema.META_COLUMNS)


def feature_columns(frame: pd.DataFrame) -> list[str]:
    """Numeric predictor columns: everything but identity, metadata and targets."""
    return [
        col for col in frame.columns
        if col not in _EXCLUDED
        and not col.startswith("target_")
        and pd.api.types.is_numeric_dtype(frame[col])
    ]


def load_processed(city_key: str, processed_dir: Path = settings.PROCESSED_DIR) -> pd.DataFrame:
    return pd.read_parquet(processed_dir / f"{city_key}.parquet")


def time_split(frame: pd.DataFrame,
               test_fraction: float = settings.TEST_FRACTION,
               purge: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically: oldest rows for training, newest for testing.

    ``purge`` drops that many rows at the end of the training side so their 24h-ahead
    targets, which fall inside the test window, do not leak across the boundary.
    """
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    cut = int(len(frame) * (1 - test_fraction))
    train = frame.iloc[:max(cut - purge, 0)].copy()
    test = frame.iloc[cut:].copy()
    return train, test


def make_xy(frame: pd.DataFrame, metric: str) -> tuple[pd.DataFrame, pd.Series]:
    """Features and the ``target_<metric>`` column, dropping rows with no target."""
    target = f"target_{metric}"
    data = frame.dropna(subset=[target])
    return data[feature_columns(data)], data[target]
