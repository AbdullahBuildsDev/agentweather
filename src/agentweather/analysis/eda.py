"""Exploratory analysis helpers over the backfilled hourly data.

Pure pandas so the same functions serve the EDA notebook and the dashboard panels.
Each loader reads a city's local Parquet; the rest operate on that frame.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from agentweather.config import settings


def load_city(city_key: str, raw_dir: Path = settings.RAW_DIR) -> pd.DataFrame:
    """Load one city's hourly history with a UTC ``timestamp`` index."""
    frame = pd.read_parquet(raw_dir / f"{city_key}.parquet")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    return frame.set_index("timestamp").sort_index()


def summary_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Per-metric count, mean, std and range."""
    return frame[settings.TARGET_METRICS].describe().T


def missing_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Missing-value count and percentage per metric."""
    missing = frame[settings.TARGET_METRICS].isna().sum()
    pct = (missing / len(frame) * 100).round(2)
    return pd.DataFrame({"missing": missing, "pct": pct})


def hourly_profile(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Average value by hour of day (0-23)."""
    return frame.groupby(frame.index.hour)[metric].mean()


def monthly_profile(frame: pd.DataFrame, metric: str) -> pd.Series:
    """Average value by calendar month (1-12)."""
    return frame.groupby(frame.index.month)[metric].mean()


def correlations(frame: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation between metrics."""
    return frame[settings.TARGET_METRICS].corr()
