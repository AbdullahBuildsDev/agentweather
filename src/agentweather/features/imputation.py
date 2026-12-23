"""Impute gaps with a documented, past-only strategy and record data quality per metric.

Short gaps (up to ``max_ffill_hours``) are forward-filled from known past values and
the filled cells are labelled ``imputed`` in ``<metric>_source``, so imputed values are
never mistaken for observations. Values outside a physical range fail validation: they
are left empty and labelled ``invalid`` - a visible gap is safer than a stale fill.
Anything still empty is labelled ``missing``. ``anomaly_flag`` is True when any value on
the row is imputed, invalid or missing. Nothing reads a future value, so this adds no
leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentweather.config import schema, settings

# Physically plausible range per metric; values outside are treated as validation errors.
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


def quality_flag(frame: pd.DataFrame) -> pd.Series:
    """True for rows where any metric is imputed, invalid or missing.

    Works on raw rows (labels are an API name or ``missing``) and on imputed rows alike. A row
    with no provenance label for a metric counts as flagged only when its value is empty.
    """
    flag = pd.Series(False, index=frame.index)
    for metric in settings.TARGET_METRICS:
        col = schema.source_column(metric)
        has_value = frame[metric].notna() if metric in frame.columns else None
        if col in frame.columns:
            flag |= frame[col].isin(settings.FILLED_SOURCES)
            if has_value is not None:
                flag |= frame[col].isna() & ~has_value
        elif has_value is not None:
            flag |= ~has_value
    return flag


def _ensure_source(frame: pd.DataFrame, metric: str) -> None:
    """Make sure a per-metric source column exists; infer observed/missing for legacy frames."""
    col = schema.source_column(metric)
    if col not in frame.columns:
        frame[col] = np.where(frame[metric].notna(), settings.SRC_OBSERVED, settings.SRC_MISSING)
    else:
        frame[col] = frame[col].where(frame[col].notna(), settings.SRC_MISSING)


def impute(frame: pd.DataFrame, max_ffill_hours: int = 3) -> pd.DataFrame:
    """Forward-fill short gaps, leave invalid and long gaps empty, and flag the row."""
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    metrics = [m for m in settings.TARGET_METRICS if m in frame.columns]

    for metric in metrics:
        _ensure_source(frame, metric)

    out_of_range = {}
    for metric in metrics:
        low, high = VALID_RANGES[metric]
        oor = ((frame[metric] < low) | (frame[metric] > high)).fillna(False)
        out_of_range[metric] = oor
        frame.loc[oor, metric] = np.nan

    for metric in metrics:
        col = schema.source_column(metric)
        missing_before = frame[metric].isna()
        frame[metric] = frame[metric].ffill(limit=max_ffill_hours)

        filled = missing_before & frame[metric].notna() & ~out_of_range[metric]
        frame.loc[filled, col] = settings.SRC_IMPUTED

        # Out-of-range values are left empty, never forward-filled.
        frame.loc[out_of_range[metric], metric] = np.nan
        frame.loc[out_of_range[metric], col] = settings.SRC_INVALID

        still_missing = frame[metric].isna() & ~out_of_range[metric]
        frame.loc[still_missing, col] = settings.SRC_MISSING

    frame["anomaly_flag"] = quality_flag(frame)
    return frame
