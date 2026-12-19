"""Tests for the imputation strategy: past-only fills, honest provenance, flags."""

import numpy as np
import pandas as pd

from agentweather.config import schema, settings
from agentweather.features import imputation


def _frame(values, metric="temperature"):
    idx = pd.date_range("2024-01-01", periods=len(values), freq="h", tz="UTC")
    data = {"timestamp": idx, "city": "testville"}
    for m in settings.TARGET_METRICS:
        data[m] = 1.0
        data[schema.source_column(m)] = settings.SRC_ARCHIVE
    frame = pd.DataFrame(data)
    frame[metric] = values
    frame[schema.source_column(metric)] = [
        settings.SRC_MISSING if v is None or (isinstance(v, float) and np.isnan(v))
        else settings.SRC_ARCHIVE for v in values
    ]
    return frame


def test_short_gap_is_forward_filled_and_labelled_imputed():
    result = imputation.impute(_frame([10.0, np.nan, np.nan, 13.0]), max_ffill_hours=3)
    col = schema.source_column("temperature")
    assert result["temperature"].iloc[1] == 10.0
    assert result[col].iloc[1] == settings.SRC_IMPUTED
    assert result[col].iloc[0] == settings.SRC_ARCHIVE


def test_out_of_range_value_is_left_empty_not_forward_filled():
    result = imputation.impute(_frame([10.0, 999.0, 11.0]))
    col = schema.source_column("temperature")
    assert np.isnan(result["temperature"].iloc[1])
    assert result[col].iloc[1] == settings.SRC_INVALID


def test_long_gap_beyond_limit_stays_missing():
    result = imputation.impute(_frame([5.0, np.nan, np.nan, np.nan, np.nan]), max_ffill_hours=2)
    col = schema.source_column("temperature")
    assert np.isnan(result["temperature"].iloc[4])
    assert result[col].iloc[4] == settings.SRC_MISSING


def test_anomaly_flag_marks_only_rows_that_are_not_clean_observations():
    result = imputation.impute(_frame([10.0, np.nan, 12.0]), max_ffill_hours=1)
    assert bool(result["anomaly_flag"].iloc[1])
    assert not bool(result["anomaly_flag"].iloc[0])
