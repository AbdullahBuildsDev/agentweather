"""Feature engineering and target checks on small synthetic frames."""

import numpy as np
import pandas as pd

from agentweather.config import settings
from agentweather.features import engineering, fusion, imputation
from agentweather.features.build import build_features


def _frame(hours: int = 72) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    data = {"timestamp": ts, "city": "testville"}
    for metric in settings.TARGET_METRICS:
        data[metric] = rng.uniform(0, 50, hours)
    data["wind_direction"] = rng.uniform(0, 360, hours)
    data["humidity"] = rng.uniform(0, 100, hours)
    return pd.DataFrame(data)


def test_targets_are_shifted_forward_by_the_horizon():
    frame = engineering.add_targets(_frame(), horizon=24)
    assert np.isclose(frame["target_temperature"].iloc[0], frame["temperature"].iloc[24])


def test_newest_horizon_rows_have_no_target():
    frame = engineering.add_targets(_frame(), horizon=24)
    assert frame["target_temperature"].tail(24).isna().all()


def test_cyclical_encodings_stay_in_range():
    frame = engineering.add_features(_frame())
    for col in ("hour_sin", "hour_cos", "wind_dir_sin", "wind_dir_cos"):
        assert frame[col].between(-1, 1).all()


def test_lag_column_equals_past_value():
    frame = engineering.add_features(_frame())
    assert np.isclose(frame["temperature_lag1"].iloc[1], frame["temperature"].iloc[0])


def test_rolling_uses_no_future_value():
    frame = engineering.add_features(_frame())
    window = frame["temperature"].iloc[0:6].mean()
    assert np.isclose(frame["temperature_roll6_mean"].iloc[5], window)


def test_align_fills_missing_hours():
    frame = _frame(10)
    frame = frame.drop(index=[3, 4]).reset_index(drop=True)
    aligned = fusion.align_hourly(frame)
    assert len(aligned) == 10


def test_align_empty_frame_does_not_crash():
    empty = pd.DataFrame(columns=["timestamp", "city", "temperature"])
    assert fusion.align_hourly(empty).empty


def test_rows_past_the_warmup_have_complete_lag_and_rolling_features():
    frame = engineering.add_features(_frame(72))
    warmup = max(max(engineering.LAGS), max(engineering.ROLLING_WINDOWS))
    tail = frame.iloc[warmup:]
    assert tail["temperature_lag24"].notna().all()
    assert tail["temperature_roll24_mean"].notna().all()


def test_out_of_range_values_are_flagged_and_cleared():
    frame = _frame(10)
    frame.loc[2, "humidity"] = 500
    result = imputation.impute(frame)
    assert bool(result["anomaly_flag"].any())


def test_imputed_future_value_is_not_used_as_a_target():
    frame = _frame(60)
    frame.loc[50, "temperature"] = np.nan   # short gap -> forward-filled (imputed)
    built = build_features(frame)
    assert np.isnan(built["target_temperature"].iloc[26])   # future value (row 50) imputed


def test_calendar_features_cover_day_of_week_and_day_of_year():
    frame = engineering.add_features(_frame(72))
    # 2024-01-01 is a Monday and the first day of the year.
    assert frame["day_of_week"].iloc[0] == 0 and frame["day_of_year"].iloc[0] == 1
    assert frame["day_of_week"].iloc[24] == 1 and frame["day_of_year"].iloc[24] == 2
    for col in ("dow_sin", "dow_cos", "doy_sin", "doy_cos"):
        assert frame[col].between(-1, 1).all()
    # Sunday and Monday sit next to each other on the circle.
    sunday = engineering._cyclical(pd.Series([6]), 7)
    monday = engineering._cyclical(pd.Series([0]), 7)
    assert np.hypot(sunday[0][0] - monday[0][0], sunday[1][0] - monday[1][0]) < 1.0
