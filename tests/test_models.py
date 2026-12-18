"""Model dataset, baseline and evaluation checks on small synthetic frames."""

import numpy as np
import pandas as pd

from agentweather.models import baseline, classical, dataset, evaluate


def _frame(rows: int = 200) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    temperature = rng.uniform(0, 40, rows)
    return pd.DataFrame({
        "timestamp": ts,
        "city": "testville",
        "source": "primary",
        "anomaly_flag": False,
        "temperature": temperature,
        "temperature_lag1": np.roll(temperature, 1),
        "target_temperature": np.roll(temperature, -24),
    })


def test_time_split_is_chronological():
    train, test = dataset.time_split(_frame(100), test_fraction=0.2)
    assert len(train) == 80 and len(test) == 20
    assert train["timestamp"].max() < test["timestamp"].min()


def test_feature_columns_exclude_identity_meta_and_targets():
    cols = dataset.feature_columns(_frame())
    for excluded in ("city", "timestamp", "source", "anomaly_flag", "target_temperature"):
        assert excluded not in cols
    assert "temperature" in cols and "temperature_lag1" in cols


def test_baseline_predicts_current_value():
    frame = _frame()
    assert baseline.predict(frame, "temperature").equals(frame["temperature"])


def test_scores_are_perfect_for_exact_prediction():
    y = pd.Series([1.0, 2.0, 3.0, 4.0])
    result = evaluate.scores(y, y)
    assert result["rmse"] == 0.0 and result["mae"] == 0.0
    assert np.isclose(result["r2"], 1.0)


def test_classical_models_fit_and_predict():
    train, test = dataset.time_split(_frame())
    x_train, y_train = dataset.make_xy(train, "temperature")
    x_test, _ = dataset.make_xy(test, "temperature")
    for model in classical.build_models().values():
        model.fit(x_train, y_train)
        assert len(model.predict(x_test)) == len(x_test)
