"""SHAP explainability checks on a small fitted model."""

import numpy as np
import pandas as pd

from agentweather.models import classical, dataset, explain


def _frame(rows: int = 300) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    temperature = rng.uniform(0, 40, rows)
    humidity = rng.uniform(0, 100, rows)
    return pd.DataFrame({
        "timestamp": ts,
        "city": "testville",
        "source": "primary",
        "anomaly_flag": False,
        "temperature": temperature,
        "humidity": humidity,
        "target_temperature": np.roll(temperature, -24),
    })


def _ranked(model_name: str) -> pd.Series:
    frame = _frame()
    train, _ = dataset.time_split(frame)
    x_train, y_train = dataset.make_xy(train, "temperature")
    model = classical.build_models()[model_name]
    model.fit(x_train, y_train)
    return explain.explain_model(model, frame, "temperature", sample_size=50)


def test_tree_importances_cover_all_features_sorted():
    ranked = _ranked("random_forest")
    assert list(ranked.index) == list(ranked.sort_values(ascending=False).index)
    assert set(ranked.index) == {"temperature", "humidity"}


def test_linear_importances_are_non_negative():
    ranked = _ranked("ridge")
    assert (ranked >= 0).all()
