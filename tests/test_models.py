"""Model dataset, baseline and evaluation checks on small synthetic frames."""

import numpy as np
import pandas as pd
import pytest

from agentweather.config import settings
from agentweather.features.build import build_features
from agentweather.models import (
    baseline,
    classical,
    dataset,
    deep,
    evaluate,
    statistical,
)
from agentweather.pipelines import training_pipeline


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


def test_circular_scores_treat_wrap_as_a_small_error():
    y = pd.Series([1.0, 359.0, 180.0])
    pred = pd.Series([359.0, 1.0, 182.0])
    assert evaluate.scores(y, pred, circular=True)["rmse"] < evaluate.scores(y, pred)["rmse"]
    assert evaluate.scores(y, pred, circular=True)["mae"] < 5.0


def test_circular_climatology_uses_circular_mean_for_wind_direction():
    hours = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")  # all at hour 0
    train = pd.DataFrame({"timestamp": hours, "wind_direction": [350.0, 10.0, 350.0, 10.0]})
    test = pd.DataFrame({"timestamp": [pd.Timestamp("2024-02-01", tz="UTC")]})
    pred = baseline.climatology(train, test, "wind_direction").iloc[0] % 360
    # The circular mean of {350, 10} is 0/360, not the arithmetic 180.
    assert min(pred, 360 - pred) < 5


def test_circular_r2_uses_the_circular_mean_not_the_arithmetic_mean():
    y = pd.Series([10.0, 350.0])     # circular mean is 0; arithmetic mean is 180
    pred = pd.Series([0.0, 0.0])     # predicting the true central direction -> no skill
    assert abs(evaluate.scores(y, pred, circular=True)["r2"]) < 0.1


def test_climatology_predicts_the_hour_of_day_mean():
    ts = pd.date_range("2024-01-01", periods=48, freq="h", tz="UTC")
    train = pd.DataFrame({"timestamp": ts, "temperature": [float(t.hour) for t in ts]})
    test = pd.DataFrame({"timestamp": ts[:3], "temperature": [0.0, 0.0, 0.0]})
    pred = baseline.climatology(train, test, "temperature")
    assert np.isclose(pred.iloc[0], 0.0) and np.isclose(pred.iloc[1], 1.0)


def test_time_split_purges_boundary_rows():
    train, test = dataset.time_split(_frame(100), test_fraction=0.2, purge=24)
    assert len(train) == 56 and len(test) == 20


def test_classical_models_fit_and_predict():
    train, test = dataset.time_split(_frame())
    x_train, y_train = dataset.make_xy(train, "temperature")
    x_test, _ = dataset.make_xy(test, "temperature")
    for model in classical.build_models().values():
        model.fit(x_train, y_train)
        assert len(model.predict(x_test)) == len(x_test)


def _training_frame(rows: int = 400) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    rng = np.random.default_rng(1)
    data = {"timestamp": ts, "city": "testville"}
    for metric in settings.TARGET_METRICS:
        data[metric] = rng.uniform(0, 20, rows)
    data["wind_direction"] = rng.uniform(0, 360, rows)
    data["temperature"] = 15 + 10 * np.sin(np.arange(rows) * 2 * np.pi / 24)
    return build_features(pd.DataFrame(data))


def test_evaluate_city_metric_selects_reports_and_decides_promotion():
    result = training_pipeline.evaluate_city_metric(_training_frame(), "temperature")
    assert result is not None
    assert result["best_name"] in classical.build_models()
    # The champion is always chosen from the classical family, but every family is reported:
    # the two references, classical, and the deep benchmark (statistical too when available).
    models = {r["model"] for r in result["rows"]}
    assert {"baseline", "climatology", *classical.build_models(), *deep.build_models()} <= models
    families = {r["family"] for r in result["rows"]}
    assert {"reference", "classical", "deep"} <= families
    assert isinstance(result["promote"], bool)


def test_statistical_benchmark_forecasts_each_test_row():
    frame = _training_frame(rows=600)
    dev, test = dataset.time_split(frame, purge=settings.FORECAST_HORIZON_HOURS)
    pred = statistical.predict_targets(dev, test, "temperature",
                                       settings.FORECAST_HORIZON_HOURS)
    if pred is None:
        # statsmodels is a training-job dependency, not in the slim deploy set CI installs;
        # where the benchmark is unavailable there is nothing to forecast-check here.
        pytest.skip("statistical benchmark (statsmodels) unavailable")
    assert len(pred) == len(test)
    assert pred.notna().any()


def test_statistical_benchmark_unavailable_on_short_series():
    frame = _training_frame(rows=60)
    dev, test = dataset.time_split(frame, purge=settings.FORECAST_HORIZON_HOURS)
    # Too little history to fit: the benchmark is reported unavailable, never a wrong number.
    assert statistical.predict_targets(dev, test, "temperature",
                                       settings.FORECAST_HORIZON_HOURS) is None


def test_evaluate_uses_angular_error_for_wind_direction():
    result = training_pipeline.evaluate_city_metric(_training_frame(), "wind_direction")
    assert result is not None
    assert all(r["circular"] for r in result["rows"])


def test_mlp_early_stops_on_the_newest_rows_not_a_random_slice(monkeypatch):
    from sklearn.neural_network import MLPRegressor

    from agentweather.models import deep

    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, 3))
    y = 2 * x[:, 0] + rng.normal(scale=0.1, size=300)

    trained_on = []
    original = MLPRegressor.partial_fit

    def spy(self, features, target):
        trained_on.append(len(features))
        return original(self, features, target)

    monkeypatch.setattr(MLPRegressor, "partial_fit", spy)
    model = deep.build_models()["mlp"].fit(x, y)
    net = model.named_steps["model"]

    assert deep.validation_split(300, 0.1) == 270
    assert net.n_train_rows_ == 270 and net.validation_size_ == 30
    assert set(trained_on) == {270}            # the newest 30 rows are never trained on
    assert net.best_epoch_ >= 1 and np.isfinite(net.best_val_rmse_)
    assert len(model.predict(x)) == 300


def _seasonal_series(rows: int = 900) -> pd.Series:
    idx = pd.date_range("2024-01-01", periods=rows, freq="h", tz="UTC")
    rng = np.random.default_rng(3)
    values = 20 + 8 * np.sin(2 * np.pi * np.arange(rows) / 24) + rng.normal(0, 0.8, rows)
    return pd.Series(values, index=idx)


def test_sarimax_rolling_origin_matches_statsmodels_and_has_real_variance():
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = _seasonal_series()
    fit = SARIMAX(series.iloc[:600], order=statistical.ORDER,
                  seasonal_order=statistical.SEASONAL_ORDER,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    forecast = statistical.rolling_origin_forecast(fit, series, 24)

    # Exact against statsmodels' own 24-step forecast from one origin.
    origin = 700
    reference = fit.apply(series.iloc[:origin + 1]).get_forecast(steps=24).predicted_mean
    assert np.isclose(forecast.iloc[origin], float(np.asarray(reference)[-1]), atol=1e-6)

    # A genuine per-row forecast tracks the cycle: it varies like the series itself and
    # is far closer to the value 24h ahead than a flat line would be.
    actual = series.shift(-24)
    ok = actual.notna()
    assert forecast[ok].std() > 0.5 * actual[ok].std()
    assert np.sqrt(((forecast[ok] - actual[ok]) ** 2).mean()) < 0.6 * actual[ok].std()


def test_sarimax_forecast_uses_no_observations_after_the_origin():
    pytest.importorskip("statsmodels")
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = _seasonal_series()
    fit = SARIMAX(series.iloc[:600], order=statistical.ORDER,
                  seasonal_order=statistical.SEASONAL_ORDER,
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
    changed = series.copy()
    changed.iloc[701:] = 1000.0                  # garbage after the origin
    a = statistical.rolling_origin_forecast(fit, series, 24)
    b = statistical.rolling_origin_forecast(fit, changed, 24)
    assert np.allclose(a.iloc[:701], b.iloc[:701])


def test_statistical_benchmark_is_scored_on_every_test_row_it_reports():
    pytest.importorskip("statsmodels")
    frame = _training_frame(rows=700)
    result = training_pipeline.evaluate_city_metric(frame, "temperature")
    families = {r["model"]: r["family"] for r in result["rows"]}
    assert families.get("sarimax") == "statistical"
    sarimax_row = next(r for r in result["rows"] if r["model"] == "sarimax")
    assert np.isfinite(sarimax_row["rmse"])
