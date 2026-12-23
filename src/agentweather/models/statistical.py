"""Statistical time-series model for the family comparison: SARIMAX.

An autoregressive model with a daily seasonal term, fitted once on the recent training
history and then run as a rolling-origin forecaster: for every row of the test window it
predicts the value ``horizon`` hours after that row's timestamp using only observations up
to that timestamp. That is the same question the other families answer for the same rows,
so the scores are directly comparable.

The forecast for every origin comes from one pass of the Kalman filter. For a fixed-
parameter ARIMA state space the ``h``-step mean from origin ``t`` is ``Z @ T**h @ a_t``,
where ``a_t`` is the filtered state (observations up to ``t`` only, never the smoothed
state). Missing hours, including the purge gap between the training and test windows, are
left empty and the filter carries the state through them.

It is a benchmark only and is never promoted to the production champion. Any failure (a
missing dependency, a non-converging fit) returns ``None`` rather than aborting the run: a
missing benchmark is reported as unavailable, never filled with a wrong number.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# How many of the most recent hourly observations to fit the parameters on. A bounded window
# keeps the fit fast and avoids long, sometimes non-converging fits on years of hourly data.
TRAIN_TAIL = 2000
ORDER = (2, 1, 1)
SEASONAL_ORDER = (1, 0, 0, 24)      # daily cycle
MIN_OBSERVED = 48


def _hourly_series(frame: pd.DataFrame, metric: str) -> pd.Series:
    """The metric as a gap-free hourly UTC series; hours with no row or no value are NaN."""
    index = pd.to_datetime(frame["timestamp"], utc=True)
    series = pd.Series(frame[metric].to_numpy(dtype="float64"), index=index)
    series = series.groupby(level=0).last().sort_index()
    return series.reindex(pd.date_range(series.index.min(), series.index.max(),
                                        freq="h", tz="UTC"))


def rolling_origin_forecast(fit, series: pd.Series, horizon: int) -> pd.Series:
    """``horizon``-step forecast from every origin of ``series`` using fixed parameters.

    The returned value at index ``t`` forecasts ``series`` at ``t + horizon`` from data up to
    and including ``t``.
    """
    res = fit.apply(series)
    kf = res.filter_results
    design = kf.design[:, :, 0]
    transition = kf.transition[:, :, 0]
    reach = design @ np.linalg.matrix_power(transition, horizon)
    values = (reach @ kf.filtered_state).ravel()
    return pd.Series(values, index=series.index)


def predict_targets(train: pd.DataFrame, test: pd.DataFrame, metric: str,
                    horizon: int) -> pd.Series | None:
    """SARIMAX ``horizon``-hour-ahead forecast per test row, indexed like ``test``.

    Returns ``None`` if statsmodels is unavailable, there is too little history, or the fit
    fails, so the caller can report the statistical benchmark as unavailable.
    """
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError:
        log.warning("statsmodels not installed; skipping the SARIMAX benchmark for %s", metric)
        return None

    fit_series = _hourly_series(train, metric).tail(TRAIN_TAIL)
    test_series = _hourly_series(test, metric)
    if fit_series.notna().sum() < MIN_OBSERVED or test_series.notna().sum() == 0:
        return None

    try:
        fit = SARIMAX(fit_series, order=ORDER, seasonal_order=SEASONAL_ORDER,
                      enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False, maxiter=100)
        span = pd.date_range(fit_series.index.min(), test_series.index.max(),
                             freq="h", tz="UTC")
        full = pd.concat([fit_series, test_series]).groupby(level=0).last().reindex(span)
        forecast = rolling_origin_forecast(fit, full, horizon)
    except Exception as exc:  # noqa: BLE001 - a failed benchmark is reported, not fatal
        log.warning("SARIMAX failed for %s (%s); benchmark unavailable", metric, exc)
        return None

    origin = pd.DatetimeIndex(pd.to_datetime(test["timestamp"], utc=True))
    predicted = pd.Series(forecast.reindex(origin).to_numpy(), index=test.index)
    return predicted if np.isfinite(predicted).any() else None
