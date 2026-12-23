"""Statistical time-series model for the family comparison: SARIMAX.

An autoregressive model fitted on the metric's own recent history and used to forecast the
value ``horizon`` hours ahead for each row in the test window, so it is scored on the same
rows as the other families. It represents the statistical family in the evaluation; it is a
benchmark only and is never promoted to the production champion.

The fit is bounded to a recent window to stay fast and stable, and any failure (a missing
dependency, a non-converging fit) returns ``None`` rather than aborting the run - a missing
benchmark is reported as unavailable, never filled with a wrong number.
"""

from __future__ import annotations

import logging

import pandas as pd

log = logging.getLogger(__name__)

# How many of the most recent hourly observations to fit on. A bounded window keeps the fit
# fast and avoids the long, sometimes non-converging fits of SARIMAX on years of hourly data.
TRAIN_TAIL = 2000
ORDER = (2, 1, 2)


def _series(frame: pd.DataFrame, metric: str) -> pd.Series | None:
    """The metric's observed values as an hourly-indexed series over the training tail."""
    sub = frame.sort_values("timestamp")
    index = pd.to_datetime(sub["timestamp"], utc=True)
    series = pd.Series(sub[metric].to_numpy(), index=index).tail(TRAIN_TAIL)
    series = series.interpolate(limit_direction="both")
    if series.isna().all() or len(series) < 48:
        return None
    series.index.freq = pd.infer_freq(series.index)
    return series


def predict_targets(train: pd.DataFrame, test: pd.DataFrame, metric: str,
                    horizon: int) -> pd.Series | None:
    """SARIMAX ``horizon``-hour-ahead forecast per test row, indexed like ``test``.

    Returns ``None`` if statsmodels is unavailable or the fit fails, so the caller can report
    the statistical benchmark as unavailable instead of substituting a wrong value.
    """
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError:
        log.warning("statsmodels not installed; skipping the SARIMAX benchmark for %s", metric)
        return None

    series = _series(train, metric)
    if series is None:
        return None

    test_time = pd.to_datetime(test["timestamp"], utc=True)
    last = series.index[-1]
    target_time = test_time + pd.Timedelta(hours=horizon)
    steps = int((target_time.max() - last) / pd.Timedelta(hours=1))
    if steps <= 0:
        return None

    try:
        fit = SARIMAX(series, order=ORDER,
                      enforce_stationarity=False,
                      enforce_invertibility=False).fit(disp=False)
        forecast = fit.get_forecast(steps=steps).predicted_mean
    except Exception as exc:  # noqa: BLE001 - a failed benchmark is reported, not fatal
        log.warning("SARIMAX fit failed for %s (%s); benchmark unavailable", metric, exc)
        return None

    # Read the forecast curve at each test row's target hour; align back to the test index.
    predicted = target_time.map(forecast)
    predicted.index = test.index
    return predicted
