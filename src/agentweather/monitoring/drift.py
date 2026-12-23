"""Drift detection: data drift (PSI) and model drift (recent error against expected error).

Data drift
----------
Data drift uses the Population Stability Index (PSI).

PSI compares a reference distribution (older history) with a current one (recent data)
across quantile bins. A single fixed cut-off such as 0.2 does not suit hourly weather: one
week of readings is strongly autocorrelated, so a perfectly ordinary week differs from the
long-run mix and scores far above 0.2. Replaying real history with a fixed 0.2 flagged
roughly nine ordinary weeks in ten for temperature and AQI.

The check is therefore calibrated against the reference itself. Cutting the reference into
windows of the same length as the current one gives the PSI an ordinary window scores against
the rest of the reference. Drift is flagged only when the current PSI exceeds both
``settings.PSI_THRESHOLD`` and the upper tail of those ordinary scores. A real change in the
distribution still stands far outside that tail. When the reference is too short or too flat
to calibrate, the result is ``insufficient_data`` rather than a false "no drift".

Model drift
-----------
A champion registered with a hold-out error is expected to keep roughly that error in
production. ``model_drift`` scores the forecasts it actually made against what was observed
24 hours later and flags drift when the recent RMSE exceeds ``settings.MODEL_DRIFT_FACTOR``
times the registered one. Too few matched forecast/observation pairs is reported as
``insufficient_data``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentweather.config import settings
from agentweather.models import evaluate

_MIN_SAMPLES = 50
MIN_NULL_WINDOWS = 8        # fewest reference windows needed to calibrate a threshold
MAX_NULL_WINDOWS = 60       # reference windows sampled (evenly spaced) for the calibration
NULL_QUANTILE = 0.95


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """Population Stability Index between two 1-D numeric distributions."""
    ref = pd.to_numeric(reference, errors="coerce").dropna()
    cur = pd.to_numeric(current, errors="coerce").dropna()
    if len(ref) < _MIN_SAMPLES or len(cur) < _MIN_SAMPLES:
        return float("nan")

    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    # Fewer than three edges leaves a single bin, so PSI would be 0 no matter how the
    # current data is distributed. For a (near-)constant or heavily zero-inflated reference
    # drift is not measurable here; report that honestly instead of a false "no drift".
    if len(edges) < 3:
        return float("nan")
    edges[0], edges[-1] = -np.inf, np.inf

    ref_prop = np.histogram(ref, bins=edges)[0] / len(ref)
    cur_prop = np.histogram(cur, bins=edges)[0] / len(cur)
    # Floor the proportions so an empty bin does not blow the log up.
    floor = 1e-6
    ref_prop = np.clip(ref_prop, floor, None)
    cur_prop = np.clip(cur_prop, floor, None)
    return float(np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop)))


def calibrated_threshold(reference: pd.Series, window: int) -> tuple[float | None, int]:
    """The PSI an ordinary ``window``-sized slice of ``reference`` stays below, and how many
    reference windows that was measured on.

    Returns ``(None, n)`` when there are too few windows (or too little variation) to say.
    """
    values = pd.to_numeric(reference, errors="coerce").dropna().to_numpy()
    n_windows = len(values) // window if window > 0 else 0
    if n_windows < MIN_NULL_WINDOWS:
        return None, n_windows

    picks = np.unique(np.linspace(0, n_windows - 1, min(n_windows, MAX_NULL_WINDOWS))
                      .round().astype(int))
    scores = []
    for k in picks:
        start, stop = k * window, (k + 1) * window
        rest = np.concatenate([values[:start], values[stop:]])
        score = psi(pd.Series(rest), pd.Series(values[start:stop]))
        if not np.isnan(score):
            scores.append(score)
    if len(scores) < MIN_NULL_WINDOWS:
        return None, len(scores)
    return float(np.quantile(scores, NULL_QUANTILE)), len(scores)


def data_drift(reference: pd.DataFrame, current: pd.DataFrame,
               metrics: list[str] | None = None) -> dict[str, dict]:
    """Per-metric PSI between a reference and a current frame, judged against a threshold
    calibrated on the reference itself.

    Each entry is ``{"psi", "threshold", "status"}`` with status ``ok``, ``drift`` or
    ``insufficient_data`` (psi and threshold are None when it cannot be judged).
    """
    metrics = metrics or settings.TARGET_METRICS
    out: dict[str, dict] = {}
    for metric in metrics:
        unknown = {"psi": None, "threshold": None, "status": "insufficient_data"}
        if metric not in reference.columns or metric not in current.columns:
            out[metric] = unknown
            continue
        value = psi(reference[metric], current[metric])
        window = int(pd.to_numeric(current[metric], errors="coerce").notna().sum())
        threshold, _ = calibrated_threshold(reference[metric], window)
        if np.isnan(value) or threshold is None:
            out[metric] = unknown
            continue
        limit = max(settings.PSI_THRESHOLD, threshold)
        out[metric] = {"psi": round(value, 4), "threshold": round(limit, 4),
                       "status": "drift" if value > limit else "ok"}
    return out


def model_drift(forecasts: pd.DataFrame, observed: pd.DataFrame,
                expected_rmse: dict[str, float]) -> dict[str, dict]:
    """Recent forecast error against the registered champion error, per metric.

    ``forecasts`` holds the stored forecasts (``timestamp`` is the time forecast for, one
    column per metric and a ``<metric>_model`` column naming the model that produced it);
    ``observed`` holds the later observations. Only forecasts made by a champion count, since
    the registered error describes the champion, not the persistence fallback.
    """
    out: dict[str, dict] = {}
    if forecasts is None or forecasts.empty or observed.empty:
        forecasts = pd.DataFrame(columns=["timestamp"])
    obs = observed.assign(timestamp=pd.to_datetime(observed["timestamp"], utc=True))
    cutoff = None
    if not obs.empty:
        cutoff = obs["timestamp"].max() - pd.Timedelta(days=settings.MODEL_DRIFT_WINDOW_DAYS)

    for metric, expected in expected_rmse.items():
        entry = {"recent_rmse": None, "expected_rmse": round(float(expected), 4), "ratio": None,
                 "n": 0, "threshold": settings.MODEL_DRIFT_FACTOR, "status": "insufficient_data"}
        model_col = f"{metric}_model"
        if metric in forecasts.columns and metric in obs.columns and cutoff is not None:
            made = forecasts.assign(timestamp=pd.to_datetime(forecasts["timestamp"], utc=True))
            if model_col in made.columns:
                made = made[made[model_col].notna() & (made[model_col] != "baseline")]
            pairs = made[["timestamp", metric]].merge(
                obs[["timestamp", metric]], on="timestamp", suffixes=("_forecast", "_observed"))
            pairs = pairs.dropna()
            pairs = pairs[pairs["timestamp"] >= cutoff]
            entry["n"] = len(pairs)
            if len(pairs) >= settings.MODEL_DRIFT_MIN_PAIRS and expected > 0:
                recent = evaluate.scores(pairs[f"{metric}_observed"], pairs[f"{metric}_forecast"],
                                         metric in settings.CIRCULAR_METRICS)["rmse"]
                ratio = recent / float(expected)
                entry.update(recent_rmse=round(recent, 4), ratio=round(ratio, 3),
                             status="drift" if ratio > settings.MODEL_DRIFT_FACTOR else "ok")
        out[metric] = entry
    return out
