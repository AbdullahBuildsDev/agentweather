"""Data-drift detection with the Population Stability Index (PSI).

PSI compares a reference distribution (older history) with a current one (recent data)
across quantile bins; a value above ``settings.PSI_THRESHOLD`` means the distribution has
shifted enough to warrant attention. The check reports ``insufficient_data`` rather than a
false "no drift" when there is too little to compare.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from agentweather.config import settings

_MIN_SAMPLES = 50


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


def data_drift(reference: pd.DataFrame, current: pd.DataFrame,
               metrics: list[str] | None = None) -> dict[str, dict]:
    """Per-metric PSI between a reference and a current frame.

    Each entry is ``{"psi": float|None, "status": "ok"|"drift"|"insufficient_data"}``.
    """
    metrics = metrics or settings.TARGET_METRICS
    out: dict[str, dict] = {}
    for metric in metrics:
        if metric not in reference.columns or metric not in current.columns:
            out[metric] = {"psi": None, "status": "insufficient_data"}
            continue
        value = psi(reference[metric], current[metric])
        if np.isnan(value):
            out[metric] = {"psi": None, "status": "insufficient_data"}
        else:
            status = "drift" if value > settings.PSI_THRESHOLD else "ok"
            out[metric] = {"psi": round(value, 4), "status": status}
    return out
