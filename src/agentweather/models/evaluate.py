"""Regression metrics for the hold-out period, with wrap-aware error for angles."""

from __future__ import annotations

import numpy as np


def _angular_residual(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Signed smallest-arc difference in degrees, so 359 vs 1 is 2, not 358."""
    return (y_pred - y_true + 180.0) % 360.0 - 180.0


def scores(y_true, y_pred, circular: bool = False) -> dict[str, float]:
    """Return RMSE, MAE and R2 as plain floats; circular uses wrap-aware angular error."""
    true = np.asarray(y_true, dtype="float64")
    pred = np.asarray(y_pred, dtype="float64")

    if circular:
        residual = _angular_residual(true, pred)
        # The reference is the circular mean direction, not the arithmetic mean: the mean of
        # 350 and 10 is 0, not 180, so R2 is measured against the true central direction.
        radians = np.deg2rad(true)
        mean_dir = np.rad2deg(np.arctan2(np.sin(radians).mean(), np.cos(radians).mean()))
        total = _angular_residual(true, np.full_like(true, mean_dir))
    else:
        residual = pred - true
        total = true - true.mean()

    ss_res = float(np.sum(residual**2))
    ss_tot = float(np.sum(total**2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0

    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(np.mean(np.abs(residual))),
        "r2": float(r2),
    }
