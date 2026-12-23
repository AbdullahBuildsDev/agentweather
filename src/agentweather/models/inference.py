"""Serve a 24h-ahead forecast for the latest live features.

For each metric the champion model is used when one is registered and its artifact is
present; otherwise the forecast falls back to the naive persistence baseline (the value
now, carried 24 hours forward) and is flagged as such. When neither is possible the value
is left empty and flagged - a number is never invented. Low-skill targets are marked from
the last metrics report so weak forecasts can be surfaced rather than shown as confident.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import joblib
import pandas as pd

from agentweather.config import settings
from agentweather.features.imputation import VALID_RANGES
from agentweather.models import baseline, dataset, registry

log = logging.getLogger(__name__)


def _low_skill_map(reports_dir: Path) -> dict[tuple[str, str], bool]:
    """Read ``(city, metric) -> low_skill`` from the last metrics report, if present."""
    path = reports_dir / "model_metrics.csv"
    if not path.exists():
        return {}
    try:
        report = pd.read_csv(path)
        best = report[report["is_best"]] if "is_best" in report.columns else report
        return {(r["city"], r["metric"]): bool(r["low_skill"]) for _, r in best.iterrows()}
    except Exception as exc:  # noqa: BLE001 - the report is advisory, never required
        log.warning("could not read low-skill flags (%s); continuing without them", exc)
        return {}


def _in_range(metric: str, value: float) -> bool:
    """Whether a carried-forward observation is physically plausible for ``metric``.

    The champion path clips a model overshoot to the valid range. A persisted observation
    is not an overshoot: a value outside the range is a bad reading, so it is declined (the
    forecast stays empty and flagged) rather than clipped into a plausible-looking number.
    """
    low, high = VALID_RANGES.get(metric, (None, None))
    if low is None:
        return math.isfinite(value)
    return math.isfinite(value) and low <= value <= high


def _champion_value(frame: pd.DataFrame, row: pd.DataFrame, city_key: str, metric: str,
                    models_dir: Path) -> float | None:
    """The champion's prediction for ``row``, or None if no usable champion exists."""
    entry = registry.champion_entry(city_key, metric)
    if not entry:
        return None
    path = models_dir / f"{city_key}__{metric}__{entry['model']}.joblib"
    if not path.exists():
        return None
    model = joblib.load(path)
    features = getattr(model, "feature_names_in_", None)
    cols = list(features) if features is not None else dataset.feature_columns(frame)
    x = row.reindex(columns=cols)
    # Fail loud, not wrong: a missing feature column would be reindexed to NaN and then
    # silently filled by the pipeline's imputer, inventing an input. Decline the champion
    # instead so the caller falls back to the baseline on the real current value.
    if x.isna().to_numpy().any():
        return None
    pred = float(model.predict(x)[0])
    if not math.isfinite(pred):
        return None
    low, high = VALID_RANGES.get(metric, (None, None))
    if low is not None:
        pred = min(max(pred, low), high)
    return pred


def forecast_city(frame: pd.DataFrame, city_key: str,
                  models_dir: Path = settings.MODELS_DIR,
                  reports_dir: Path = settings.REPORTS_DIR) -> dict:
    """24h-ahead forecast per metric for the latest row of an engineered live ``frame``.

    Returns ``{as_of, horizon_hours, metrics: {metric: {value, model, low_skill}}}`` where
    ``model`` is the champion name, ``"baseline"`` (persistence fallback) or ``None`` (no
    value could be produced). ``value`` is ``None`` only when it is genuinely unavailable.
    """
    low_skill = _low_skill_map(reports_dir)
    ordered = frame.sort_values("timestamp")
    row = ordered.iloc[[-1]]
    as_of = pd.to_datetime(row["timestamp"].iloc[0], utc=True)
    age_hours = (pd.Timestamp.now(tz="UTC") - as_of).total_seconds() / 3600

    metrics: dict[str, dict] = {}
    for metric in settings.TARGET_METRICS:
        value: float | None = None
        model_name: str | None = None
        try:
            value = _champion_value(frame, row, city_key, metric, models_dir)
            if value is not None:
                model_name = registry.champion_entry(city_key, metric)["model"]
        except Exception as exc:  # noqa: BLE001 - fall back rather than fail the forecast
            log.warning("champion forecast for %s/%s failed (%s); using baseline",
                        city_key, metric, exc)
            value = None

        if value is None and metric in ordered.columns:
            persisted = baseline.predict(row, metric).iloc[0]
            if pd.notna(persisted) and _in_range(metric, float(persisted)):
                value = float(persisted)
                model_name = "baseline"

        metrics[metric] = {
            "value": value,
            "model": model_name,
            "low_skill": low_skill.get((city_key, metric), False),
        }

    return {
        "as_of": as_of.isoformat(),
        "horizon_hours": settings.FORECAST_HORIZON_HOURS,
        "data_age_hours": round(age_hours, 1),
        "stale": bool(age_hours > settings.LIVE_STALE_HOURS),
        "metrics": metrics,
    }
