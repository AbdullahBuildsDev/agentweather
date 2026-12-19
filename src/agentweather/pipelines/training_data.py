"""Source the training data from the feature store, with a regenerate fallback.

Training rebuilds its features from the raw-observations group, which grows every hour as
live data is ingested - so new data reaches the models instead of training forever on the
static backfill. The group is read from Hopsworks when reachable, else the local buffer;
if neither has usable history (a cold start, or a quota reset that cleared both) it
regenerates from the backfill as the last resort. The newest timestamp is checked so
stale data is never trained on silently.
"""

from __future__ import annotations

import logging

import pandas as pd

from agentweather.config import settings
from agentweather.features.build import build_features
from agentweather.pipelines import backfill
from agentweather.store.feature_store import FeatureStore

log = logging.getLogger(__name__)

# Each city needs at least this much hourly history before it is trainable; fewer rows
# triggers a full regeneration rather than training on a few weeks of live data.
MIN_RAW_ROWS_PER_CITY = 24 * 300
# Newest row older than the archive lag plus a margin means live ingestion has stalled.
FRESHNESS_MAX_DAYS = settings.ARCHIVE_LAG_DAYS + 3


class TrainingDataError(RuntimeError):
    """Raised when no raw observations can be sourced to train on."""


def _insufficient(raw: pd.DataFrame | None) -> bool:
    """True when any city has too little history to train on honestly."""
    if raw is None or raw.empty or "city" not in raw.columns:
        return True
    counts = raw.groupby("city").size()
    return any(counts.get(city.key, 0) < MIN_RAW_ROWS_PER_CITY
               for city in settings.CITIES.values())


def _read_local_raw() -> pd.DataFrame | None:
    frames = [pd.read_parquet(settings.RAW_DIR / f"{city.key}.parquet")
              for city in settings.CITIES.values()
              if (settings.RAW_DIR / f"{city.key}.parquet").exists()]
    return pd.concat(frames, ignore_index=True) if frames else None


def _freshness_report(frame: pd.DataFrame) -> dict:
    newest = pd.to_datetime(frame["timestamp"], utc=True).max()
    age_days = (pd.Timestamp.now(tz="UTC") - newest).total_seconds() / 86400
    stale = age_days > FRESHNESS_MAX_DAYS
    if stale:
        log.warning("training data is stale: newest row is %.1f days old (limit %d); "
                    "check that hourly ingestion is running", age_days, FRESHNESS_MAX_DAYS)
    return {"newest": newest.isoformat(), "age_days": round(age_days, 2), "stale": bool(stale)}


def load_city_training_frames(store: FeatureStore | None = None,
                              ) -> tuple[dict[str, pd.DataFrame], dict]:
    """Return per-city engineered training frames (with targets) and a freshness report."""
    store = store or FeatureStore()
    raw = store.read(settings.FG_RAW)

    if _insufficient(raw):
        held = 0 if raw is None else len(raw)
        log.warning("raw observations unavailable or too small per city (%d rows total); "
                    "regenerating from backfill", held)
        backfill.run_backfill()
        raw = _read_local_raw()
        if raw is not None and not raw.empty:
            # Seed the raw group with the backfill so later runs read the growing store
            # instead of re-pulling three years every time: this connects the learn loop.
            store.write(settings.FG_RAW, raw, description="raw observations (backfill seed)")
            log.info("seeded '%s' with %d backfilled rows", settings.FG_RAW, len(raw))

    if raw is None or raw.empty:
        raise TrainingDataError("no raw observations available to train on")

    report = _freshness_report(raw)
    frames: dict[str, pd.DataFrame] = {}
    for city in settings.CITIES.values():
        city_raw = raw[raw["city"] == city.key]
        if not city_raw.empty:
            frames[city.key] = build_features(city_raw, with_targets=True)
    return frames, report
