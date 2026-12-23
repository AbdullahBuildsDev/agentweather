"""Source the training data from the feature store, with a regenerate fallback.

The raw-observations group grows every hour as live data is ingested, so new data reaches
the models instead of training forever on the static backfill. The group is read from
Hopsworks when reachable, else the local buffer; if neither has usable history (a cold
start, or a quota reset that cleared both) it regenerates from the backfill as the last
resort. The newest timestamp is checked so stale data is never trained on silently.

The engineered features and targets are kept in the training-features group. Training reads
that group and only recomputes the recent tail (a week plus a warm-up), where targets have
just become known and the newest rows were still missing theirs, then writes the refreshed
tail back. If the stored group is missing, has a different schema or does not line up with
the raw data, the features are rebuilt from raw in full, so the stored copy is an
optimisation that can never change the result.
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
# Stored rows this close to the end are recomputed: their 24h-ahead targets were unknown when
# they were stored, and recent raw values may have been filled in since.
TAIL_DAYS = 7
# History fed to the feature builder before the first recomputed row, so lags, rolling
# windows and short-gap fills there match a full rebuild (the longest window is 24 hours).
WARMUP_HOURS = 72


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


def _full_rebuild(city_raw: pd.DataFrame) -> pd.DataFrame:
    return build_features(city_raw, with_targets=True)


def _from_stored(city_raw: pd.DataFrame, stored: pd.DataFrame | None) -> tuple[pd.DataFrame, bool]:
    """Features and targets for one city, reusing stored rows when they are trustworthy.

    Returns the frame and whether the stored rows were reused (False means a full rebuild).
    """
    if stored is None or stored.empty:
        return _full_rebuild(city_raw), False

    stored = stored.copy()
    stored["timestamp"] = pd.to_datetime(stored["timestamp"], utc=True)
    stored = stored.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
    raw_times = pd.to_datetime(city_raw["timestamp"], utc=True)
    cutoff = stored["timestamp"].max() - pd.Timedelta(days=TAIL_DAYS)
    kept = stored[stored["timestamp"] < cutoff]

    # The kept rows must be exactly the hourly rows the raw data has before the cutoff.
    first = raw_times.min().floor("h")
    expected_rows = int((cutoff - first) / pd.Timedelta(hours=1))
    if kept.empty or len(kept) != expected_rows or kept["timestamp"].min() != first:
        return _full_rebuild(city_raw), False

    tail_raw = city_raw[raw_times >= cutoff - pd.Timedelta(hours=WARMUP_HOURS)]
    tail = _full_rebuild(tail_raw)
    tail = tail[pd.to_datetime(tail["timestamp"], utc=True) >= cutoff]
    if tail.empty or set(tail.columns) != set(stored.columns):
        return _full_rebuild(city_raw), False
    frame = pd.concat([kept[tail.columns], tail], ignore_index=True)
    return frame.sort_values("timestamp").reset_index(drop=True), True


def _publish(store: FeatureStore, frames: dict[str, pd.DataFrame], reused: dict[str, bool]) -> None:
    """Write the refreshed rows back: the tail when stored rows were reused, else everything."""
    for city_key, frame in frames.items():
        rows = frame
        if reused[city_key]:
            times = pd.to_datetime(frame["timestamp"], utc=True)
            rows = frame[times >= times.max() - pd.Timedelta(days=TAIL_DAYS)]
        try:
            store.write(settings.FG_TRAINING, rows, "Engineered training features and targets")
        except Exception as exc:  # noqa: BLE001 - the stored copy is an optimisation only
            log.warning("could not refresh '%s' for %s (%s)", settings.FG_TRAINING, city_key, exc)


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
    try:
        stored = store.read(settings.FG_TRAINING)
    except Exception as exc:  # noqa: BLE001 - fall back to a rebuild from raw
        log.warning("could not read '%s' (%s); rebuilding from raw", settings.FG_TRAINING, exc)
        stored = None
    if stored is not None and "city" not in stored.columns:
        stored = None

    frames: dict[str, pd.DataFrame] = {}
    reused: dict[str, bool] = {}
    for city in settings.CITIES.values():
        city_raw = raw[raw["city"] == city.key]
        if city_raw.empty:
            continue
        city_stored = None if stored is None else stored[stored["city"] == city.key]
        frames[city.key], reused[city.key] = _from_stored(city_raw, city_stored)
    report["features"] = {k: ("stored+tail" if v else "rebuilt") for k, v in reused.items()}
    _publish(store, frames, reused)
    return frames, report
