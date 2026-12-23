"""Assemble one hourly record per timestamp for a city, with per-metric provenance.

Each metric is read from its pinned primary source; where the primary has no value
the fixed backup is used instead, and the row records which source actually supplied
the value in ``<metric>_source``. A switch is therefore never silent. A source that
fails to respond is isolated: its metrics read as empty with source ``missing`` rather
than aborting the whole city or run.
"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pandas as pd

from agentweather.config import schema, settings
from agentweather.config.settings import City, SourcePlan
from agentweather.data import open_meteo
from agentweather.features.imputation import quality_flag

log = logging.getLogger(__name__)

_FIELD_TO_METRIC = {field: metric for metric, field in settings.API_FIELDS.items()}

_FETCHERS = {
    settings.SRC_ARCHIVE: open_meteo.fetch_archive,
    settings.SRC_FORECAST: open_meteo.fetch_historical_forecast,
    settings.SRC_AIR_QUALITY: open_meteo.fetch_air_quality,
}


def _fields_for_sources(plan: dict[str, SourcePlan]) -> dict[str, list[str]]:
    """Every source a metric may use (primary or backup), mapped to the fields to request."""
    grouped: dict[str, set[str]] = {}
    for metric, source_plan in plan.items():
        field = settings.API_FIELDS[metric]
        for source in (source_plan.primary, *source_plan.backup):
            grouped.setdefault(source, set()).add(field)
    return {source: sorted(fields) for source, fields in grouped.items()}


def _recent_plan() -> dict[str, SourcePlan]:
    """Source plan for recent hours: the lagging archive is replaced by the forecast API.

    The archive publishes several days late, so recent hours come from the forecast
    source instead. This is recorded as that metric's source, not swapped silently.
    """
    recent: dict[str, SourcePlan] = {}
    for metric, source_plan in settings.METRIC_SOURCES.items():
        primary = (settings.SRC_FORECAST if source_plan.primary == settings.SRC_ARCHIVE
                   else source_plan.primary)
        backup = [b for b in source_plan.backup if b != settings.SRC_ARCHIVE and b != primary]
        recent[metric] = SourcePlan(primary, backup)
    return recent


class SourceUnavailable(RuntimeError):
    """A source failed while a complete history was required (backfill, bootstrap)."""


def _safe_fetch(source: str, city: City, start: date, end: date,
                fields: list[str]) -> pd.DataFrame | None:
    """Fetch one source's fields, returning None if it fails so other sources survive."""
    try:
        frame = _FETCHERS[source](city.latitude, city.longitude, start, end, fields)
    except open_meteo.OpenMeteoError as exc:
        log.warning("source '%s' unavailable for %s (%s); its metrics read as missing",
                    source, city.key, exc)
        return None
    return frame.rename(columns=_FIELD_TO_METRIC)


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=schema.RAW_COLUMNS)


def _assemble(city: City, start: date, end: date, plan: dict[str, SourcePlan],
              strict: bool = False) -> pd.DataFrame:
    """Build one metric table for a city, choosing per metric: primary, then each backup.

    A source that fails is isolated: its metrics read as empty with source ``missing``, so an
    hourly run keeps what it can. With ``strict`` any failed source raises instead, because a
    backfill built on a failed source would seed a silently gappy history.
    """
    frames = {source: _safe_fetch(source, city, start, end, fields)
              for source, fields in _fields_for_sources(plan).items()}
    failed = sorted(source for source, frame in frames.items() if frame is None)
    if strict and failed:
        raise SourceUnavailable(f"{city.key}: {', '.join(failed)} failed; refusing to build "
                                "a history with silent gaps")

    index: pd.DatetimeIndex | None = None
    for frame in frames.values():
        if frame is not None and not frame.empty:
            index = frame.index if index is None else index.union(frame.index)
    if index is None:
        return _empty_frame()

    out = pd.DataFrame(index=index)
    for metric, source_plan in plan.items():
        value = pd.Series(np.nan, index=index, dtype="float64")
        origin = pd.Series(settings.SRC_MISSING, index=index, dtype="object")
        for source in (source_plan.primary, *source_plan.backup):
            frame = frames.get(source)
            if frame is None or metric not in frame.columns:
                continue
            candidate = pd.to_numeric(frame[metric], errors="coerce").reindex(index)
            take = value.isna() & candidate.notna()
            value[take] = candidate[take]
            origin[take] = source
        out[metric] = value
        out[schema.source_column(metric)] = origin

    out.insert(0, "city", city.key)
    raw = out.sort_index().reset_index(names="timestamp")
    # Every raw row carries a quality flag too: True when any metric came back empty.
    raw["anomaly_flag"] = quality_flag(raw)
    return raw[schema.RAW_COLUMNS]


def fetch_city_history(city: City, start: date, end: date, strict: bool = False) -> pd.DataFrame:
    """Hourly history for one city with metric columns, per-metric provenance and a key."""
    return _assemble(city, start, end, settings.METRIC_SOURCES, strict)


def fetch_city_recent(city: City, hours: int = 48, strict: bool = False) -> pd.DataFrame:
    """Most recent ``hours`` of observations for one city, ending at the last whole hour."""
    end = date.today()
    start = end - timedelta(days=max(3, hours // 24 + 1))
    frame = _assemble(city, start, end, _recent_plan(), strict)
    if frame.empty:
        return frame

    now = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    frame = frame[frame["timestamp"] <= pd.Timestamp(now)]
    return frame.tail(hours).reset_index(drop=True)
