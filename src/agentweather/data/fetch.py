"""Assemble one hourly record per timestamp for a city.

Each metric is pulled from its pinned primary source (see ``METRIC_SOURCES``),
then the three source frames are merged on the UTC timestamp into a single table
with the project's metric names.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd

from agentweather.config import settings
from agentweather.config.settings import City
from agentweather.data import open_meteo

_FIELD_TO_METRIC = {field: metric for metric, field in settings.API_FIELDS.items()}

_FETCHERS = {
    settings.SRC_ARCHIVE: open_meteo.fetch_archive,
    settings.SRC_FORECAST: open_meteo.fetch_historical_forecast,
    settings.SRC_AIR_QUALITY: open_meteo.fetch_air_quality,
}


def _fields_by_source() -> dict[str, list[str]]:
    """Group each metric's API field under its primary source."""
    grouped: dict[str, list[str]] = {}
    for metric, plan in settings.METRIC_SOURCES.items():
        grouped.setdefault(plan.primary, []).append(settings.API_FIELDS[metric])
    return grouped


# The archive (ERA5) publishes with a multi-day lag, so recent hours are taken from the
# forecast source instead. This is a documented recent-data source, not a silent swap.
_RECENT_SOURCE = {
    settings.SRC_ARCHIVE: settings.SRC_FORECAST,
    settings.SRC_FORECAST: settings.SRC_FORECAST,
    settings.SRC_AIR_QUALITY: settings.SRC_AIR_QUALITY,
}


def _recent_fields_by_source() -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {}
    for metric, plan in settings.METRIC_SOURCES.items():
        source = _RECENT_SOURCE[plan.primary]
        grouped.setdefault(source, []).append(settings.API_FIELDS[metric])
    return grouped


def fetch_city_recent(city: City, hours: int = 48) -> pd.DataFrame:
    """Most recent ``hours`` of hourly observations for one city, for live ingestion."""
    end = date.today()
    start = end - timedelta(days=max(3, hours // 24 + 1))

    merged: pd.DataFrame | None = None
    for source, fields in _recent_fields_by_source().items():
        frame = _FETCHERS[source](city.latitude, city.longitude, start, end, fields)
        frame = frame.rename(columns=_FIELD_TO_METRIC)
        merged = frame if merged is None else merged.join(frame, how="outer")

    if merged is None or merged.empty:
        return pd.DataFrame(columns=["timestamp", "city", *settings.TARGET_METRICS])

    merged = merged.sort_index().tail(hours)
    merged.insert(0, "city", city.key)
    return merged.reset_index(names="timestamp")


def fetch_city_history(city: City, start: date, end: date) -> pd.DataFrame:
    """Hourly history for one city with metric columns, a ``city`` key and timestamp.

    Columns are named by metric (e.g. ``aqi``, ``temperature``). Values keep the API's
    native hourly resolution; gaps and provenance flags are handled downstream.
    """
    merged: pd.DataFrame | None = None
    for source, fields in _fields_by_source().items():
        frame = _FETCHERS[source](city.latitude, city.longitude, start, end, fields)
        frame = frame.rename(columns=_FIELD_TO_METRIC)
        merged = frame if merged is None else merged.join(frame, how="outer")

    if merged is None or merged.empty:
        return pd.DataFrame(columns=["timestamp", "city", *settings.TARGET_METRICS])

    merged = merged.sort_index()
    merged.insert(0, "city", city.key)
    return merged.reset_index(names="timestamp")
