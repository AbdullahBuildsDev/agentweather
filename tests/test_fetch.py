"""Checks on data assembly, provenance and source fallback without network access."""

from datetime import date

import numpy as np
import pandas as pd

from agentweather.config import schema, settings
from agentweather.config.settings import City
from agentweather.data import fetch

_CITY = City("testville", "Testville", 0.0, 0.0)


def test_every_metric_has_a_field_and_source():
    for metric in settings.TARGET_METRICS:
        assert metric in settings.API_FIELDS
        assert metric in settings.METRIC_SOURCES


def test_field_to_metric_is_a_bijection():
    assert len(fetch._FIELD_TO_METRIC) == len(settings.API_FIELDS)


def test_every_source_has_a_fetcher():
    for plan in settings.METRIC_SOURCES.values():
        for source in (plan.primary, *plan.backup):
            assert source in fetch._FETCHERS


def test_recent_plan_never_uses_the_lagging_archive():
    plan = fetch._recent_plan()
    for source_plan in plan.values():
        assert settings.SRC_ARCHIVE not in (source_plan.primary, *source_plan.backup)
    assert plan["temperature"].primary == settings.SRC_FORECAST


def _hourly(hours: int, value: float) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=hours, freq="h", tz="UTC")
    cols = {settings.API_FIELDS[m]: value for m in settings.TARGET_METRICS}
    return pd.DataFrame(cols, index=idx)


def test_provenance_records_the_source_that_supplied_each_value(monkeypatch):
    def fake(source):
        return lambda lat, lon, start, end, fields: _hourly(5, 1.0)[fields]

    monkeypatch.setattr(fetch, "_FETCHERS",
                        {s: fake(s) for s in fetch._FETCHERS})
    frame = fetch.fetch_city_history(_CITY, date(2024, 1, 1), date(2024, 1, 2))

    assert frame[schema.source_column("temperature")].iloc[0] == settings.SRC_ARCHIVE
    assert frame[schema.source_column("aqi")].iloc[0] == settings.SRC_AIR_QUALITY
    assert frame[schema.source_column("uv_index")].iloc[0] == settings.SRC_FORECAST


def test_backup_is_used_and_recorded_when_primary_is_empty(monkeypatch):
    def fetcher(lat, lon, start, end, fields):
        frame = _hourly(5, 2.0)[fields]
        if "temperature_2m" in frame.columns:   # primary archive returns no temperature
            frame["temperature_2m"] = np.nan
        return frame

    def forecast(lat, lon, start, end, fields):
        return _hourly(5, 9.0)[fields]

    monkeypatch.setattr(fetch, "_FETCHERS", {
        settings.SRC_ARCHIVE: fetcher,
        settings.SRC_FORECAST: forecast,
        settings.SRC_AIR_QUALITY: fetcher,
    })
    frame = fetch.fetch_city_history(_CITY, date(2024, 1, 1), date(2024, 1, 2))

    assert frame["temperature"].iloc[0] == 9.0
    assert frame[schema.source_column("temperature")].iloc[0] == settings.SRC_FORECAST


def test_a_failing_source_isolates_to_missing_not_a_crash(monkeypatch):
    def air_quality_down(lat, lon, start, end, fields):
        raise fetch.open_meteo.OpenMeteoError("air quality offline")

    def ok(lat, lon, start, end, fields):
        return _hourly(5, 3.0)[fields]

    monkeypatch.setattr(fetch, "_FETCHERS", {
        settings.SRC_ARCHIVE: ok,
        settings.SRC_FORECAST: ok,
        settings.SRC_AIR_QUALITY: air_quality_down,
    })
    frame = fetch.fetch_city_history(_CITY, date(2024, 1, 1), date(2024, 1, 2))

    assert frame["aqi"].isna().all()
    assert (frame[schema.source_column("aqi")] == settings.SRC_MISSING).all()
    assert frame["temperature"].notna().all()


def test_recent_drops_future_hours(monkeypatch):
    future = pd.Timestamp.now(tz="UTC").floor("h") + pd.Timedelta(hours=6)
    idx = pd.date_range(future - pd.Timedelta(hours=11), periods=12, freq="h")

    def ahead(lat, lon, start, end, fields):
        return pd.DataFrame({f: 1.0 for f in fields}, index=idx)

    monkeypatch.setattr(fetch, "_FETCHERS", {s: ahead for s in fetch._FETCHERS})
    frame = fetch.fetch_city_recent(_CITY, hours=48)

    now = pd.Timestamp.now(tz="UTC").floor("h")
    assert (frame["timestamp"] <= now).all()


def test_raw_rows_carry_an_anomaly_flag_that_marks_empty_values(monkeypatch):
    def air_quality_down(lat, lon, start, end, fields):
        raise fetch.open_meteo.OpenMeteoError("air quality offline")

    def ok(lat, lon, start, end, fields):
        return _hourly(5, 3.0)[fields]

    monkeypatch.setattr(fetch, "_FETCHERS", {
        settings.SRC_ARCHIVE: ok, settings.SRC_FORECAST: ok,
        settings.SRC_AIR_QUALITY: air_quality_down})
    flagged = fetch.fetch_city_history(_CITY, date(2024, 1, 1), date(2024, 1, 2))
    assert list(flagged.columns) == schema.RAW_COLUMNS
    assert flagged["anomaly_flag"].all()          # AQI is missing on every row

    monkeypatch.setattr(fetch, "_FETCHERS", {s: ok for s in fetch._FETCHERS})
    clean = fetch.fetch_city_history(_CITY, date(2024, 1, 1), date(2024, 1, 2))
    assert not clean["anomaly_flag"].any()
