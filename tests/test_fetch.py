"""Checks on the data-assembly wiring that do not require network access."""

from agentweather.config import settings
from agentweather.data import fetch


def test_every_metric_has_a_field_and_source():
    for metric in settings.TARGET_METRICS:
        assert metric in settings.API_FIELDS
        assert metric in settings.METRIC_SOURCES


def test_field_to_metric_is_a_bijection():
    assert len(fetch._FIELD_TO_METRIC) == len(settings.API_FIELDS)


def test_every_primary_source_has_a_fetcher():
    for plan in settings.METRIC_SOURCES.values():
        assert plan.primary in fetch._FETCHERS


def test_fields_grouped_under_their_primary_source():
    grouped = fetch._fields_by_source()
    flat = [field for fields in grouped.values() for field in fields]
    assert sorted(flat) == sorted(settings.API_FIELDS.values())


def test_recent_fetch_routes_archive_metrics_to_forecast():
    grouped = fetch._recent_fields_by_source()
    flat = [field for fields in grouped.values() for field in fields]
    assert sorted(flat) == sorted(settings.API_FIELDS.values())
    # the archive lags, so no recent field is requested from it
    assert settings.SRC_ARCHIVE not in grouped
    assert settings.API_FIELDS["temperature"] in grouped[settings.SRC_FORECAST]
