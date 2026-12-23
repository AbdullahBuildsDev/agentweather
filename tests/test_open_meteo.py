"""Rate-limit handling, chunked ranges and strict backfills for the Open-Meteo client."""

import itertools
from datetime import date

import pandas as pd
import pytest
import requests

from agentweather.config import settings
from agentweather.data import fetch, open_meteo
from agentweather.pipelines import backfill, bootstrap


class _Response:
    def __init__(self, status=200, payload=None, headers=None):
        self.status_code = status
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code} error", response=self)

    def json(self):
        return self._payload


def _hourly(start="2024-01-01", hours=3):
    times = pd.date_range(start, periods=hours, freq="h").strftime("%Y-%m-%dT%H:%M").tolist()
    return {"hourly": {"time": times, "temperature_2m": [1.0] * hours}}


@pytest.fixture
def waits(monkeypatch):
    recorded = []
    monkeypatch.setattr(open_meteo.time, "sleep", recorded.append)
    return recorded


def _script(monkeypatch, responses):
    queue = list(responses)
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(open_meteo.requests, "get", fake_get)
    return calls


def test_a_rate_limit_is_waited_out_using_retry_after(monkeypatch, waits):
    _script(monkeypatch, [_Response(429, headers={"Retry-After": "7"}),
                          _Response(200, _hourly())])
    assert open_meteo._request("u", {})["hourly"]["time"]
    assert waits == [7.0]


def test_a_rate_limit_without_retry_after_backs_off_for_tens_of_seconds(monkeypatch, waits):
    _script(monkeypatch, [_Response(429), _Response(429), _Response(200, _hourly())])
    open_meteo._request("u", {})
    assert waits == [20.0, 40.0]


def test_transient_errors_retry_but_a_rejected_request_does_not(monkeypatch, waits):
    calls = _script(monkeypatch, [requests.ReadTimeout("slow"), _Response(503),
                                  _Response(200, _hourly())])
    open_meteo._request("u", {})
    assert waits == [1.0, 2.0] and len(calls) == 3

    waits.clear()
    calls = _script(monkeypatch, [_Response(400, {"reason": "bad"})])
    with pytest.raises(open_meteo.OpenMeteoError):
        open_meteo._request("u", {})
    assert len(calls) == 1 and waits == []          # retrying a 400 cannot help


def test_the_request_gives_up_after_the_retry_budget(monkeypatch, waits):
    calls = _script(monkeypatch, [_Response(429)] * open_meteo._MAX_RETRIES)
    with pytest.raises(open_meteo.OpenMeteoError):
        open_meteo._request("u", {})
    assert len(calls) == open_meteo._MAX_RETRIES
    assert len(waits) == open_meteo._MAX_RETRIES - 1


def test_long_ranges_are_split_into_contiguous_windows_of_at_most_a_year():
    start, end = date(2023, 12, 14), date(2026, 12, 18)
    windows = list(open_meteo._windows(start, end))
    assert windows[0][0] == start and windows[-1][1] == end
    assert all((b - a).days + 1 <= open_meteo._MAX_SPAN_DAYS for a, b in windows)
    assert all((nxt[0] - cur[1]).days == 1 for cur, nxt in itertools.pairwise(windows))
    assert list(open_meteo._windows(date(2026, 1, 1), date(2026, 1, 1))) == [
        (date(2026, 1, 1), date(2026, 1, 1))]


def test_a_long_fetch_makes_one_paced_request_per_window_and_joins_them(monkeypatch, waits):
    calls = _script(monkeypatch, [_Response(200, _hourly("2024-01-01", 5)),
                                  _Response(200, _hourly("2024-01-01T04:00", 5)),    # overlaps
                                  _Response(200, _hourly("2025-01-01", 2))])
    frame = open_meteo._fetch("u", 0.0, 0.0, date(2024, 1, 1), date(2026, 6, 1), ["temperature_2m"])
    assert len(calls) == 3
    assert waits == [open_meteo._PACE_SECONDS] * 2
    assert frame.index.is_unique and frame.index.is_monotonic_increasing
    assert len(frame) == 5 + 4 + 2                  # the one overlapping hour appears once


def test_one_failed_window_fails_the_whole_fetch(monkeypatch, waits):
    _script(monkeypatch, [_Response(200, _hourly()), _Response(400)])
    with pytest.raises(open_meteo.OpenMeteoError):
        open_meteo._fetch("u", 0.0, 0.0, date(2024, 1, 1), date(2025, 12, 1), ["temperature_2m"])


# --- strict backfills -------------------------------------------------------------

def _patch_sources(monkeypatch, down=()):
    def ok(lat, lon, start, end, fields):
        idx = pd.date_range("2024-01-01", periods=4, freq="h", tz="UTC")
        return pd.DataFrame({f: 1.0 for f in fields}, index=idx)

    def broken(lat, lon, start, end, fields):
        raise open_meteo.OpenMeteoError("rate limited")

    monkeypatch.setattr(fetch, "_FETCHERS", {
        s: (broken if s in down else ok) for s in
        (settings.SRC_ARCHIVE, settings.SRC_FORECAST, settings.SRC_AIR_QUALITY)})


_CITY = settings.CITIES["lahore"]


def test_a_strict_history_refuses_a_failed_source_but_a_tolerant_one_keeps_going(monkeypatch):
    _patch_sources(monkeypatch, down=(settings.SRC_FORECAST,))
    with pytest.raises(fetch.SourceUnavailable, match="lahore.*openmeteo_forecast"):
        fetch.fetch_city_history(_CITY, date(2024, 1, 1), date(2024, 1, 2), strict=True)
    frame = fetch.fetch_city_history(_CITY, date(2024, 1, 1), date(2024, 1, 2))
    assert frame["uv_index"].isna().all() and frame["temperature"].notna().all()


def test_the_backfill_is_strict_so_a_failed_source_cannot_seed_gaps(monkeypatch, tmp_path):
    _patch_sources(monkeypatch, down=(settings.SRC_FORECAST,))
    monkeypatch.setattr(fetch.open_meteo, "time", type("T", (), {"sleep": staticmethod(lambda s: None)}))
    with pytest.raises(fetch.SourceUnavailable):
        backfill.run_backfill(years=1, out_dir=tmp_path)
    assert list(tmp_path.glob("*.parquet")) == []      # nothing was written


# --- the bootstrap's own quality gate -----------------------------------------------

def _raw(missing=None):
    idx = pd.date_range("2024-01-01", periods=200, freq="h", tz="UTC")
    frames = []
    for city in ("islamabad", "lahore"):
        data = {"city": city, "timestamp": idx, **dict.fromkeys(settings.TARGET_METRICS, 1.0)}
        frame = pd.DataFrame(data)
        for (c, metric), share in (missing or {}).items():
            if c == city:
                frame.loc[: int(share * len(frame)) - 1, metric] = float("nan")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def test_the_bootstrap_refuses_a_history_with_a_mostly_empty_metric():
    bootstrap.check_quality(_raw())                                         # complete: fine
    bootstrap.check_quality(_raw({("lahore", "precipitation_probability"): 0.12}))   # known gap
    with pytest.raises(RuntimeError, match="lahore/uv_index is 100% empty"):
        bootstrap.check_quality(_raw({("lahore", "uv_index"): 1.0}))
    with pytest.raises(RuntimeError, match="islamabad/aqi"):
        bootstrap.check_quality(_raw({("islamabad", "aqi"): 0.5}))
