"""Open-Meteo HTTP clients.

Three endpoints back the project: the ERA5 weather archive, the historical forecast
reanalysis (for fields the archive omits, such as UV index and precipitation
probability), and the air-quality model. Every call returns an hourly
``pandas.DataFrame`` indexed by UTC timestamp, one column per requested variable.
No API key is required.
"""

from __future__ import annotations

import time
from datetime import date, timedelta

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

_TIMEOUT = 60
_MAX_RETRIES = 5
# The free API weighs a request by variables x days, so a long history can trip its rate
# limit (HTTP 429). Long ranges are fetched a year at a time, politely paced, and a 429 is
# waited out (its Retry-After if it sends one) instead of being retried a second later.
_MAX_SPAN_DAYS = 366
_PACE_SECONDS = 1.0
_RATE_LIMIT_BASE_WAIT = 20
_RATE_LIMIT_MAX_WAIT = 120


class OpenMeteoError(RuntimeError):
    """Raised when the API cannot be reached or returns an error payload."""


def _retry_wait(error: Exception, attempt: int) -> float | None:
    """Seconds to wait before retrying after ``error``, or None when retrying cannot help."""
    response = getattr(error, "response", None)
    status = response.status_code if response is not None else None
    if status == 429:
        header = response.headers.get("Retry-After", "")
        if header.isdigit():
            return min(float(header), _RATE_LIMIT_MAX_WAIT)
        return min(_RATE_LIMIT_BASE_WAIT * 2**attempt, _RATE_LIMIT_MAX_WAIT)
    if status is not None and 400 <= status < 500:
        return None                      # a request the API rejects will be rejected again
    return float(2**attempt)             # timeouts, dropped connections, 5xx, bad JSON


def _request(url: str, params: dict) -> dict:
    """GET a JSON payload, retrying transient failures and waiting out rate limits."""
    last_error: Exception | None = None
    for attempt in range(_MAX_RETRIES):
        try:
            response = requests.get(url, params=params, timeout=_TIMEOUT)
            response.raise_for_status()
            payload = response.json()
            if payload.get("error"):
                raise OpenMeteoError(payload.get("reason", "unknown error"))
            return payload
        except (requests.RequestException, ValueError) as error:
            last_error = error
            wait = _retry_wait(error, attempt)
            if wait is None:
                break
            if attempt < _MAX_RETRIES - 1:
                time.sleep(wait)
    raise OpenMeteoError(f"request to {url} failed: {last_error}")


def _to_frame(payload: dict) -> pd.DataFrame:
    """Turn an Open-Meteo ``hourly`` block into a UTC-indexed frame."""
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        return pd.DataFrame()
    frame = pd.DataFrame(hourly)
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    return frame.set_index("time").sort_index()


def _windows(start: date, end: date, span_days: int = _MAX_SPAN_DAYS):
    """Consecutive (start, end) date windows of at most ``span_days`` days covering the range."""
    current = start
    while current <= end:
        stop = min(current + timedelta(days=span_days - 1), end)
        yield current, stop
        current = stop + timedelta(days=1)


def _fetch(url: str, latitude: float, longitude: float, start: date, end: date,
           variables: list[str]) -> pd.DataFrame:
    frames = []
    for number, (first, last) in enumerate(_windows(start, end)):
        if number:
            time.sleep(_PACE_SECONDS)
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": first.isoformat(),
            "end_date": last.isoformat(),
            "hourly": ",".join(variables),
            "timezone": "UTC",
        }
        frame = _to_frame(_request(url, params))
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames)
    return combined[~combined.index.duplicated(keep="first")].sort_index()


def fetch_archive(latitude: float, longitude: float, start: date, end: date,
                  variables: list[str]) -> pd.DataFrame:
    """Hourly ERA5 weather archive for a date range."""
    return _fetch(ARCHIVE_URL, latitude, longitude, start, end, variables)


def fetch_historical_forecast(latitude: float, longitude: float, start: date,
                              end: date, variables: list[str]) -> pd.DataFrame:
    """Hourly historical forecast reanalysis for a date range."""
    return _fetch(HISTORICAL_FORECAST_URL, latitude, longitude, start, end, variables)


def fetch_air_quality(latitude: float, longitude: float, start: date, end: date,
                      variables: list[str]) -> pd.DataFrame:
    """Hourly air-quality values for a date range."""
    return _fetch(AIR_QUALITY_URL, latitude, longitude, start, end, variables)
