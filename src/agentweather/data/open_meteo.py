"""Open-Meteo HTTP clients.

Three endpoints back the project: the ERA5 weather archive, the historical forecast
reanalysis (for fields the archive omits, such as UV index and precipitation
probability), and the air-quality model. Every call returns an hourly
``pandas.DataFrame`` indexed by UTC timestamp, one column per requested variable.
No API key is required.
"""

from __future__ import annotations

import time
from datetime import date

import pandas as pd
import requests

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"

_TIMEOUT = 30
_MAX_RETRIES = 3


class OpenMeteoError(RuntimeError):
    """Raised when the API cannot be reached or returns an error payload."""


def _request(url: str, params: dict) -> dict:
    """GET a JSON payload, retrying transient failures with a short backoff."""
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
            if attempt < _MAX_RETRIES - 1:
                time.sleep(2**attempt)
    raise OpenMeteoError(f"request to {url} failed: {last_error}")


def _to_frame(payload: dict) -> pd.DataFrame:
    """Turn an Open-Meteo ``hourly`` block into a UTC-indexed frame."""
    hourly = payload.get("hourly")
    if not hourly or "time" not in hourly:
        return pd.DataFrame()
    frame = pd.DataFrame(hourly)
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    return frame.set_index("time").sort_index()


def _fetch(url: str, latitude: float, longitude: float, start: date, end: date,
           variables: list[str]) -> pd.DataFrame:
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(variables),
        "timezone": "UTC",
    }
    return _to_frame(_request(url, params))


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
