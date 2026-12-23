"""Compass names for wind bearings."""

from __future__ import annotations

_POINTS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
           "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


def bearing_name(degrees: float) -> str:
    """16-point compass name for a bearing in degrees."""
    return _POINTS[int((degrees % 360) / 22.5 + 0.5) % 16]
