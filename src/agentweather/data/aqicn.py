"""AQICN (WAQI) client — optional secondary AQI source, not currently wired in.

AQI is sourced from Open-Meteo's air-quality model (see ``config.settings.METRIC_SOURCES``).
AQICN was evaluated as a backup but left unwired: its readings can lag, and surfacing a
stale value as current conflicts with the no-wrong-data policy. When Open-Meteo AQI is
unavailable the value is left empty and flagged instead. This module is a placeholder for a
future, freshness-checked AQICN fallback.
"""
