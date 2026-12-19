"""Alert agent: apply fixed hazard rules to the forecasts.

Each forecast value is checked against ``settings.ALERT_RULES``. When several thresholds on
the same metric trigger, only the most severe (highest threshold) is kept, so one metric
yields at most one alert per city. Rules are fixed configuration; nothing is invented, and a
metric with no value is skipped.
"""

from __future__ import annotations

import math

from agentweather.agents.state import ForecastLedger
from agentweather.config import settings


def alert_node(state: ForecastLedger) -> dict:
    try:
        return {"alerts": _alerts(state)}
    except Exception as exc:  # noqa: BLE001 - never let alerting abort the graph
        errors = list(state.get("errors", []))
        errors.append(f"alert: {exc}")
        return {"alerts": [], "errors": errors}


def _alerts(state: ForecastLedger) -> list[dict]:
    strongest: dict[tuple[str, str], dict] = {}
    for city_key, forecast in state.get("forecasts", {}).items():
        metrics = forecast.get("metrics", {})
        for rule in settings.ALERT_RULES:
            reading = metrics.get(rule.metric)
            if not reading:
                continue
            value = reading.get("value")
            # A missing or non-finite value must never fire a rule: ``nan < x`` is False,
            # so without this guard a NaN would skip the "below threshold" check and alert.
            if value is None or not math.isfinite(value):
                continue
            if value < rule.at_or_above:
                continue
            key = (city_key, rule.metric)
            if key in strongest and strongest[key]["at_or_above"] >= rule.at_or_above:
                continue
            strongest[key] = {
                "city": city_key,
                "metric": rule.metric,
                "value": round(reading["value"], 2),
                "severity": rule.severity,
                "audience": rule.audience,
                "message": rule.message,
                "low_skill": reading.get("low_skill", False),
                "at_or_above": rule.at_or_above,
            }

    return [{k: v for k, v in a.items() if k != "at_or_above"}
            for a in strongest.values()]
