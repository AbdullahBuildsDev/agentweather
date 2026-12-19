"""Alert agent: apply fixed hazard rules to the forecasts.

Each forecast value is checked against ``settings.ALERT_RULES``. When several thresholds on
the same metric trigger, only the most severe (highest threshold) is kept, so one metric
yields at most one alert per city. Rules are fixed configuration; nothing is invented, and a
metric with no value is skipped.
"""

from __future__ import annotations

from agentweather.agents.state import ForecastLedger
from agentweather.config import settings


def alert_node(state: ForecastLedger) -> dict:
    strongest: dict[tuple[str, str], dict] = {}
    for city_key, forecast in state.get("forecasts", {}).items():
        metrics = forecast.get("metrics", {})
        for rule in settings.ALERT_RULES:
            reading = metrics.get(rule.metric)
            if not reading or reading.get("value") is None:
                continue
            if reading["value"] < rule.at_or_above:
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

    alerts = [{k: v for k, v in a.items() if k != "at_or_above"}
              for a in strongest.values()]
    return {"alerts": alerts}
