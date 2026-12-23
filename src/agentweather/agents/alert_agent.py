"""Alert agent: apply fixed hazard rules to the forecasts.

Each forecast value is checked against ``settings.ALERT_RULES``. A hazard can have rules for
several audiences (public, sensitive groups, outdoor workers), and each audience gets its own
alert. Within one audience, when several thresholds on the same metric trigger, only the most
severe is kept. Rules are fixed configuration; nothing is invented.

A missing value is skipped silently. A value that is present but unusable (not a finite
number) is skipped for that metric only and recorded in ``errors``, so one bad reading never
drops the alerts for the other metrics.
"""

from __future__ import annotations

import math
from numbers import Real

from agentweather.agents.state import ForecastLedger
from agentweather.config import settings
from agentweather.config.settings import AlertRule
from agentweather.utils.compass import bearing_name


def alert_node(state: ForecastLedger) -> dict:
    errors = list(state.get("errors", []))
    try:
        alerts, issues = _alerts(state)
    except Exception as exc:  # noqa: BLE001 - never let alerting abort the graph
        errors.append(f"alert: {exc}")
        return {"alerts": [], "errors": errors}
    return {"alerts": alerts, "errors": errors + issues}


def _usable(value: object) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _crossed(rule: AlertRule, value: float) -> bool:
    return value >= rule.threshold if rule.direction == "above" else value <= rule.threshold


def _strength(rule: AlertRule) -> tuple[int, float]:
    """Order rules by severity, then by how extreme the threshold is."""
    extreme = rule.threshold if rule.direction == "above" else -rule.threshold
    return settings.SEVERITY_RANK[rule.severity], extreme


def _wind_detail(metrics: dict) -> str | None:
    direction = (metrics.get("wind_direction") or {}).get("value")
    if not _usable(direction):
        return None
    return f"from {bearing_name(direction)} ({round(direction)}°)"


def _alerts(state: ForecastLedger) -> tuple[list[dict], list[str]]:
    strongest: dict[tuple[str, str, str], tuple[tuple[int, float], dict]] = {}
    issues: list[str] = []
    for city_key, forecast in state.get("forecasts", {}).items():
        metrics = forecast.get("metrics", {})
        reported: set[str] = set()
        for rule in settings.ALERT_RULES:
            reading = metrics.get(rule.metric)
            value = reading.get("value") if reading else None
            if value is None:
                continue
            if not _usable(value):
                if rule.metric not in reported:
                    reported.add(rule.metric)
                    issues.append(f"alert: unusable {rule.metric} value for {city_key} "
                                  f"({value!r}); skipped")
                continue
            if not _crossed(rule, value):
                continue

            key = (city_key, rule.metric, rule.audience)
            rank = _strength(rule)
            if key in strongest and strongest[key][0] >= rank:
                continue
            alert = {
                "city": city_key,
                "metric": rule.metric,
                "value": round(value, 2),
                "severity": rule.severity,
                "audience": rule.audience,
                "message": rule.message,
                "low_skill": reading.get("low_skill", False),
            }
            if rule.metric == "wind_speed" and (detail := _wind_detail(metrics)):
                alert["detail"] = detail
            strongest[key] = (rank, alert)

    return [alert for _, alert in strongest.values()], issues
