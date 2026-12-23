"""Weather report agent: a short news-style summary per city from forecasts and alerts.

The LLM is given the actual forecast numbers and asked only to phrase them; it is never
asked to invent values. If the LLM is unavailable, a deterministic template builds the same
report from the same numbers, so a report is always produced and always factual.
"""

from __future__ import annotations

import os
import re
from datetime import UTC, datetime

from agentweather.agents import llm
from agentweather.agents.state import ForecastLedger
from agentweather.config import settings
from agentweather.dashboard import snapshot

_UNITS = settings.METRIC_UNITS

_SYSTEM = (
    "You are a concise weather desk writer. Using ONLY the numbers given, write a short "
    "news-style forecast (2-4 sentences). Do not invent or change any number, and do not "
    "add metrics that are not listed. Mention any alerts plainly."
)


# A number token: digits with an optional decimal part, and a minus sign only when it is not
# glued to a preceding word or digit (so "5-10" reads as 5 and 10, not 5 and -10).
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
_EPSILON = 1e-9


def _numbers(text: str) -> list[float]:
    return [float(token) for token in _NUMBER.findall(text)]


def _shown(value: float) -> float:
    """The value as the LLM is shown it (one decimal)."""
    return round(value, 1)


# A report must state these when they are available. Other values may be left out: a report
# that omits the wind bearing is thin, not wrong, and rejecting it only wastes the call.
HEADLINE_METRICS = ("aqi", "temperature")


def _all_numbers(forecast: dict) -> list[float]:
    """Every available forecast value, as shown to the LLM."""
    return [_shown(r["value"]) for r in forecast.get("metrics", {}).values()
            if r.get("value") is not None]


def _required_numbers(forecast: dict) -> list[float]:
    """The headline values, which the report has to contain."""
    metrics = forecast.get("metrics", {})
    return [_shown(metrics[m]["value"]) for m in HEADLINE_METRICS
            if metrics.get(m, {}).get("value") is not None]


def _allowed_numbers(forecast: dict, alerts: list[dict]) -> list[float]:
    """Numbers a faithful report may contain: the forecast values and the few figures
    that were part of the facts (horizon, data age, a wind bearing in an alert)."""
    allowed = _all_numbers(forecast)
    allowed.append(float(forecast.get("horizon_hours", 24)))
    if forecast.get("stale") and forecast.get("data_age_hours") is not None:
        allowed.append(float(forecast["data_age_hours"]))
    for alert in alerts:
        allowed.extend(_numbers(str(alert.get("detail", ""))))
    return allowed


def unfaithful_reason(text: str, forecast: dict, alerts: list[dict]) -> str | None:
    """Why ``text`` is not a faithful rendering of the facts, or None if it is.

    Numbers are compared exactly, not as substrings: the headline values must appear, and a
    number that was not in the facts (a different value, an extra claim, a range) is rejected.
    Leaving a minor value out is allowed; stating a wrong or invented one is not.
    """
    found = _numbers(text)
    allowed = _allowed_numbers(forecast, alerts)
    unexpected = [n for n in found if not any(abs(n - a) < _EPSILON for a in allowed)]
    if unexpected:
        return f"unexpected number {unexpected[0]:g}"
    missing = [r for r in _required_numbers(forecast)
               if not any(abs(n - r) < _EPSILON for n in found)]
    if missing:
        return f"missing value {missing[0]:g}"
    return None


def _facts(city_name: str, forecast: dict, alerts: list[dict]) -> str:
    lines = [f"City: {city_name}",
             f"Forecast for {forecast.get('horizon_hours', 24)} hours ahead."]
    if forecast.get("stale"):
        lines.append(f"NOTE: the data is {forecast.get('data_age_hours')}h old (stale); "
                     "say so.")
    for metric, reading in forecast.get("metrics", {}).items():
        value = reading.get("value")
        if value is None:
            lines.append(f"- {metric}: unavailable")
            continue
        weak = " (low-skill, treat as rough)" if reading.get("low_skill") else ""
        via = " (carried forward, no model)" if reading.get("model") == "baseline" else ""
        lines.append(f"- {metric}: {round(value, 1)}{_UNITS.get(metric, '')}{via}{weak}")
    if alerts:
        lines.append("Alerts:")
        for a in alerts:
            detail = f" ({a['detail']})" if a.get("detail") else ""
            lines.append(f"- [{a['severity']}] {a['message']}{detail} ({a['audience']})")
    return "\n".join(lines)


def _template(city_name: str, forecast: dict, alerts: list[dict]) -> str:
    metrics = forecast.get("metrics", {})

    def show(metric: str) -> str:
        reading = metrics.get(metric, {})
        value = reading.get("value")
        if value is None:
            return "unavailable"
        return f"{round(value, 1)}{_UNITS.get(metric, '')}"

    parts = [
        (f"{city_name}, in about 24 hours: temperature around {show('temperature')} "
         f"with {show('humidity')} humidity and air quality near {show('aqi')}."),
        (f"Precipitation chance {show('precipitation_probability')} "
         f"(around {show('precipitation')}); winds {show('wind_speed')}; "
         f"UV index {show('uv_index')}."),
    ]
    if alerts:
        parts.append("Alerts: " + "; ".join(a["message"] for a in alerts))
    else:
        parts.append("No weather alerts in effect.")

    baseline_served = [m for m, r in metrics.items()
                       if r.get("value") is not None and r.get("model") == "baseline"]
    weak = [m for m, r in metrics.items()
            if r.get("value") is not None and r.get("low_skill")]
    notes = []
    if forecast.get("stale"):
        notes.append(f"based on data {forecast.get('data_age_hours')}h old (stale)")
    if baseline_served:
        notes.append("carried forward from the latest reading (no model): "
                     + ", ".join(baseline_served))
    if weak:
        notes.append("low-confidence: " + ", ".join(weak))
    if notes:
        parts.append("Note: " + "; ".join(notes) + ".")
    return " ".join(parts)


def _alert_keys(alerts: list[dict]) -> list[str]:
    return sorted({f"{a.get('metric')}:{a.get('severity')}" for a in alerts})


def _previous() -> dict:
    """The last published snapshot, when ``REPORT_STATE`` names one (the hourly workflow)."""
    source = os.getenv("REPORT_STATE")
    return (snapshot.load_snapshot(source) if source else None) or {}


def _reusable(prior: dict, city_key: str, keys: list[str]) -> bool:
    """True while the earlier report is under a day old and covers every current alert."""
    text = (prior.get("reports") or {}).get(city_key)
    meta = (prior.get("report_meta") or {}).get(city_key) or {}
    try:
        written = datetime.fromisoformat(meta["written_at"])
    except (KeyError, TypeError, ValueError):
        return False
    age_hours = (datetime.now(UTC) - written).total_seconds() / 3600
    # A template stands in for an LLM that failed; try the LLM again on the next run.
    return bool(text) and meta.get("source") == "llm" and 0 <= age_hours < settings.REPORT_REFRESH_HOURS \
        and set(keys) <= set(meta.get("alert_keys", []))


def report_node(state: ForecastLedger) -> dict:
    """One report per city, written daily or when a new alert appears, otherwise reused."""
    reports: dict[str, str] = {}
    meta: dict[str, dict] = {}
    errors = list(state.get("errors", []))
    all_alerts = state.get("alerts", [])
    prior = _previous()
    for city_key, forecast in state.get("forecasts", {}).items():
        city_name = settings.CITIES[city_key].name if city_key in settings.CITIES else city_key
        alerts = [a for a in all_alerts if a.get("city") == city_key]
        keys = _alert_keys(alerts)
        if _reusable(prior, city_key, keys):
            reports[city_key] = prior["reports"][city_key]
            meta[city_key] = prior["report_meta"][city_key]
            continue
        source = "llm"
        try:
            facts = _facts(city_name, forecast, alerts)
            text = llm.complete(facts, system=_SYSTEM, city=city_key)
            if text is None:
                errors.append(f"report: LLM unavailable for {city_key}; used template")
                text, source = _template(city_name, forecast, alerts), "template"
            elif (reason := unfaithful_reason(text, forecast, alerts)) is not None:
                # The LLM changed, dropped or added a number: never ship an unfaithful report.
                errors.append(f"report: LLM output rejected for {city_key} ({reason}); "
                              "used template")
                text, source = _template(city_name, forecast, alerts), "template"
        except Exception as exc:  # noqa: BLE001 - a report must never abort the graph
            errors.append(f"report: {city_key} failed ({exc})")
            text, source = _template(city_name, forecast, alerts), "template"
        reports[city_key] = text
        meta[city_key] = {"written_at": datetime.now(UTC).isoformat(),
                          "as_of": forecast.get("as_of"), "alert_keys": keys,
                          "source": source}
    return {"reports": reports, "report_meta": meta, "errors": errors}
