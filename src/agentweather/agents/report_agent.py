"""Weather report agent: a short news-style summary per city from forecasts and alerts.

The LLM is given the actual forecast numbers and asked only to phrase them; it is never
asked to invent values. If the LLM is unavailable, a deterministic template builds the same
report from the same numbers, so a report is always produced and always factual.
"""

from __future__ import annotations

from agentweather.agents import llm
from agentweather.agents.state import ForecastLedger
from agentweather.config import settings

_UNITS = {
    "temperature": "°C",
    "precipitation": " mm",
    "precipitation_probability": "%",
    "humidity": "%",
    "uv_index": "",
    "wind_speed": " km/h",
    "wind_direction": "°",
    "aqi": " US AQI",
}

_SYSTEM = (
    "You are a concise weather desk writer. Using ONLY the numbers given, write a short "
    "news-style forecast (2-4 sentences). Do not invent or change any number, and do not "
    "add metrics that are not listed. Mention any alerts plainly."
)


def _expected_numbers(forecast: dict) -> list[str]:
    """The forecast values as they are shown to the LLM, for checking its output."""
    nums = []
    for reading in forecast.get("metrics", {}).values():
        value = reading.get("value")
        if value is not None:
            nums.append(f"{round(value, 1)}")
    return nums


def _facts(city_name: str, forecast: dict, alerts: list[dict]) -> str:
    lines = [f"City: {city_name}",
             (f"Forecast made at {forecast.get('as_of', '?')} "
              f"for {forecast.get('horizon_hours', 24)} hours ahead.")]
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
            lines.append(f"- [{a['severity']}] {a['message']} ({a['audience']})")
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


def report_node(state: ForecastLedger) -> dict:
    reports: dict[str, str] = {}
    errors = list(state.get("errors", []))
    all_alerts = state.get("alerts", [])
    for city_key, forecast in state.get("forecasts", {}).items():
        city_name = settings.CITIES[city_key].name if city_key in settings.CITIES else city_key
        alerts = [a for a in all_alerts if a.get("city") == city_key]
        try:
            facts = _facts(city_name, forecast, alerts)
            text = llm.complete(facts, system=_SYSTEM)
            if text is None:
                errors.append(f"report: LLM unavailable for {city_key}; used template")
                text = _template(city_name, forecast, alerts)
            elif any(n not in text for n in _expected_numbers(forecast)):
                # The LLM dropped or altered a number: never ship an unfaithful report.
                errors.append(f"report: LLM output did not match the numbers for "
                              f"{city_key}; used template")
                text = _template(city_name, forecast, alerts)
        except Exception as exc:  # noqa: BLE001 - a report must never abort the graph
            errors.append(f"report: {city_key} failed ({exc})")
            text = _template(city_name, forecast, alerts)
        reports[city_key] = text
    return {"reports": reports, "errors": errors}
