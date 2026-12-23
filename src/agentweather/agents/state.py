"""Shared LangGraph state (the Forecast Ledger) passed between the agents.

One ledger flows through the graph: the forecast agent fills ``forecasts``, the alert
agent appends to ``alerts``, the report agent fills ``reports`` and the drift agent fills
``drift``. ``errors`` records any step that could not complete, so a failure is visible in
the ledger rather than silently dropped.
"""

from __future__ import annotations

from typing import TypedDict


class ForecastLedger(TypedDict, total=False):
    as_of: str                 # when the run was made (UTC ISO)
    forecasts: dict            # city_key -> inference.forecast_city() result
    alerts: list[dict]         # triggered hazard alerts across all cities
    reports: dict              # city_key -> news-style report text
    drift: dict                # city_key -> drift status per metric
    errors: list[str]          # steps that failed (fail loud, not wrong)
    logs: dict                 # newest rows of the stored agent-call / drift / failure logs


def new_ledger(as_of: str | None = None) -> ForecastLedger:
    return {
        "as_of": as_of or "",
        "forecasts": {},
        "alerts": [],
        "reports": {},
        "drift": {},
        "errors": [],
    }
