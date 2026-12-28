"""Wire the four agents into one LangGraph over a shared Forecast Ledger.

The flow is linear - forecast, then alert, then report, then drift - so each step sees the
previous steps' results in one shared state and there are no concurrent writes to reconcile.
``run`` builds the graph, invokes it on a fresh ledger and returns the final state.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from langgraph.graph import END, START, StateGraph

from agentweather.agents import persist
from agentweather.agents.alert_agent import alert_node
from agentweather.agents.drift_agent import drift_node
from agentweather.agents.forecast_agent import forecast_node
from agentweather.agents.report_agent import report_node
from agentweather.agents.state import ForecastLedger, new_ledger
from agentweather.config import settings
from agentweather.dashboard import snapshot
from agentweather.monitoring import activity, notify
from agentweather.monitoring import logging as run_log
from agentweather.store import cloud_status, model_store
from agentweather.store.feature_store import FeatureStore, batch_mode


def build_graph():
    graph = StateGraph(ForecastLedger)
    graph.add_node("forecast", forecast_node)
    graph.add_node("alert", alert_node)
    graph.add_node("report", report_node)
    graph.add_node("drift", drift_node)

    graph.add_edge(START, "forecast")
    graph.add_edge("forecast", "alert")
    graph.add_edge("alert", "report")
    graph.add_edge("report", "drift")
    graph.add_edge("drift", END)
    return graph.compile()


def run(as_of: str | None = None) -> ForecastLedger:
    """Run the full agent graph once and return the final ledger."""
    return build_graph().invoke(new_ledger(as_of))


def main() -> None:
    # Restore the champion bundle first: a fresh runner has no local artifacts, so without
    # this every metric would silently fall back to the baseline.
    print(f"champion restore: {model_store.load()}")
    ledger = run()
    print(f"Forecast as of {ledger.get('as_of') or 'latest'}")
    for city_key, report in ledger.get("reports", {}).items():
        print(f"\n== {city_key} ==\n{report}")
    alerts = ledger.get("alerts", [])
    errors = ledger.get("errors", [])
    print(f"\n{len(alerts)} alert(s); {len(errors)} error(s).")
    for err in errors:
        print(f"  ! {err}")

    # Tell the team: a workflow warning shows on the run page and in its notifications.
    if ledger.get("drift_notice"):
        print(f"::warning title=Drift detected::{ledger['drift_notice']}")
    if notify.enabled():
        print(f"team issue: {notify.sync_issue(ledger.get('drift_notice', ''))}")

    # Persist the run's logs before anything can end the run: a run that produced no forecast
    # is exactly the one whose failures must be kept.
    store = FeatureStore()
    run_log.record_ledger_errors(errors)
    written = run_log.flush(store)
    if written:
        print("logged: " + ", ".join(f"{n} {name} row(s)" for name, n in written.items()))
    ledger["logs"] = run_log.recent_logs(store)

    # Fail loud: a run that produced no forecast at all is a failure, not a quiet success.
    if not ledger.get("forecasts"):
        sys.exit(1)

    rows = persist.persist(ledger, store)
    print(f"persisted {rows} forecast row(s) to '{settings.FG_FORECASTS}'")
    publish_snapshot(ledger, store)


def _sync_status() -> dict:
    """The periodic Hopsworks sync's last status, from the file the workflow fetched."""
    path = os.getenv("HOPSWORKS_SYNC_STATUS")
    return cloud_status.read(Path(path)) if path else {}


def publish_snapshot(ledger: dict, store: FeatureStore) -> None:
    """Write the dashboard snapshot to ``SNAPSHOT_OUT`` when that is set (the hourly workflow).

    A snapshot problem never fails the run: the forecasts are already stored.
    """
    target = os.getenv("SNAPSHOT_OUT")
    if not target:
        return
    extras = {
        "history": lambda: snapshot.history_rows(store.read(settings.FG_FORECASTS),
                                                 persist.forecast_rows(ledger)),
        "observed": lambda: snapshot.observed_rows(store.read(settings.FG_RAW)),
        "cloud_status": lambda: {} if batch_mode() else cloud_status.read(),
        "hopsworks_sync": _sync_status,
        "hf_status": lambda: cloud_status.read(cloud_status.hf_status_path()),
        "activity": lambda: activity.summarize(
            run_log.read_log(settings.FG_AGENT_CALLS, store=store),
            run_log.read_log(settings.FG_FAILURE_LOG, store=store)),
    }
    for key, build in extras.items():
        try:
            ledger[key] = build()
        except Exception as exc:  # noqa: BLE001 - one missing panel must not lose the snapshot
            print(f"::warning title=Snapshot {key} skipped::{type(exc).__name__}: {exc}")
    try:
        snapshot.write_snapshot(ledger, Path(target))
        print(f"snapshot written to {target} ({len(ledger.get('history', []))} history row(s))")
    except Exception as exc:  # noqa: BLE001 - keep the run green, the forecasts are stored
        print(f"::warning title=Snapshot not written::{type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
