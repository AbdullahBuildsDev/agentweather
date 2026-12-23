"""Persistent logs for the agent layer, kept in the feature store.

Three feature groups hold what the brief asks to be logged:

* ``agent_call_log``: every LLM call (prompt, response, latency, status).
* ``drift_log``: every drift event (time, metric, drift type, score, threshold, action).
* ``failure_log``: failed LLM calls and failed agent steps.

Events are buffered in memory during a run and written once by ``flush``, so a run costs
three feature-store writes however many events it produced. The store writes to the local
buffer always and to Hopsworks when it is reachable, so failures stay visible across runs
even when the cloud is not. Rows are keyed by ``(city, timestamp)``; events that belong to
no city use the key ``system``, and timestamps are made unique within the process.
"""

from __future__ import annotations

import logging as std_logging
from typing import Any

import pandas as pd

from agentweather.config import settings

log = std_logging.getLogger(__name__)

SYSTEM = "system"
GROUPS = (settings.FG_AGENT_CALLS, settings.FG_DRIFT_LOG, settings.FG_FAILURE_LOG)

_buffer: dict[str, list[dict[str, Any]]] = {name: [] for name in GROUPS}
_last_stamp: pd.Timestamp | None = None


def _now() -> pd.Timestamp:
    """A UTC timestamp that is strictly later than the previous one this process handed out."""
    global _last_stamp
    stamp = pd.Timestamp.now(tz="UTC")
    if _last_stamp is not None and stamp <= _last_stamp:
        stamp = _last_stamp + pd.Timedelta(microseconds=1)
    _last_stamp = stamp
    return stamp


def _clip(text: object) -> str:
    return str(text or "")[: settings.LOG_TEXT_LIMIT]


def _add(group: str, city: str, **fields: Any) -> None:
    _buffer[group].append({"city": city or SYSTEM, "timestamp": _now(), **fields})


def record_llm_call(*, model: str, prompt: str, response: str, latency_ms: float,
                    status: str, error: str = "", agent: str = "report",
                    city: str = SYSTEM) -> None:
    """Log one LLM call; a call that did not return usable text also goes to the failure log."""
    _add(settings.FG_AGENT_CALLS, city, agent=agent, model=model, status=status,
         latency_ms=float(latency_ms), prompt=_clip(prompt), response=_clip(response),
         error=_clip(error))
    if status != "ok":
        record_failure("llm", f"{model or 'LLM'} {status}: {error}".strip(), city=city)


def record_drift_event(*, city: str, metric: str, drift_type: str, score: float | None,
                       threshold: float | None, action: str) -> None:
    """Log one drift event: what drifted, how far, and what was done about it."""
    _add(settings.FG_DRIFT_LOG, city, metric=metric, drift_type=drift_type,
         score=float("nan") if score is None else float(score),
         threshold=float("nan") if threshold is None else float(threshold),
         action=action)


def record_failure(component: str, message: str, city: str = SYSTEM) -> None:
    _add(settings.FG_FAILURE_LOG, city, component=component, message=_clip(message))


# LLM failures are logged per call, so the ledger line that repeats them is not logged again.
_ALREADY_LOGGED = ("report: LLM unavailable",)


def record_ledger_errors(errors: list[str]) -> int:
    """Log the failed steps a run put in its ledger (``"component: message"`` lines)."""
    logged = 0
    for line in errors:
        if line.startswith(_ALREADY_LOGGED):
            continue
        component, _, message = line.partition(":")
        record_failure(component.strip() or "agent", message.strip() or line)
        logged += 1
    return logged


def pending() -> dict[str, int]:
    return {name: len(rows) for name, rows in _buffer.items()}


def flush(store=None) -> dict[str, int]:
    """Write buffered events to the feature store; returns the rows written per group.

    A group that cannot be written stays buffered and is reported in the log, so a storage
    problem is never silently swallowed together with the event it was meant to keep.
    """
    if not any(_buffer.values()):
        return {}
    from agentweather.store.feature_store import FeatureStore
    store = store or FeatureStore()
    written: dict[str, int] = {}
    for name, rows in _buffer.items():
        if not rows:
            continue
        frame = pd.DataFrame(rows)
        try:
            store.write(name, frame, description=_DESCRIPTIONS[name])
        except Exception as exc:  # noqa: BLE001 - keep the rows and say so
            log.error("could not write %d row(s) to '%s' (%s); kept in memory", len(rows), name, exc)
            continue
        written[name] = len(rows)
        _buffer[name] = []
    return written


_DESCRIPTIONS = {
    settings.FG_AGENT_CALLS: "LLM call log: prompt, response, latency, status",
    settings.FG_DRIFT_LOG: "Drift events: metric, drift type, score, threshold, action taken",
    settings.FG_FAILURE_LOG: "Failed LLM calls and failed agent steps",
}


def read_log(name: str, store=None, limit: int | None = None) -> pd.DataFrame:
    """A log group, newest first. Empty when nothing has been logged or the store is empty."""
    if store is None:
        from agentweather.store.feature_store import FeatureStore
        store = FeatureStore()
    try:
        frame = store.read(name)
    except Exception as exc:  # noqa: BLE001 - a log view must not break the caller
        log.warning("could not read '%s' (%s)", name, exc)
        return pd.DataFrame()
    if frame is None or frame.empty:
        return pd.DataFrame()
    frame = frame.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame.sort_values("timestamp", ascending=False).reset_index(drop=True)
    return frame.head(limit) if limit else frame


def recent_logs(store=None, limit: int = 50) -> dict[str, list[dict]]:
    """The newest rows of each log as JSON-friendly dicts, for the run's ledger and snapshot."""
    out: dict[str, list[dict]] = {}
    for name in GROUPS:
        frame = read_log(name, store=store, limit=limit)
        if not frame.empty:
            frame["timestamp"] = frame["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%S.%f%z")
            out[name] = frame.astype(object).where(frame.notna(), None).to_dict("records")
    return out
