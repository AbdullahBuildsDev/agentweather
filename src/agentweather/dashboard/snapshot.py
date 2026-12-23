"""Read and write a forecast snapshot so the deployed dashboard needs no live backend.

The agent run writes the ledger (forecasts, alerts, reports, drift, errors) as one JSON file;
a published dashboard reads that file - from a URL or from disk - instead of contacting the
store, the model registry or the LLM. The snapshot is exactly what the agents produced, so a
stale or low-skill value stays labelled.
"""

from __future__ import annotations

import io
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from agentweather.config import settings

log = logging.getLogger(__name__)


def write_snapshot(ledger: dict, path: Path) -> Path:
    """Write the ledger to ``path`` as JSON, stamped with the time it was taken."""
    payload = dict(ledger)
    payload["snapshot_at"] = datetime.now(UTC).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


def history_rows(stored: pd.DataFrame | None, current: pd.DataFrame | None = None,
                 days: int = settings.SNAPSHOT_HISTORY_DAYS) -> list[dict]:
    """Recent forecasts as JSON-ready rows, for the dashboard's trend view.

    ``stored`` is the forecasts group, ``current`` the rows this run just produced (the store
    may not show them yet). One row per city and target time, the newest generation winning.
    """
    parts = [f for f in (stored, current) if f is not None and not f.empty]
    if not parts:
        return []
    frame = pd.concat(parts, ignore_index=True)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame["generated_at"] = pd.to_datetime(frame["generated_at"], utc=True)
    frame = frame.sort_values("generated_at").drop_duplicates(["city", "timestamp"], keep="last")
    frame = frame[frame["generated_at"] >= frame["generated_at"].max() - pd.Timedelta(days=days)]
    for col in ("timestamp", "generated_at"):
        frame[col] = frame[col].map(lambda t: t.isoformat())
    return json.loads(frame.to_json(orient="records"))


def observed_rows(raw: pd.DataFrame | None,
                  days: int = settings.SNAPSHOT_HISTORY_DAYS + 2) -> list[dict]:
    """The latest observed values per city, so the dashboard can score past forecasts."""
    if raw is None or raw.empty:
        return []
    cols = ["city", "timestamp", *[m for m in settings.TARGET_METRICS if m in raw.columns]]
    frame = raw[cols].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    frame = frame[frame["timestamp"] >= frame["timestamp"].max() - pd.Timedelta(days=days)]
    frame["timestamp"] = frame["timestamp"].map(lambda t: t.isoformat())
    return json.loads(frame.to_json(orient="records"))


def load_snapshot(source: str | Path) -> dict | None:
    """Load a snapshot from a URL or a file path; return None if it cannot be read."""
    text = _fetch(source)
    if text is None:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        log.warning("snapshot at %s is not valid JSON (%s)", source, exc)
        return None


def load_csv(source: str | Path) -> pd.DataFrame | None:
    """Load a CSV from a URL or a file path; None if it cannot be read."""
    text = _fetch(source)
    if text is None:
        return None
    try:
        return pd.read_csv(io.StringIO(text))
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        log.warning("%s is not a readable CSV (%s)", source, exc)
        return None


def _fetch(source: str | Path) -> str | None:
    s = str(source)
    if s.startswith(("http://", "https://")):
        try:
            import requests  # local to keep the import optional
            resp = requests.get(s, timeout=10)
            resp.raise_for_status()
            return resp.text
        except Exception as exc:  # noqa: BLE001 - a missing snapshot is not fatal
            log.warning("could not fetch snapshot from %s (%s)", s, exc)
            return None
    path = Path(source)
    return path.read_text(encoding="utf-8") if path.exists() else None
