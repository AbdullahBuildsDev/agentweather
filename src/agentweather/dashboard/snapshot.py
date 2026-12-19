"""Read and write a forecast snapshot so the deployed dashboard needs no live backend.

The agent run writes the ledger (forecasts, alerts, reports, drift, errors) as one JSON file;
a published dashboard reads that file - from a URL or from disk - instead of contacting the
store, the model registry or the LLM. The snapshot is exactly what the agents produced, so a
stale or low-skill value stays labelled.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger(__name__)


def write_snapshot(ledger: dict, path: Path) -> Path:
    """Write the ledger to ``path`` as JSON, stamped with the time it was taken."""
    payload = dict(ledger)
    payload["snapshot_at"] = datetime.now(UTC).isoformat()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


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
