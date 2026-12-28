"""How the last cloud writes went, kept beside the local buffer.

A failed Hopsworks write no longer fails the hourly run: the local buffer and the published
snapshot keep the forecasts correct. This small file carries the count of runs in a row with
a failed cloud write from one run to the next (it lives in the folder the workflow restores
and uploads), so a lasting outage can still turn the run red and show on the dashboard.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from agentweather.config import settings


def status_path() -> Path:
    return settings.FEATURE_STORE_DIR / "cloud_status.json"


def hf_status_path() -> Path:
    """Where the Hugging Face copy keeps its own count of failed pushes."""
    return settings.FEATURE_STORE_DIR / "hf_status.json"


def read(path: Path | None = None) -> dict:
    """The saved status, or an empty dict when none exists or it cannot be read."""
    try:
        return json.loads((path or status_path()).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def record(ok: bool, detail: str = "", path: Path | None = None) -> dict:
    """Update and save the status after a run; return it.

    ``path`` keeps a separate count for another target (the Hugging Face copy); the default
    is the Hopsworks status file.
    """
    path = path or status_path()
    status = read(path)
    now = datetime.now(UTC).isoformat()
    if ok:
        status.update(last_ok_at=now, consecutive_failures=0, last_error="")
    else:
        status.update(last_failed_at=now, last_error=detail[:300],
                      consecutive_failures=int(status.get("consecutive_failures", 0)) + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status
