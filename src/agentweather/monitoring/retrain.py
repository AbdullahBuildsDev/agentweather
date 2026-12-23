"""Ask for an extra training run when drift calls for one.

Daily training already runs on a schedule. When the drift agent finds drift it can start the
same workflow on demand through GitHub's ``workflow_dispatch`` API. Because that creates a
real run, it is opt-in: nothing is dispatched unless ``RETRAIN_ON_DRIFT`` is set to ``1`` and
the runner has ``GITHUB_TOKEN`` and ``GITHUB_REPOSITORY`` (the hourly agents workflow sets
all three). Anywhere else (a laptop, the dashboard's live fallback) the outcome is
``retrain_recommended``: it is logged, nothing is started.

Requests are rate-limited with a cooldown read from the drift log, so a drift that persists
for days asks for one extra run, not one per hour.
"""

from __future__ import annotations

import logging
import os

import pandas as pd
import requests

from agentweather.config import settings
from agentweather.monitoring import logging as run_log

log = logging.getLogger(__name__)

WORKFLOW_FILE = "training_pipeline.yml"
API = "https://api.github.com"

REQUESTED = "retrain_requested"
RECOMMENDED = "retrain_recommended"
COOLDOWN = "retrain_skipped_cooldown"


def enabled() -> bool:
    return (os.getenv("RETRAIN_ON_DRIFT") == "1"
            and bool(os.getenv("GITHUB_TOKEN")) and bool(os.getenv("GITHUB_REPOSITORY")))


def should_retrain(data_drift: dict[str, dict], model_drift: dict[str, dict]) -> str | None:
    """Why an extra training run is warranted, or None.

    Any champion whose error drifted counts. Data drift counts when it spans several metrics
    of one city: a single drifting metric is more often a quirk of the week.
    """
    for city, metrics in model_drift.items():
        drifted = [m for m, r in metrics.items() if r.get("status") == "drift"]
        if drifted:
            return f"model error drifted for {city}: {', '.join(drifted)}"
    for city, metrics in data_drift.items():
        drifted = [m for m, r in metrics.items() if r.get("status") == "drift"]
        if len(drifted) >= settings.RETRAIN_MIN_DRIFTED_METRICS:
            return f"data drifted for {city}: {', '.join(drifted)}"
    return None


def _recently_requested(store=None) -> bool:
    history = run_log.read_log(settings.FG_DRIFT_LOG, store=store)
    if history.empty or "action" not in history.columns:
        return False
    asked = history[history["action"].astype(str).str.contains(REQUESTED, na=False)]
    if asked.empty:
        return False
    age = pd.Timestamp.now(tz="UTC") - asked["timestamp"].max()
    return age < pd.Timedelta(hours=settings.RETRAIN_COOLDOWN_HOURS)


def request_retrain(reason: str, store=None) -> str:
    """Start the training workflow if allowed; return what happened (for the drift log)."""
    if not enabled():
        log.info("drift calls for retraining (%s); not dispatching (opt-in is off)", reason)
        return RECOMMENDED
    if _recently_requested(store):
        log.info("retraining was already requested within %dh; not asking again",
                 settings.RETRAIN_COOLDOWN_HOURS)
        return COOLDOWN
    url = f"{API}/repos/{os.environ['GITHUB_REPOSITORY']}/actions/workflows/{WORKFLOW_FILE}/dispatches"
    headers = {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
               "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    try:
        response = requests.post(url, headers=headers, timeout=15,
                                 json={"ref": os.getenv("GITHUB_REF_NAME", "main")})
    except requests.RequestException as exc:
        log.warning("could not request retraining (%s)", exc)
        return "retrain_failed_network"
    if response.status_code == 204:
        return REQUESTED
    log.warning("retraining request refused: HTTP %s", response.status_code)
    return f"retrain_failed_http_{response.status_code}"
