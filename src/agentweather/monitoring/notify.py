"""Tell the team about drift through one GitHub issue.

Opt-in like the retrain request: nothing is sent unless ``TEAM_ISSUES`` is ``1`` and the
runner has ``GITHUB_TOKEN`` and ``GITHUB_REPOSITORY`` (the hourly workflow sets all three).
A single open issue titled ``TITLE`` follows the drift: it is opened when drift appears, its
text is refreshed while it persists (an edit, so no hourly notification), and it is closed
with a comment when drift clears. A failure to reach GitHub is logged and never stops a run.
"""
from __future__ import annotations

import logging
import os
from datetime import UTC, datetime

import requests

log = logging.getLogger(__name__)
API = "https://api.github.com"
TITLE = "Drift detected"
OPENED, UPDATED, CLOSED, UNCHANGED, NOTHING = (
    "issue_opened", "issue_updated", "issue_closed", "issue_unchanged", "no_issue")


def enabled() -> bool:
    return (os.getenv("TEAM_ISSUES") == "1" and bool(os.getenv("GITHUB_TOKEN"))
            and bool(os.getenv("GITHUB_REPOSITORY")))


def _headers() -> dict:
    return {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}


def _body(notice: str) -> str:
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return f"{notice}\n\nLast checked {stamp}. This issue closes itself when drift clears."


def _open_issue(base: str) -> dict | None:
    resp = requests.get(f"{base}/issues", headers=_headers(), timeout=15,
                        params={"state": "open", "per_page": 50})
    resp.raise_for_status()
    return next((i for i in resp.json()
                 if i.get("title") == TITLE and "pull_request" not in i), None)


def sync_issue(notice: str) -> str:
    """Make the issue match the current drift notice; return what was done."""
    if not enabled():
        return NOTHING
    base = f"{API}/repos/{os.environ['GITHUB_REPOSITORY']}"
    try:
        issue = _open_issue(base)
        if notice and issue is None:
            requests.post(f"{base}/issues", headers=_headers(), timeout=15,
                          json={"title": TITLE, "body": _body(notice)}).raise_for_status()
            return OPENED
        if notice:
            requests.patch(f"{base}/issues/{issue['number']}", headers=_headers(), timeout=15,
                           json={"body": _body(notice)}).raise_for_status()
            return UPDATED
        if issue is not None:
            url = f"{base}/issues/{issue['number']}"
            requests.post(f"{url}/comments", headers=_headers(), timeout=15,
                          json={"body": "Drift has cleared."}).raise_for_status()
            requests.patch(url, headers=_headers(), timeout=15,
                           json={"state": "closed"}).raise_for_status()
            return CLOSED
        return NOTHING
    except requests.RequestException as exc:
        log.warning("could not update the drift issue (%s)", exc)
        return UNCHANGED
