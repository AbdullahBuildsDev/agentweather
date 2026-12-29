"""Start the periodic workflows that are overdue.

GitHub's scheduled triggers are best effort: they have run hours late, and some have not run
at all. The hourly run is started on time by an external scheduler, so it calls this command
to start any workflow in ``settings.DUE_WORKFLOWS`` that has not run for its interval (the
Hopsworks batch sync, the data backup, the daily training). The workflows keep their own
schedules too; whichever is first wins, and the concurrency groups keep two from overlapping.

A run of any outcome counts as "ran", so a workflow that keeps failing is tried again at its own
interval and not every hour. Every problem here is a warning: the command always exits 0.

    python -m agentweather.pipelines.dispatch_due [--only FILE --every HOURS] [--dry-run]
"""
from __future__ import annotations

import argparse
import os
from datetime import UTC, datetime

import requests

from agentweather.config import settings

API = "https://api.github.com"


def _headers() -> dict:
    return {"Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}


def last_run_age_hours(repo: str, workflow: str, branch: str,
                       now: datetime | None = None) -> float | None:
    """Hours since the newest run of ``workflow`` (any outcome) began; None if it never ran."""
    response = requests.get(f"{API}/repos/{repo}/actions/workflows/{workflow}/runs",
                            headers=_headers(), timeout=15,
                            params={"per_page": 1, "branch": branch})
    response.raise_for_status()
    runs = response.json().get("workflow_runs") or []
    if not runs:
        return None
    started = datetime.fromisoformat(runs[0]["created_at"])
    return ((now or datetime.now(UTC)) - started).total_seconds() / 3600


def is_due(age_hours: float | None, every_hours: float) -> bool:
    return age_hours is None or age_hours >= every_hours


def dispatch(repo: str, workflow: str, branch: str) -> None:
    response = requests.post(f"{API}/repos/{repo}/actions/workflows/{workflow}/dispatches",
                             headers=_headers(), timeout=15, json={"ref": branch})
    if response.status_code != 204:
        raise RuntimeError(f"dispatch refused with HTTP {response.status_code}")


def run(rules=settings.DUE_WORKFLOWS, dry_run: bool = False) -> dict[str, str]:
    """Check every rule; return what happened to each workflow."""
    if not (os.getenv("GITHUB_TOKEN") and os.getenv("GITHUB_REPOSITORY")):
        print("::warning title=Due workflows::GITHUB_TOKEN or GITHUB_REPOSITORY is not set; "
              "nothing was checked.")
        return {}
    repo = os.environ["GITHUB_REPOSITORY"]
    branch = os.getenv("GITHUB_REF_NAME", "main")
    outcome: dict[str, str] = {}
    for workflow, every in rules:
        try:
            age = last_run_age_hours(repo, workflow, branch)
            if not is_due(age, every):
                outcome[workflow] = f"not due (last run {age:.1f}h ago, every {every}h)"
            elif dry_run:
                outcome[workflow] = "due (dry run, not started)"
            else:
                dispatch(repo, workflow, branch)
                since = "never" if age is None else f"{age:.1f}h ago"
                outcome[workflow] = f"started (last run {since}, every {every}h)"
        except Exception as exc:  # noqa: BLE001 - a scheduler problem must never fail the run
            outcome[workflow] = f"could not check ({type(exc).__name__}: {exc})"
            print(f"::warning title=Due workflows::{workflow}: {exc}")
    return outcome


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", help="check just this workflow file")
    parser.add_argument("--every", type=float, help="its interval in hours (with --only)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rules = ((args.only, args.every),) if args.only and args.every else settings.DUE_WORKFLOWS
    for workflow, what in run(rules, args.dry_run).items():
        print(f"{workflow}: {what}")


if __name__ == "__main__":
    main()
