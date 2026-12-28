"""Hourly pipeline: fetch recent data, engineer features, write to the store.

Runs on a schedule (GitHub Actions). For each city it pulls the most recent hours plus a
warm-up tail, engineers features over the whole window, and publishes only the
fully-formed rows. The warm-up matters: lag and rolling features need history, so the
oldest rows of a short window would have empty `lag24`/`roll24`. Publishing those would
overwrite complete rows already stored (upsert keeps the last write), silently degrading
history - so they are dropped. Writes go to the local buffer always and to Hopsworks when
reachable, one insert per group for all cities together because each cloud insert is slow.
"""

from __future__ import annotations

import logging
import os
import sys
import time

import pandas as pd

from agentweather.config import settings
from agentweather.data.fetch import fetch_city_recent
from agentweather.features import engineering
from agentweather.features.build import build_features
from agentweather.store import cloud_status
from agentweather.store.feature_store import FeatureStore, batch_mode

log = logging.getLogger(__name__)

RECENT_HOURS = 48
# History needed before the first published row so its lag/rolling features are populated.
WARMUP_HOURS = max(max(engineering.LAGS), max(engineering.ROLLING_WINDOWS))


def _write(store: FeatureStore, group: str, frames: list[pd.DataFrame], description: str,
           summary: dict) -> None:
    """Write every city's rows to one group in a single insert, and note how long it took.

    A cloud insert is the slow part of this job (minutes, not seconds), so each group gets
    one insert for all cities instead of one per city.
    """
    if not frames:
        return
    started = time.perf_counter()
    try:
        store.write(group, pd.concat(frames, ignore_index=True), description)
    except Exception as exc:  # noqa: BLE001 - say which group could not be stored
        log.error("could not write '%s' (%s)", group, exc)
        summary["failed_writes"].append(group)
        return
    summary["write_seconds"][group] = round(time.perf_counter() - started, 1)


def run(hours: int = RECENT_HOURS) -> dict:
    batch = batch_mode()           # the hourly run leaves Hopsworks to the periodic sync
    store = FeatureStore(use_cloud=not batch)
    summary: dict = {
        "batch": batch,
        "cloud_available": store.cloud_available,
        "cloud_expected": store.cloud_expected,
        "cities": {},
        "failed_cities": [],
        "failed_writes": [],
        "write_seconds": {},
    }
    raws: list[pd.DataFrame] = []
    lives: list[pd.DataFrame] = []
    for city in settings.CITIES.values():
        try:
            raw = fetch_city_recent(city, hours + WARMUP_HOURS)
            if raw.empty:
                raise ValueError("no recent data returned")
            features = build_features(raw, with_targets=False)
            live = features.iloc[WARMUP_HOURS:].tail(hours)
        except Exception as exc:  # noqa: BLE001 - isolate one city's failure from the rest
            log.warning("ingestion failed for %s (%s); other cities continue", city.key, exc)
            summary["failed_cities"].append(city.key)
            continue
        raws.append(raw)
        lives.append(live)
        summary["cities"][city.key] = len(live)

    _write(store, settings.FG_RAW, raws, "Raw hourly observations", summary)
    _write(store, settings.FG_LIVE, lives, "Live engineered features", summary)
    summary["cloud_write_failed"] = store.cloud_write_failed
    return summary


def main() -> None:
    summary = run()
    where = "Hopsworks + local" if summary["cloud_available"] else "local only"
    print(f"Ingested recent data ({where}):")
    for city, count in summary["cities"].items():
        print(f"  {city}: {count} live feature rows")

    for group, seconds in summary["write_seconds"].items():
        print(f"  wrote '{group}' in {seconds}s")

    problems = []
    if summary["failed_writes"]:
        problems.append(f"could not store: {', '.join(summary['failed_writes'])}")
    if summary["failed_cities"]:
        problems.append(f"ingestion failed for: {', '.join(summary['failed_cities'])}")
    # A cloud problem (login or insert failed) does not fail the run: the local buffer and the
    # published snapshot keep the forecasts correct. It is still reported as a warning, counted
    # across runs, and turns the run red once it has lasted CLOUD_FAIL_ESCALATE_AFTER runs
    # (or at once with HOPSWORKS_STRICT=1).
    if summary.get("batch"):
        print("Hopsworks write deferred to the periodic sync (batch mode).")
    elif summary["cloud_expected"]:
        cloud_problem = not summary["cloud_available"] or summary["cloud_write_failed"]
        detail = ("login failed" if not summary["cloud_available"]
                  else "an insert failed after retries")
        status = cloud_status.record(not cloud_problem, detail)
        if cloud_problem:
            streak = status["consecutive_failures"]
            message = (f"Hopsworks was configured but data was not persisted to the cloud "
                       f"({detail}; {streak} run(s) in a row). The local buffer and the "
                       "published snapshot are current.")
            print(f"::warning title=Hopsworks write failed::{message}")
            _summary_note(message)
            if os.getenv("HOPSWORKS_STRICT") == "1" or streak >= settings.CLOUD_FAIL_ESCALATE_AFTER:
                problems.append(message)
    if problems:
        print("ERROR: " + "; ".join(problems) + ". Failing so the outage is visible.",
              file=sys.stderr)
        sys.exit(1)


def _summary_note(message: str) -> None:
    """Add the warning to the run's summary page when running on GitHub Actions."""
    path = os.getenv("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(f"### Hopsworks write failed\n{message}\n")


if __name__ == "__main__":
    main()
