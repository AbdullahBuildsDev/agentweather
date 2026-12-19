"""Hourly pipeline: fetch recent data, engineer features, write to the store.

Runs on a schedule (GitHub Actions). For each city it pulls the most recent hours plus a
warm-up tail, engineers features over the whole window, and publishes only the
fully-formed rows. The warm-up matters: lag and rolling features need history, so the
oldest rows of a short window would have empty `lag24`/`roll24`. Publishing those would
overwrite complete rows already stored (upsert keeps the last write), silently degrading
history — so they are dropped. Writes go to the local buffer always and to Hopsworks when
reachable.
"""

from __future__ import annotations

import logging
import sys

from agentweather.config import settings
from agentweather.data.fetch import fetch_city_recent
from agentweather.features import engineering
from agentweather.features.build import build_features
from agentweather.store.feature_store import FeatureStore

log = logging.getLogger(__name__)

RECENT_HOURS = 48
# History needed before the first published row so its lag/rolling features are populated.
WARMUP_HOURS = max(max(engineering.LAGS), max(engineering.ROLLING_WINDOWS))


def run(hours: int = RECENT_HOURS) -> dict:
    store = FeatureStore()
    summary: dict = {
        "cloud_available": store.cloud_available,
        "cloud_expected": store.cloud_expected,
        "cities": {},
        "failed_cities": [],
    }

    for city in settings.CITIES.values():
        try:
            raw = fetch_city_recent(city, hours + WARMUP_HOURS)
            if raw.empty:
                raise ValueError("no recent data returned")
            store.write(settings.FG_RAW, raw, "Raw hourly observations")

            features = build_features(raw, with_targets=False)
            live = features.iloc[WARMUP_HOURS:].tail(hours)
            store.write(settings.FG_LIVE, live, "Live engineered features")
            summary["cities"][city.key] = len(live)
        except Exception as exc:  # noqa: BLE001 - isolate one city's failure from the rest
            log.warning("ingestion failed for %s (%s); other cities continue", city.key, exc)
            summary["failed_cities"].append(city.key)

    summary["cloud_write_failed"] = store.cloud_write_failed
    return summary


def main() -> None:
    summary = run()
    where = "Hopsworks + local" if summary["cloud_available"] else "local only"
    print(f"Ingested recent data ({where}):")
    for city, count in summary["cities"].items():
        print(f"  {city}: {count} live feature rows")

    problems = []
    if summary["failed_cities"]:
        problems.append(f"ingestion failed for: {', '.join(summary['failed_cities'])}")
    # On a scheduled runner the local buffer is ephemeral: if the cloud was expected but the
    # data did not reach it (login or insert failed), it was not durably stored.
    if summary["cloud_expected"] and (not summary["cloud_available"]
                                      or summary["cloud_write_failed"]):
        problems.append("Hopsworks was configured but data was not persisted to the cloud")

    if problems:
        print("ERROR: " + "; ".join(problems) + ". Failing so the outage is visible.",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
