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

import sys

from agentweather.config import settings
from agentweather.data.fetch import fetch_city_recent
from agentweather.features import engineering
from agentweather.features.build import build_features
from agentweather.store.feature_store import FeatureStore

RECENT_HOURS = 48
# History needed before the first published row so its lag/rolling features are populated.
WARMUP_HOURS = max(max(engineering.LAGS), max(engineering.ROLLING_WINDOWS))


def run(hours: int = RECENT_HOURS) -> dict:
    store = FeatureStore()
    summary: dict = {
        "cloud_available": store.cloud_available,
        "cloud_expected": store.cloud_expected,
        "cities": {},
    }

    for city in settings.CITIES.values():
        raw = fetch_city_recent(city, hours + WARMUP_HOURS)
        store.write(settings.FG_RAW, raw, "Raw hourly observations")

        features = build_features(raw, with_targets=False)
        live = features.iloc[WARMUP_HOURS:].tail(hours)
        store.write(settings.FG_LIVE, live, "Live engineered features")

        summary["cities"][city.key] = len(live)

    return summary


def main() -> None:
    summary = run()
    where = "Hopsworks + local" if summary["cloud_available"] else "local only"
    print(f"Ingested recent data ({where}):")
    for city, count in summary["cities"].items():
        print(f"  {city}: {count} live feature rows")

    # On a scheduled runner the local buffer is ephemeral: if the cloud was expected but
    # unreachable, the data was not durably stored. Fail loudly instead of a silent exit 0.
    if summary["cloud_expected"] and not summary["cloud_available"]:
        print("ERROR: Hopsworks was configured but unavailable; recent data was not "
              "persisted to the cloud. Failing so the outage is visible.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
