"""Hourly pipeline: fetch recent data, engineer features, write to the store.

Runs on a schedule (GitHub Actions). For each city it pulls the most recent hours,
upserts them into the raw group, engineers live features and upserts those too. Writes
go to the local buffer always and to Hopsworks when reachable, so history accumulates in
the cloud while a local copy survives any quota outage.
"""

from __future__ import annotations

from agentweather.config import settings
from agentweather.data.fetch import fetch_city_recent
from agentweather.features.build import build_features
from agentweather.store.feature_store import FeatureStore

RECENT_HOURS = 48


def run(hours: int = RECENT_HOURS) -> dict:
    store = FeatureStore()
    summary: dict = {"cloud_available": store.cloud_available, "cities": {}}

    for city in settings.CITIES.values():
        raw = fetch_city_recent(city, hours)
        store.write(settings.FG_RAW, raw, "Raw hourly observations")

        features = build_features(raw, with_targets=False)
        store.write(settings.FG_LIVE, features, "Live engineered features")

        summary["cities"][city.key] = len(raw)

    return summary


def main() -> None:
    summary = run()
    where = "Hopsworks + local" if summary["cloud_available"] else "local only"
    print(f"Ingested recent data ({where}):")
    for city, count in summary["cities"].items():
        print(f"  {city}: {count} hours")


if __name__ == "__main__":
    main()
