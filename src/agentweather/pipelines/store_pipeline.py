"""Publish feature groups to the store.

Writes the raw observations and the engineered training features for each city to the
local buffer (always) and to Hopsworks when it is reachable. One group per kind holds
both cities, keyed by (city, timestamp).
"""

from __future__ import annotations

import pandas as pd

from agentweather.config import settings
from agentweather.store.feature_store import FeatureStore


def run() -> dict:
    store = FeatureStore()
    summary: dict = {"cloud_available": store.cloud_available, "groups": {}}

    for city in settings.CITIES.values():
        raw = pd.read_parquet(settings.RAW_DIR / f"{city.key}.parquet")
        summary["groups"][f"{settings.FG_RAW}/{city.key}"] = store.write(
            settings.FG_RAW, raw, "Raw hourly observations")

        processed = pd.read_parquet(settings.PROCESSED_DIR / f"{city.key}.parquet")
        summary["groups"][f"{settings.FG_TRAINING}/{city.key}"] = store.write(
            settings.FG_TRAINING, processed, "Engineered training features and targets")

    return summary


def main() -> None:
    summary = run()
    where = "Hopsworks + local" if summary["cloud_available"] else "local only"
    print(f"Published feature groups ({where}):")
    for group, rows in summary["groups"].items():
        print(f"  {group}: {rows} rows held")


if __name__ == "__main__":
    main()
