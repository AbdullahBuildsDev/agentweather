"""Backfill historical hourly data for every city into local Parquet.

Pulls roughly ``years`` of history per city from the ERA5 archive, then bridges the
archive's publishing lag with recent forecast-source hours so the series is continuous up
to the present, and writes one file per city. These files seed the training set and are
synced to the feature store later.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from agentweather.config import settings
from agentweather.data.fetch import fetch_city_history, fetch_city_recent

# Hours of recent data to bridge the archive's publishing lag, so history is continuous
# up to the present. The archive (ERA5) stops a few days back; these hours come from the
# forecast source via the normal backup routing and are recorded with that source.
_BRIDGE_HOURS = (settings.ARCHIVE_LAG_DAYS + 2) * 24


def run_backfill(years: int = settings.BACKFILL_YEARS,
                 out_dir: Path = settings.RAW_DIR) -> dict[str, Path]:
    """Fetch and store ``years`` of continuous hourly history for every city.

    The ERA5 archive is pulled up to its publishing lag, then the gap to the present is
    filled from the recent (forecast) source. Returns the file written per city key.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    end = date.today() - timedelta(days=settings.ARCHIVE_LAG_DAYS)
    start = end - timedelta(days=round(365.25 * years))

    written: dict[str, Path] = {}
    for city in settings.CITIES.values():
        history = fetch_city_history(city, start, end, strict=True)
        bridge = fetch_city_recent(city, hours=_BRIDGE_HOURS, strict=True)
        # Prefer the archive row where the two overlap (ERA5 over forecast). History is
        # concatenated first and a stable sort preserves that order, so keep="first" keeps the
        # archive row for a shared timestamp.
        frame = (pd.concat([history, bridge], ignore_index=True)
                 .sort_values("timestamp", kind="stable")
                 .drop_duplicates("timestamp", keep="first")
                 .reset_index(drop=True))
        path = out_dir / f"{city.key}.parquet"
        frame.to_parquet(path, index=False)
        written[city.key] = path
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill historical data per city.")
    parser.add_argument("--years", type=int, default=settings.BACKFILL_YEARS)
    args = parser.parse_args()
    for key, path in run_backfill(args.years).items():
        print(f"{key}: {path}")


if __name__ == "__main__":
    main()
