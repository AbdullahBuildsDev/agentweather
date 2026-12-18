"""Backfill historical hourly data for every city into local Parquet.

Pulls roughly ``years`` of history per city, ending a few days back to clear the
archive's publishing lag, and writes one file per city. These files seed the
training set and are synced to the feature store later.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

from agentweather.config import settings
from agentweather.data.fetch import fetch_city_history


def run_backfill(years: int = settings.BACKFILL_YEARS,
                 out_dir: Path = settings.RAW_DIR) -> dict[str, Path]:
    """Fetch and store ``years`` of hourly history for every city.

    Returns the file written per city key.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    end = date.today() - timedelta(days=settings.ARCHIVE_LAG_DAYS)
    start = end - timedelta(days=round(365.25 * years))

    written: dict[str, Path] = {}
    for city in settings.CITIES.values():
        frame = fetch_city_history(city, start, end)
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
