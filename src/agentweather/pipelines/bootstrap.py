"""One-time seed of the raw-observations group from the backfill.

The hourly feature pipeline appends live rows to the raw group, but on a fresh store that
group starts nearly empty, so training would re-pull years of history every run. Running
this once writes the full backfill into the group; from then on training reads the growing
store and the live rows accumulate on top of it. It is idempotent - re-running merges the
same keys - and fails loud if the backfill produced nothing.
"""

from __future__ import annotations

import logging

import pandas as pd

from agentweather.config import settings
from agentweather.pipelines import backfill
from agentweather.store.feature_store import FeatureStore

log = logging.getLogger(__name__)


def check_quality(raw: pd.DataFrame) -> None:
    """Refuse to seed a history in which a metric is mostly empty.

    A backfill whose source failed part-way would otherwise look like a success while leaving
    years of one city's metrics empty in the store the models train on.
    """
    problems = []
    for city, frame in raw.groupby("city"):
        for metric in settings.TARGET_METRICS:
            limit = settings.BOOTSTRAP_KNOWN_GAPS.get(metric, settings.BOOTSTRAP_MAX_MISSING)
            share = float(frame[metric].isna().mean())
            if share > limit:
                problems.append(f"{city}/{metric} is {share:.0%} empty (limit {limit:.0%})")
    if problems:
        raise RuntimeError("the backfill has too many gaps to seed: " + "; ".join(problems))


def run_bootstrap(store: FeatureStore | None = None) -> int:
    """Regenerate the backfill and write it into the raw group; return rows written."""
    store = store or FeatureStore()
    backfill.run_backfill()
    frames = [pd.read_parquet(settings.RAW_DIR / f"{city.key}.parquet")
              for city in settings.CITIES.values()
              if (settings.RAW_DIR / f"{city.key}.parquet").exists()]
    if not frames:
        raise RuntimeError("backfill produced no raw observations to seed")
    raw = pd.concat(frames, ignore_index=True)
    check_quality(raw)
    rows = store.write(settings.FG_RAW, raw, description="raw observations (backfill seed)")
    log.info("seeded '%s' with %d rows", settings.FG_RAW, len(raw))
    if store.cloud_expected and not store.cloud_available:
        raise RuntimeError("Hopsworks credentials are set but the cloud seed did not run")
    return rows


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    rows = run_bootstrap()
    print(f"seeded '{settings.FG_RAW}' with {rows} rows")


if __name__ == "__main__":
    main()
