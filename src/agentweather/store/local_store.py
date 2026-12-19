"""Local Parquet feature store: the always-on buffer and fallback.

Every feature group is written here regardless of whether Hopsworks is reachable, so
the pipeline never loses data and the dashboard keeps forecasting when the cloud quota
is hit. Rows are keyed by (city, timestamp); re-writing a group replaces rows with the
same key instead of duplicating them.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from agentweather.config import schema, settings


class LocalStore:
    def __init__(self, root: Path = settings.FEATURE_STORE_DIR):
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, name: str) -> Path:
        return self.root / f"{name}.parquet"

    def write(self, name: str, frame: pd.DataFrame,
              keys: list[str] = schema.ID_COLUMNS) -> int:
        """Upsert ``frame`` into the named group; return the row count held.

        On a key clash the incoming value wins, but a missing (NaN) incoming value never
        overwrites a value already stored — so a source outage cannot erase good data.
        """
        path = self._path(name)
        frame = frame.drop_duplicates(subset=keys, keep="last")
        if path.exists():
            existing = pd.read_parquet(path).drop_duplicates(subset=keys, keep="last")
            merged = frame.set_index(keys).combine_first(existing.set_index(keys))
            frame = merged.reset_index()
        frame.to_parquet(path, index=False)
        return len(frame)

    def read(self, name: str) -> pd.DataFrame | None:
        path = self._path(name)
        return pd.read_parquet(path) if path.exists() else None
