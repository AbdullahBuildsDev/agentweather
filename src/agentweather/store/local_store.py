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
        """Upsert ``frame`` into the named group; return the row count held."""
        path = self._path(name)
        if path.exists():
            frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
        frame = frame.drop_duplicates(subset=keys, keep="last")
        frame.to_parquet(path, index=False)
        return len(frame)

    def read(self, name: str) -> pd.DataFrame | None:
        path = self._path(name)
        return pd.read_parquet(path) if path.exists() else None
