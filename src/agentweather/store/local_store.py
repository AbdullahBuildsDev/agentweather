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
from agentweather.features.imputation import quality_flag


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
        overwrites a value already stored - so a source outage cannot erase good data.
        """
        path = self._path(name)
        frame = frame.drop_duplicates(subset=keys, keep="last")
        if path.exists():
            existing = pd.read_parquet(path).drop_duplicates(subset=keys, keep="last")
            inc = frame.set_index(keys)
            old = existing.set_index(keys)
            merged = inc.combine_first(old)

            def _present(df: pd.DataFrame, col: str) -> pd.Series:
                if col in df.columns:
                    return df[col].notna().reindex(merged.index, fill_value=False)
                return pd.Series(False, index=merged.index)

            def _col(df: pd.DataFrame, col: str) -> pd.Series:
                if col in df.columns:
                    return df[col].reindex(merged.index)
                return pd.Series(pd.NA, index=merged.index)

            # Keep each metric's source label describing the value that actually survived the
            # merge: take the incoming label only for a row the incoming frame carries whose
            # value won (present, or a genuinely new missing with no stored value); otherwise
            # keep the stored label, so a present value is never relabelled and a stored-only
            # row's imputed/invalid/missing label is not wiped to null.
            in_incoming = pd.Series(merged.index.isin(inc.index), index=merged.index)
            for metric in settings.TARGET_METRICS:
                src = schema.source_column(metric)
                if metric not in merged.columns or src not in merged.columns:
                    continue
                use_inc = in_incoming & (_present(inc, metric) | ~_present(old, metric))
                merged[src] = _col(inc, src).where(use_inc, _col(old, src))

            # The incoming flag described the incoming (possibly empty) value. After the merge
            # the surviving values and labels decide it, so a kept clean value is not flagged.
            has_labels = any(schema.source_column(m) in merged.columns
                             for m in settings.TARGET_METRICS)
            if "anomaly_flag" in merged.columns and has_labels:
                merged["anomaly_flag"] = quality_flag(merged).astype(bool)
            # combine_first turns an integer column into float when the union adds NaN rows;
            # give back the incoming integer type wherever every merged value is whole.
            for col in inc.columns:
                if (pd.api.types.is_integer_dtype(inc[col]) and col in merged.columns
                        and merged[col].notna().all()):
                    merged[col] = merged[col].astype(inc[col].dtype)
            frame = merged.reset_index()
        frame.to_parquet(path, index=False)
        return len(frame)

    def read(self, name: str) -> pd.DataFrame | None:
        path = self._path(name)
        return pd.read_parquet(path) if path.exists() else None
