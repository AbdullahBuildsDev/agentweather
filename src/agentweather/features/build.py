"""Compose the feature steps into model-ready tables.

``build_features`` applies alignment, imputation, engineering and (optionally) targets
in order — the same transformation for backfill and the hourly job. ``build_training_set``
runs it per city over the backfilled Parquet and writes a processed file for each.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from agentweather.config import settings
from agentweather.features import engineering, fusion, imputation


def build_features(frame: pd.DataFrame, with_targets: bool = True) -> pd.DataFrame:
    """Raw hourly records -> aligned, imputed, engineered features (and targets)."""
    frame = fusion.align_hourly(frame)
    frame = imputation.impute(frame)
    frame = engineering.add_features(frame)
    if with_targets:
        frame = engineering.add_targets(frame)
    return frame


def build_training_set(raw_dir: Path = settings.RAW_DIR,
                       out_dir: Path = settings.PROCESSED_DIR) -> dict[str, Path]:
    """Build and store processed features per city from the backfilled Parquet."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for city in settings.CITIES.values():
        raw = pd.read_parquet(raw_dir / f"{city.key}.parquet")
        features = build_features(raw)
        path = out_dir / f"{city.key}.parquet"
        features.to_parquet(path, index=False)
        written[city.key] = path
    return written
