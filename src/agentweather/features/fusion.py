"""Align a city's records to a continuous, UTC hourly index.

Fetched records can skip hours when a source is late. Reindexing to a complete
hourly range makes every gap explicit (as an empty row) so imputation can treat it
with the documented strategy, and lags and rolling windows stay time-correct.
"""

from __future__ import annotations

import pandas as pd


def align_hourly(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the frame on a gap-free hourly timestamp index (UTC)."""
    frame = frame.copy()
    if frame.empty or "timestamp" not in frame.columns:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True).dt.floor("h")
    frame = frame.dropna(subset=["timestamp"]).drop_duplicates("timestamp").sort_values("timestamp")
    if frame.empty:
        return frame

    city = frame["city"].iloc[0] if "city" in frame.columns and len(frame) else None
    full_range = pd.date_range(frame["timestamp"].min(), frame["timestamp"].max(),
                               freq="h", tz="UTC")
    frame = frame.set_index("timestamp").reindex(full_range)
    frame.index.name = "timestamp"
    if city is not None:
        frame["city"] = city
    return frame.reset_index()
