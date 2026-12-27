"""Feature store facade: local buffer always, Hopsworks when reachable.

Writes go to the local Parquet store unconditionally (the buffer and fallback) and to
Hopsworks when a connection is available. Reads prefer Hopsworks and fall back to the
local buffer. Nothing is fabricated: a missing group reads as None, and a cloud error
degrades to local rather than failing.
"""

from __future__ import annotations

import logging
import os
import time

import pandas as pd

from agentweather.config import schema, settings
from agentweather.store import hopsworks_client
from agentweather.store.local_store import LocalStore

log = logging.getLogger(__name__)


_PERMANENT = ("not compatible with feature group schema", "has the wrong type")


def _is_transient(exc: Exception) -> bool:
    """False for errors a repeat cannot fix (the rows do not fit the group's schema)."""
    text = str(exc).lower()
    return not any(marker in text for marker in _PERMANENT)


class FeatureStore:
    def __init__(self, use_cloud: bool = True):
        self.local = LocalStore()
        project = hopsworks_client.connect() if use_cloud else None
        self.fs = project.get_feature_store() if project is not None else None
        # Set when a cloud insert fails after a successful login (e.g. schema drift), so the
        # caller can fail loudly instead of trusting that a reachable cloud was also written.
        self.cloud_write_failed = False

    @property
    def cloud_available(self) -> bool:
        return self.fs is not None

    @property
    def cloud_expected(self) -> bool:
        """Whether Hopsworks credentials are configured, so cloud writes are expected.

        When this is true but ``cloud_available`` is false, a run has failed to persist
        durably (the local buffer on a CI runner is ephemeral) and should signal that.
        """
        return bool(os.getenv("HOPSWORKS_API_KEY") and os.getenv("HOPSWORKS_PROJECT"))

    def write(self, name: str, frame: pd.DataFrame, description: str = "") -> int:
        """Buffer locally (always) and insert into Hopsworks when available."""
        rows = self.local.write(name, frame)
        if self.fs is not None:
            try:
                self._insert_with_retry(name, frame, description)
            except Exception as exc:  # noqa: BLE001 - keep local copy, don't break the run
                self.cloud_write_failed = True
                log.warning("Hopsworks insert for '%s' failed (%s); kept local only", name, exc)
        return rows

    def _insert_with_retry(self, name: str, frame: pd.DataFrame, description: str) -> None:
        """Insert into the cloud group, trying again after a brief storage error.

        The insert is an upsert on (city, timestamp), so repeating it is safe. A schema mismatch
        is not retried: the same rows would be refused again.
        """
        attempts = max(settings.CLOUD_INSERT_ATTEMPTS, 1)
        for attempt in range(1, attempts + 1):
            try:
                group = self.fs.get_or_create_feature_group(
                    name=name,
                    version=settings.FEATURE_GROUP_VERSION,
                    primary_key=schema.ID_COLUMNS,
                    event_time="timestamp",
                    description=description,
                    statistics_config=dict(settings.STATISTICS_CONFIG),
                )
                group.insert(self._conform(group, self._cloud_frame(name, frame)),
                             write_options={"wait_for_job": False})
                return
            except Exception as exc:
                if attempt == attempts or not _is_transient(exc):
                    raise
                waits = settings.CLOUD_RETRY_WAIT_SECONDS
                wait = waits[min(attempt - 1, len(waits) - 1)]
                log.warning("Hopsworks insert for '%s' failed (%s); retrying in %ss (%d/%d)",
                            name, exc, wait, attempt, attempts - 1)
                time.sleep(wait)

    @staticmethod
    def _conform(group, frame: pd.DataFrame) -> pd.DataFrame:
        """Cast columns to the types the existing cloud group already declares.

        A group created earlier may hold a numeric column as double where this frame has an
        integer (or the reverse). Hopsworks rejects the insert on any such mismatch, so match
        the group's type whenever the values convert without loss.
        """
        types = {f.name: str(f.type).lower() for f in getattr(group, "features", None) or []}
        out = frame.copy()
        for col in out.columns:
            want = types.get(col)
            if want is None:
                continue
            try:
                if want in ("double", "float") and not pd.api.types.is_float_dtype(out[col]):
                    out[col] = out[col].astype("float64")
                elif want in ("int", "bigint", "smallint", "tinyint"):
                    if pd.api.types.is_float_dtype(out[col]) and out[col].notna().all() \
                            and (out[col] % 1 == 0).all():
                        out[col] = out[col].astype("int64")
                    continue
                else:
                    continue
                log.info("Cast column '%s' to %s to match the cloud group", col, want)
            except (TypeError, ValueError):
                continue
        return out

    def _cloud_frame(self, name: str, frame: pd.DataFrame) -> pd.DataFrame:
        """The stored, merged rows for just this write's keys.

        The cloud upsert replaces a row wholesale, so sending the raw frame would let a
        missing value from a source outage overwrite a good value already in the cloud.
        Sending the locally merged rows for the same keys avoids that, bounded to the write's
        own window.
        """
        stored = self.local.read(name)
        if stored is None or stored.empty:
            return frame
        want = frame.set_index(schema.ID_COLUMNS).index
        mask = stored.set_index(schema.ID_COLUMNS).index.isin(want)
        merged = stored[mask]
        return merged if not merged.empty else frame

    def read(self, name: str) -> pd.DataFrame | None:
        if self.fs is not None:
            try:
                return self.fs.get_feature_group(
                    name, version=settings.FEATURE_GROUP_VERSION).read()
            except Exception as exc:  # noqa: BLE001 - fall back to the local buffer
                log.warning("Hopsworks read for '%s' failed (%s); using local", name, exc)
        return self.local.read(name)
