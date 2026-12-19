"""Feature store facade: local buffer always, Hopsworks when reachable.

Writes go to the local Parquet store unconditionally (the buffer and fallback) and to
Hopsworks when a connection is available. Reads prefer Hopsworks and fall back to the
local buffer. Nothing is fabricated: a missing group reads as None, and a cloud error
degrades to local rather than failing.
"""

from __future__ import annotations

import logging
import os

import pandas as pd

from agentweather.config import schema, settings
from agentweather.store import hopsworks_client
from agentweather.store.local_store import LocalStore

log = logging.getLogger(__name__)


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
                group = self.fs.get_or_create_feature_group(
                    name=name,
                    version=settings.FEATURE_GROUP_VERSION,
                    primary_key=schema.ID_COLUMNS,
                    event_time="timestamp",
                    description=description,
                )
                group.insert(self._cloud_frame(name, frame),
                             write_options={"wait_for_job": False})
            except Exception as exc:  # noqa: BLE001 - keep local copy, don't break the run
                self.cloud_write_failed = True
                log.warning("Hopsworks insert for '%s' failed (%s); kept local only", name, exc)
        return rows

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
