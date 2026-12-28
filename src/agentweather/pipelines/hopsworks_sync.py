"""Upsert the buffered rows into Hopsworks in one batch, every few hours.

The hourly run keeps Hopsworks out of its path (``HOPSWORKS_WRITE_MODE=batch``): it writes the
local buffer and the Hugging Face copy only, because cloud inserts take minutes each on a slow
day. This command, run by its own workflow every three hours, brings Hopsworks up to date:

1. for each feature group in the buffer, find how far Hopsworks has got (the oldest of the
   cities' newest timestamps);
2. send the buffered rows newer than that, less an overlap, in one upsert keyed on
   (city, timestamp). The overlap makes later corrections to recent hours reach the cloud, and
   repeating the command, or sending a row twice, changes nothing;
3. record the outcome in a small status file the dashboard reads.

A group that cannot be sent is counted and retried next time from the same watermark, so an
outage or a freeze is caught up when it ends. Failures are warnings; after
``CLOUD_FAIL_ESCALATE_AFTER`` runs in a row the command exits 1 so the outage turns a run red.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from agentweather.config import settings
from agentweather.store import cloud_status
from agentweather.store.feature_store import FeatureStore
from agentweather.store.local_store import LocalStore

OVERLAP_HOURS = 48          # the hourly run rewrites its last 48 hours, so corrections reach here


def _status_path() -> Path:
    return settings.FEATURE_STORE_DIR / "hopsworks_sync.json"


def watermark(fs, group: str) -> pd.Timestamp | None:
    """How far Hopsworks has got for a group: the oldest of the cities' newest timestamps."""
    feature_group = fs.get_feature_group(group, version=settings.FEATURE_GROUP_VERSION)
    try:
        held = feature_group.select(["city", "timestamp"]).read()
    except Exception:  # noqa: BLE001 - fall back to reading the whole group
        held = feature_group.read()
    if held is None or held.empty:
        return None
    held["timestamp"] = pd.to_datetime(held["timestamp"], utc=True)
    return held.groupby("city")["timestamp"].max().min()


def rows_to_send(frame: pd.DataFrame, mark: pd.Timestamp | None,
                 overlap_hours: int = OVERLAP_HOURS) -> pd.DataFrame:
    """The buffered rows newer than the watermark less the overlap (all rows if none yet)."""
    stamps = pd.to_datetime(frame["timestamp"], utc=True)
    if mark is None:
        return frame
    return frame[stamps > mark - pd.Timedelta(hours=overlap_hours)]


def sync(store: FeatureStore, buffer_dir: Path, overlap_hours: int = OVERLAP_HOURS,
         dry_run: bool = False) -> dict:
    """Send what Hopsworks lacks; return per-group results and the groups that failed."""
    result: dict = {"groups": {}, "failed": {}}
    if not buffer_dir.exists():
        return result
    buffer = LocalStore(buffer_dir)
    for path in sorted(buffer_dir.glob("*.parquet")):
        group = path.stem
        frame = buffer.read(group)
        if frame is None or frame.empty:
            continue
        try:
            mark = watermark(store.fs, group)
            batch = rows_to_send(frame, mark, overlap_hours)
            if not dry_run and not batch.empty:
                store.push_cloud(group, batch, "Rows synced from the hourly buffer")
            result["groups"][group] = {
                "sent": 0 if batch.empty else len(batch),
                "watermark": None if mark is None else mark.isoformat()}
        except Exception as exc:  # noqa: BLE001 - one group failing must not stop the others
            result["failed"][group] = f"{type(exc).__name__}: {exc}"[:300]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--buffer", type=Path, default=settings.FEATURE_STORE_DIR)
    parser.add_argument("--status", type=Path, default=None,
                        help="status file to update (default: beside the buffer)")
    parser.add_argument("--overlap-hours", type=int, default=OVERLAP_HOURS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    status_file = args.status or _status_path()

    store = FeatureStore()
    if store.fs is None:
        result = {"groups": {}, "failed": {"login": "Hopsworks is not reachable"}}
    else:
        result = sync(store, args.buffer, args.overlap_hours, args.dry_run)
    for group, info in result["groups"].items():
        print(f"{group}: sent {info['sent']:,} row(s) (Hopsworks had up to {info['watermark']})")
    if args.dry_run:
        return
    ok = not result["failed"]
    detail = "; ".join(f"{g}: {why}" for g, why in result["failed"].items())
    status = cloud_status.record(ok, detail, status_file)
    status["groups"] = result["groups"]
    status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(f"HOPSWORKS_SYNC_SENT={sum(g['sent'] for g in result['groups'].values())}")
    if ok:
        return
    streak = status["consecutive_failures"]
    print(f"::warning title=Hopsworks sync failed::{detail} ({streak} run(s) in a row). "
          "The hourly run and the dashboard use the local buffer and are unaffected.")
    if streak >= settings.CLOUD_FAIL_ESCALATE_AFTER:
        print("ERROR: the Hopsworks sync keeps failing.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
