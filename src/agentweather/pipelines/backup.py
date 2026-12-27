"""Keep the GitHub copy of the data current.

The ``data`` branch holds a copy of the feature-store data that does not depend on
Hopsworks. This command brings a checkout of that branch up to date and leaves the commit and
push to the workflow:

1. merge the rows the hourly runs have buffered (raw observations, live features, forecasts
   and the agent logs) into the branch's Parquet files, newer values winning;
2. fill hourly gaps left in the raw history (a stretch the branch missed and the buffer does
   not reach) from Open-Meteo, the same source the backfill uses;
3. refresh the champion model archive when the registry has a different bundle;
4. rewrite the README with the row counts and date ranges.

It never shrinks a file: if a merged file would hold fewer rows than before, it stops with an
error and nothing is committed.
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import tarfile
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from agentweather.config import settings
from agentweather.data.fetch import fetch_city_history
from agentweather.store.local_store import LocalStore

log = logging.getLogger(__name__)
STORE_DIR = Path("data") / "feature_store"
MODEL_ARCHIVE = Path("models") / "model_artifacts.tar.gz"
MODEL_DIGEST = Path("models") / "bundle.sha256"


def _hours(frame: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.to_datetime(frame["timestamp"], utc=True))


def missing_ranges(frame: pd.DataFrame) -> dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]]:
    """Per city, the runs of whole hours missing between its first and last row."""
    out: dict[str, list[tuple[pd.Timestamp, pd.Timestamp]]] = {}
    for city, rows in frame.groupby("city"):
        have = _hours(rows)
        full = pd.date_range(have.min(), have.max(), freq="h")
        gone = full.difference(have)
        if gone.empty:
            continue
        runs, start, prev = [], gone[0], gone[0]
        for stamp in gone[1:]:
            if stamp - prev > pd.Timedelta(hours=1):
                runs.append((start, prev))
                start = stamp
            prev = stamp
        runs.append((start, prev))
        out[city] = runs
    return out


def fill_raw_gaps(store: LocalStore, fetch: Callable = fetch_city_history,
                  limit: int = settings.BACKUP_MAX_FILL_HOURS) -> int:
    """Fetch the missing hours of the raw history; return how many rows were added."""
    raw = store.read(settings.FG_RAW)
    if raw is None or raw.empty:
        return 0
    added, budget = 0, limit
    for city_key, runs in missing_ranges(raw).items():
        city = settings.CITIES.get(city_key)
        if city is None:
            continue
        for start, end in runs:
            if budget <= 0:
                return added
            end = min(end, start + pd.Timedelta(hours=budget - 1))
            try:
                got = fetch(city, start.date(), end.date())
            except Exception as exc:  # noqa: BLE001 - a source outage leaves the gap for next time
                log.warning("could not fill %s %s to %s (%s)", city_key, start, end, exc)
                continue
            if got is None or got.empty:
                continue
            stamps = pd.to_datetime(got["timestamp"], utc=True)
            got = got[(stamps >= start) & (stamps <= end)]
            if got.empty:
                continue
            store.write(settings.FG_RAW, got)
            added += len(got)
            budget -= int((end - start) / pd.Timedelta(hours=1)) + 1
    return added


def merge_buffer(store: LocalStore, buffer_dir: Path) -> dict[str, int]:
    """Merge every group the hourly buffer holds into the backup; return rows per group."""
    held: dict[str, int] = {}
    if not buffer_dir.exists():
        return held
    buffer = LocalStore(buffer_dir)
    for path in sorted(buffer_dir.glob("*.parquet")):
        frame = buffer.read(path.stem)
        if frame is not None and not frame.empty:
            held[path.stem] = store.write(path.stem, frame)
    return held


def _bundle_digest(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        digest.update(str(path.relative_to(folder)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def refresh_models(root: Path) -> str:
    """Rebuild the model archive when the registry's champion bundle differs from the saved one."""
    from agentweather.store import model_store
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp) / "artifacts"
        outcome = model_store.load(models_dir=folder)
        if outcome != "restored":
            return f"kept the saved archive (registry: {outcome})"
        digest = _bundle_digest(folder)
        marker = root / MODEL_DIGEST
        if marker.exists() and marker.read_text().strip() == digest:
            return "champion models unchanged"
        archive = root / MODEL_ARCHIVE
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(folder, arcname="models/artifacts")
        marker.write_text(digest + "\n")
        return "champion models updated"


def _describe(path: Path, root: Path) -> str:
    frame = pd.read_parquet(path)
    line = f"- `{path.relative_to(root).as_posix()}`: {len(frame):,} rows"
    if "city" in frame.columns and "timestamp" in frame.columns and not frame.empty:
        stamps = pd.to_datetime(frame["timestamp"], utc=True)
        counts = frame["city"].value_counts().sort_index()
        cities = ", ".join(f"{city}: {n:,}" for city, n in counts.items())
        line += f" ({cities}), {stamps.min():%Y-%m-%d} to {stamps.max():%Y-%m-%d}"
    return line


def write_readme(root: Path, model_note: str) -> None:
    files = sorted((root / "data").rglob("*.parquet"))
    legacy = ("`data/raw` and `data/processed` are copies from the first local backfill and "
              "are not refreshed; `data/feature_store` is.")
    lines = [
        "# AgentWeather data backup",
        "A copy of the feature-store data that does not depend on Hopsworks, refreshed daily by",
        "the backup workflow. Weather and air-quality rows only; no secrets.",
        f"Last refreshed: {datetime.now(UTC):%Y-%m-%d %H:%M} UTC",
        "## Files",
        *[_describe(p, root) for p in files],
        f"- `{MODEL_ARCHIVE.as_posix()}`: the champion model files, gzip-compressed ({model_note}).",
        legacy,
        "## Restore",
        "- Data: read each Parquet file and write it back into the feature store.",
        ("- Models: `tar xzf models/model_artifacts.tar.gz` from the repo root recreates "
         "`models/artifacts/`."),
    ]
    (root / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def refresh(root: Path, buffer_dir: Path = settings.FEATURE_STORE_DIR, fill: bool = True,
            models: bool = True) -> dict:
    """Bring the backup checkout at ``root`` up to date; return what changed."""
    store_dir = root / STORE_DIR
    store_dir.mkdir(parents=True, exist_ok=True)
    store = LocalStore(store_dir)
    before = {p.stem: len(pd.read_parquet(p)) for p in store_dir.glob("*.parquet")}
    merged = merge_buffer(store, buffer_dir)
    filled = fill_raw_gaps(store) if fill else 0
    after = {p.stem: len(pd.read_parquet(p)) for p in store_dir.glob("*.parquet")}
    shrunk = {g: (before[g], after.get(g, 0)) for g in before if after.get(g, 0) < before[g]}
    if shrunk:
        raise RuntimeError(f"the backup would lose rows, so nothing was changed: {shrunk}")
    model_note = refresh_models(root) if models else "not refreshed"
    write_readme(root, model_note)
    return {"before": before, "after": after, "merged": merged, "filled": filled,
            "models": model_note}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Refresh the data backup checkout.")
    parser.add_argument("root", type=Path, help="checkout of the data branch")
    parser.add_argument("--buffer", type=Path, default=settings.FEATURE_STORE_DIR,
                        help="folder with the hourly buffer (default: data/feature_store)")
    parser.add_argument("--no-fill", action="store_true", help="skip the Open-Meteo gap fill")
    parser.add_argument("--no-models", action="store_true", help="skip the model archive")
    args = parser.parse_args()
    result = refresh(args.root, buffer_dir=args.buffer, fill=not args.no_fill,
                     models=not args.no_models)
    for group, rows in sorted(result["after"].items()):
        print(f"{group}: {result['before'].get(group, 0):,} -> {rows:,} rows")
    print(f"gap fill added {result['filled']} raw row(s); {result['models']}")


if __name__ == "__main__":
    main()
