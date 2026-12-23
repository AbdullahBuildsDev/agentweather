"""Persist champion models beyond the training runner.

The local joblib artifacts and ``registry.json`` are the on-disk source of truth and are
always present after training; the CI workflow also uploads them as a build artifact. When
Hopsworks is reachable they are bundled into a single versioned model in its registry, so
champions survive the ephemeral CI runner and a local-quota reset. Every cloud call is
best-effort: a failure degrades to the local artifacts, it never breaks training.

Each publish creates a new registry version, so the training run publishes only when a
champion changed (or on a weekly refresh) and old versions are pruned to the newest few.
The time of the last publish travels inside the bundle in ``published.json``.
"""

from __future__ import annotations

import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path

from agentweather.config import settings
from agentweather.store import hopsworks_client

log = logging.getLogger(__name__)

MODEL_BUNDLE = "agentweather_champions"
KEEP_VERSIONS = 3                 # registry versions kept after a publish
PUBLISHED_FILE = "published.json"


def published_age_days(models_dir: Path = settings.MODELS_DIR) -> float | None:
    """Days since the bundle in ``models_dir`` was last published, or None if unknown."""
    path = models_dir / PUBLISHED_FILE
    try:
        stamp = json.loads(path.read_text())["published_at"]
        return (datetime.now(UTC) - datetime.fromisoformat(stamp)).total_seconds() / 86400
    except (OSError, KeyError, ValueError):
        return None


def prune(registry, keep: int = KEEP_VERSIONS) -> int:
    """Delete all but the newest ``keep`` versions of the bundle; returns how many went."""
    try:
        versions = sorted(registry.get_models(MODEL_BUNDLE), key=lambda m: m.version, reverse=True)
    except Exception as exc:  # noqa: BLE001 - pruning is housekeeping, never fatal
        log.warning("could not list model versions to prune (%s)", exc)
        return 0
    removed = 0
    for old in versions[keep:]:
        try:
            old.delete()
            removed += 1
        except Exception as exc:  # noqa: BLE001
            log.warning("could not delete model version %s (%s)", old.version, exc)
    return removed


def save(models_dir: Path = settings.MODELS_DIR) -> bool:
    """Bundle the local champion artifacts into the Hopsworks model registry if reachable."""
    if not any(models_dir.glob("*.joblib")):
        log.info("no champion artifacts to publish")
        return False

    project = hopsworks_client.connect()
    if project is None:
        log.info("Hopsworks unreachable; champions kept local and in the CI artifact")
        return False
    stamp_file = models_dir / PUBLISHED_FILE
    previous = stamp_file.read_text() if stamp_file.exists() else None
    try:
        stamp_file.write_text(json.dumps({"published_at": datetime.now(UTC).isoformat()}))
        registry = project.get_model_registry()
        model = registry.python.create_model(
            name=MODEL_BUNDLE,
            description="Champion models and registry index for every city/metric target",
        )
        model.save(str(models_dir))
    except Exception as exc:  # noqa: BLE001 - cloud push is best-effort
        log.warning("Hopsworks model push failed (%s); champions kept local + artifact", exc)
        # The stamp must describe a publish that happened.
        if previous is None:
            stamp_file.unlink(missing_ok=True)
        else:
            stamp_file.write_text(previous)
        return False
    removed = prune(registry)
    if removed:
        log.info("pruned %d old model version(s); keeping the newest %d", removed, KEEP_VERSIONS)
    return True


def load(models_dir: Path = settings.MODELS_DIR) -> str:
    """Restore the latest champion bundle from Hopsworks into ``models_dir``.

    Returns the outcome so the caller can tell apart the cases that matter for whether it is
    safe to publish afterwards:

    - ``"offline"`` - the cloud is not configured or not reachable (local-only run).
    - ``"missing"`` - connected, but no bundle exists yet (first-run bootstrap).
    - ``"restored"`` - the latest bundle version was downloaded into ``models_dir``.
    - ``"error"`` - a bundle exists but could not be listed or downloaded; publishing now
      would risk overwriting it with a partial one, so the caller should not publish.

    Only an empty version list means "missing"; any other failure (auth, network, a cloud
    error) maps to "error", so a transient problem never masquerades as a first run.
    """
    project = hopsworks_client.connect()
    if project is None:
        return "offline"
    try:
        registry = project.get_model_registry()
        versions = registry.get_models(MODEL_BUNDLE)
        if not versions:
            return "missing"
        model = max(versions, key=lambda m: m.version)
        downloaded = Path(model.download())
        models_dir.mkdir(parents=True, exist_ok=True)
        for item in downloaded.glob("*"):
            shutil.copy2(item, models_dir / item.name)
        return "restored"
    except Exception as exc:  # noqa: BLE001 - a bundle exists but could not be restored
        log.warning("Hopsworks model download failed (%s); using local artifacts", exc)
        return "error"
