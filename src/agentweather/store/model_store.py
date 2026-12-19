"""Persist champion models beyond the training runner.

The local joblib artifacts and ``registry.json`` are the on-disk source of truth and are
always present after training; the CI workflow also uploads them as a build artifact. When
Hopsworks is reachable they are bundled into a single versioned model in its registry, so
champions survive the ephemeral CI runner and a local-quota reset. Every cloud call is
best-effort: a failure degrades to the local artifacts, it never breaks training.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from agentweather.config import settings
from agentweather.store import hopsworks_client

log = logging.getLogger(__name__)

MODEL_BUNDLE = "agentweather_champions"


def save(models_dir: Path = settings.MODELS_DIR) -> bool:
    """Bundle the local champion artifacts into the Hopsworks model registry if reachable."""
    if not any(models_dir.glob("*.joblib")):
        log.info("no champion artifacts to publish")
        return False

    project = hopsworks_client.connect()
    if project is None:
        log.info("Hopsworks unreachable; champions kept local and in the CI artifact")
        return False
    try:
        registry = project.get_model_registry()
        model = registry.python.create_model(
            name=MODEL_BUNDLE,
            description="Champion models and registry index for every city/metric target",
        )
        model.save(str(models_dir))
        return True
    except Exception as exc:  # noqa: BLE001 - cloud push is best-effort
        log.warning("Hopsworks model push failed (%s); champions kept local + artifact", exc)
        return False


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
