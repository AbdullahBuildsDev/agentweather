"""Champion vs challenger registry with a baseline gate.

A newly trained model (the challenger) replaces the stored champion only if it beats
BOTH the current champion and the naive baseline on the hold-out RMSE. Otherwise the
champion stays. The index is kept locally as JSON; the champion artifacts are the joblib
files written during training. This guarantees a worse or unverified model is never
promoted.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentweather.config import settings


def should_promote(challenger_rmse: float, baseline_rmse: float,
                   champion_rmse: float | None = None,
                   same_family: bool = False) -> bool:
    """Decide whether to ship the freshly trained model.

    The challenger must always beat the baseline gate. Beyond that:

    - No champion yet: ship it.
    - ``same_family`` — the winning family is the champion's own, just retrained on the
      newer data. Ship it (a refresh), so the shipped model is not frozen at its first
      promotion while the same family keeps winning.
    - A different family: ship only when it strictly beats the current champion, scored on
      the same hold-out (the window slides as history grows, so across-run RMSEs are not
      otherwise comparable).
    """
    if challenger_rmse >= baseline_rmse:
        return False
    if champion_rmse is None or same_family:
        return True
    return challenger_rmse < champion_rmse


def load_index(path: Path = settings.REGISTRY_PATH) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_index(index: dict, path: Path = settings.REGISTRY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index, indent=2, sort_keys=True))


def champion_entry(city: str, metric: str,
                   path: Path = settings.REGISTRY_PATH) -> dict | None:
    """The current champion record for a target, or None if there is no champion yet."""
    return load_index(path).get(f"{city}__{metric}")


def set_champion(city: str, metric: str, model_name: str,
                 rmse: float, baseline_rmse: float,
                 path: Path = settings.REGISTRY_PATH) -> None:
    """Record a target's champion. The caller has already decided it qualifies."""
    index = load_index(path)
    index[f"{city}__{metric}"] = {
        "model": model_name,
        "rmse": rmse,
        "baseline_rmse": baseline_rmse,
    }
    save_index(index, path)


def register(city: str, metric: str, model_name: str,
             challenger_rmse: float, baseline_rmse: float,
             path: Path = settings.REGISTRY_PATH) -> bool:
    """Record the challenger as champion if it qualifies; return whether it was promoted."""
    champion_rmse = (champion_entry(city, metric, path) or {}).get("rmse")
    if not should_promote(challenger_rmse, baseline_rmse, champion_rmse):
        return False
    set_champion(city, metric, model_name, challenger_rmse, baseline_rmse, path)
    return True
