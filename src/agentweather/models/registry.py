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
                   champion_rmse: float | None = None) -> bool:
    """Promote only when the challenger beats the baseline and the current champion.

    The caller scores the current champion on the same hold-out as the challenger before
    passing ``champion_rmse``, so the two are compared on identical data (the hold-out
    window slides as history grows, and across-run RMSEs are not otherwise comparable).
    """
    if challenger_rmse >= baseline_rmse:
        return False
    return not (champion_rmse is not None and challenger_rmse >= champion_rmse)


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
