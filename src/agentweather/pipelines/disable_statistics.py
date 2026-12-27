"""Turn off statistics on feature groups that already exist.

Hopsworks starts a statistics job after every insert, and that job is what uses the compute
budget. New groups are created without statistics (``settings.STATISTICS_CONFIG``); this
command applies the same setting to groups created earlier. It only changes group metadata,
needs no compute, and is safe to repeat.

    python -m agentweather.pipelines.disable_statistics            # every group
    python -m agentweather.pipelines.disable_statistics live_features
"""
from __future__ import annotations

import argparse

from agentweather.config import settings
from agentweather.store.feature_store import FeatureStore

GROUPS = (settings.FG_RAW, settings.FG_TRAINING, settings.FG_LIVE, settings.FG_FORECASTS,
          settings.FG_AGENT_CALLS, settings.FG_DRIFT_LOG, settings.FG_FAILURE_LOG)


def disable(fs, names: tuple[str, ...] = GROUPS, dry_run: bool = False) -> dict[str, str]:
    """Disable statistics on each named group; return what happened to each."""
    result: dict[str, str] = {}
    for name in names:
        try:
            group = fs.get_feature_group(name, version=settings.FEATURE_GROUP_VERSION)
        except Exception as exc:  # noqa: BLE001 - report the group and go on
            result[name] = f"not found ({type(exc).__name__})"
            continue
        if not group.statistics_config.enabled:
            result[name] = "already off"
            continue
        if dry_run:
            result[name] = "would turn off"
            continue
        group.statistics_config = dict(settings.STATISTICS_CONFIG)
        group.update_statistics_config()
        again = fs.get_feature_group(name, version=settings.FEATURE_GROUP_VERSION)
        result[name] = "turned off" if not again.statistics_config.enabled else "STILL ON"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("groups", nargs="*", help="group names (default: all)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    store = FeatureStore()
    if store.fs is None:
        raise SystemExit("Hopsworks is not reachable; nothing changed")
    for name, outcome in disable(store.fs, tuple(args.groups) or GROUPS, args.dry_run).items():
        print(f"{name}: {outcome}")


if __name__ == "__main__":
    main()
