"""Copy the feature store and the champion models to the Hugging Face Hub, or read them back.

    python -m agentweather.pipelines.hf_sync push [--buffer DIR] [--seed DIR ...] [--models DIR]
    python -m agentweather.pipelines.hf_sync verify
    python -m agentweather.pipelines.hf_sync restore --models DIR

``push`` is a replica of the local buffer (see ``store.hf_store``). It needs ``HF_TOKEN``;
without one it says so and does nothing. A failed push is a warning and exits 0, and counts
toward a streak (kept beside the buffer) that turns the run red after
``CLOUD_FAIL_ESCALATE_AFTER`` runs in a row, or at once with ``HF_STRICT=1``.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from agentweather.config import settings
from agentweather.store import cloud_status, hf_store, model_store


def _status_path() -> Path:
    return settings.FEATURE_STORE_DIR / "hf_status.json"


def _warn(title: str, message: str) -> None:
    print(f"::warning title={title}::{message}")


def push(args: argparse.Namespace) -> int:
    if not hf_store.enabled():
        _warn("Hugging Face push skipped", "HF_TOKEN is not set, so nothing was copied.")
        return 0
    models = None if args.no_models else args.models
    try:
        result = hf_store.HfStore().push(args.buffer, tuple(args.seed), models)
    except Exception as exc:  # noqa: BLE001 - a hub problem must not fail the run by itself
        detail = hf_store.scrub(str(exc))
        status = cloud_status.record(False, detail, _status_path())
        streak = status["consecutive_failures"]
        _warn("Hugging Face push failed",
              f"{detail} ({streak} run(s) in a row). Hopsworks and the local buffer are unaffected.")
        if os.getenv("HF_STRICT") == "1" or streak >= settings.CLOUD_FAIL_ESCALATE_AFTER:
            print("ERROR: the Hugging Face copy keeps failing.", file=sys.stderr)
            return 1
        return 0
    cloud_status.record(True, "", _status_path())
    for group, info in result["groups"].items():
        state = "pushed" if info["changed"] else "unchanged"
        print(f"{group}: {info['rows_before']:,} -> {info['rows_after']:,} rows ({state})")
    print(f"models: {result['models']}")
    print(f"HF_PUSH_COMMIT={result['commit'] or 'none'}")
    if args.expect_no_change and result["commit"]:
        print("ERROR: a repeat push changed the hub, so the push is not idempotent.",
              file=sys.stderr)
        return 1
    return 0


def verify(args: argparse.Namespace) -> int:
    if not hf_store.enabled():
        _warn("Hugging Face verify skipped", "HF_TOKEN is not set.")
        return 0
    store = hf_store.HfStore()
    for group in args.groups or ("raw_observations", "live_features", "forecasts",
                                 "agent_call_log", "drift_log", "failure_log",
                                 "training_features"):
        frame = store.read_group(group)
        if frame is None:
            print(f"{group}: not on the hub")
            continue
        stamps = frame["timestamp"]
        print(f"{group}: {len(frame):,} rows, {stamps.min()} to {stamps.max()}")
    return 0


def restore(args: argparse.Namespace) -> int:
    if not hf_store.enabled():
        _warn("Hugging Face restore skipped", "HF_TOKEN is not set.")
        return 0
    outcome = hf_store.HfStore().restore_models(args.models)
    print(f"champion restore from the hub: {outcome}")
    if outcome != "restored":
        return 1
    if args.compare:
        same = model_store.bundle_digest(args.models) == model_store.bundle_digest(args.compare)
        print(f"matches {args.compare}: {same}")
        return 0 if same else 1
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("push")
    p.add_argument("--buffer", type=Path, default=settings.FEATURE_STORE_DIR)
    p.add_argument("--seed", type=Path, action="append", default=[],
                   help="older Parquet folder that starts a group the hub does not hold yet")
    p.add_argument("--models", type=Path, default=settings.MODELS_DIR)
    p.add_argument("--no-models", action="store_true")
    p.add_argument("--expect-no-change", action="store_true",
                   help="fail if this push commits anything (an idempotency check)")
    p.set_defaults(run=push)
    v = sub.add_parser("verify")
    v.add_argument("groups", nargs="*")
    v.set_defaults(run=verify)
    r = sub.add_parser("restore")
    r.add_argument("--models", type=Path, required=True)
    r.add_argument("--compare", type=Path, help="folder whose bundle must match the restored one")
    r.set_defaults(run=restore)
    args = parser.parse_args()
    sys.exit(args.run(args))


if __name__ == "__main__":
    main()
