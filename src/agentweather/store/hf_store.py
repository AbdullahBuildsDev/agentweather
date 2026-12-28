"""Hugging Face Hub copy of the feature store and the champion models.

This is a replica, not a second write path. The local buffer stays the source of truth for a
run; after it is written, the groups it holds are merged into one Parquet file per feature
group on the hub and the champion bundle is copied beside them, all in a single commit:

    feature_store/<group>_v<N>/data.parquet    one file per feature group, keyed (city, timestamp)
    models/registry.json, models/*.joblib      the champion bundle, as in the Hopsworks registry
    models/bundle.sha256                       hash of the bundle, to skip an unchanged copy

The merge reuses ``LocalStore`` (incoming rows win, an empty value never overwrites a stored
one), so pushing the same rows again changes nothing and makes no commit. The token comes only
from the ``HF_TOKEN`` environment variable and is never logged. Without it every call is a
no-op, and a hub failure is a warning for the caller to handle, never a reason to stop a run.
"""
from __future__ import annotations

import hashlib
import logging
import os
import shutil
import tempfile
import time
from pathlib import Path

import pandas as pd

from agentweather.config import schema, settings
from agentweather.store.local_store import LocalStore

log = logging.getLogger(__name__)
DIGEST_FILE = "bundle.sha256"


def token() -> str | None:
    """The hub token from ``HF_TOKEN``, or None. It is read from nowhere else."""
    return os.getenv("HF_TOKEN") or None


def enabled() -> bool:
    return token() is not None


def repo_id() -> str:
    return os.getenv("HF_REPO_ID") or settings.HF_REPO_ID


def scrub(text: str) -> str:
    """Remove the token from a message before it is logged or printed."""
    secret = token()
    return text.replace(secret, "***") if secret else text


def group_path(group: str) -> str:
    return f"{settings.HF_FEATURE_DIR}/{group}_v{settings.FEATURE_GROUP_VERSION}/data.parquet"


def model_path(name: str) -> str:
    return f"{settings.HF_MODELS_DIR}/{name}"


def _fingerprint(frame: pd.DataFrame) -> str:
    """A hash of a group's rows, independent of row order, to tell if a merge changed anything."""
    ordered = frame.sort_values(schema.ID_COLUMNS).reset_index(drop=True)
    digest = hashlib.sha256(",".join(map(str, ordered.columns)).encode())
    digest.update(pd.util.hash_pandas_object(ordered, index=False).to_numpy().tobytes())
    return digest.hexdigest()


class HfStore:
    def __init__(self, api=None, repo: str | None = None, hf_token: str | None = None):
        self.repo = repo or repo_id()
        self._token = hf_token or token()
        self._api = api

    @property
    def api(self):
        if self._api is None:
            from huggingface_hub import HfApi
            self._api = HfApi(token=self._token)
        return self._api

    # --- reading from the hub ---------------------------------------------------------------

    def _fetch(self, path_in_repo: str, folder: Path, revision: str | None = None) -> Path | None:
        """Download one file into ``folder``; None if the hub has no such file."""
        from huggingface_hub.errors import EntryNotFoundError
        try:
            got = self.api.hf_hub_download(repo_id=self.repo, filename=path_in_repo,
                                           repo_type=settings.HF_REPO_TYPE, revision=revision,
                                           local_dir=str(folder))
        except EntryNotFoundError:
            return None
        return Path(got)

    def read_group(self, group: str) -> pd.DataFrame | None:
        """The hub's copy of one feature group, or None if it has none."""
        with tempfile.TemporaryDirectory() as tmp:
            path = self._fetch(group_path(group), Path(tmp))
            return pd.read_parquet(path) if path is not None else None

    # --- pushing ----------------------------------------------------------------------------

    def push(self, buffer_dir: Path, seeds: tuple[Path, ...] = (),
             models_dir: Path | None = None, extra: tuple[Path, ...] = ()) -> dict:
        """Merge the buffer (and the champion bundle) into the hub in one commit.

        Tries a few times, since a concurrent push or a network error fails the commit; each
        attempt starts again from the hub's current state. ``seeds`` are folders of older
        Parquet files used only for a group the hub does not hold yet; ``extra`` are further
        folders merged after the buffer (for groups read from elsewhere, such as the cloud).
        """
        attempts = max(settings.HF_PUSH_ATTEMPTS, 1)
        for attempt in range(1, attempts + 1):
            try:
                return self._push_once(Path(buffer_dir), tuple(map(Path, seeds)), models_dir,
                                       tuple(map(Path, extra)))
            except Exception as exc:  # noqa: BLE001 - decide whether to try again
                if attempt == attempts:
                    raise RuntimeError(scrub(f"{type(exc).__name__}: {exc}")) from None
                waits = settings.HF_RETRY_WAIT_SECONDS
                wait = waits[min(attempt - 1, len(waits) - 1)]
                log.warning("Hugging Face push failed (%s); retrying in %ss (%d/%d)",
                            scrub(str(exc)), wait, attempt, attempts - 1)
                time.sleep(wait)
        raise AssertionError("unreachable")

    def _push_once(self, buffer_dir: Path, seeds: tuple[Path, ...],
                   models_dir: Path | None, extra: tuple[Path, ...] = ()) -> dict:
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        head = self.api.repo_info(repo_id=self.repo, repo_type=settings.HF_REPO_TYPE).sha
        result: dict = {"groups": {}, "models": "not pushed", "commit": None}
        ops: list = []
        folders = [(d, d in seeds) for d in (*seeds, buffer_dir, *extra) if d.exists()]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mirror = LocalStore(tmp_dir / "mirror")
            groups = sorted({p.stem for d, _ in folders for p in d.glob("*.parquet")})
            for group in groups:
                remote = self._fetch(group_path(group), tmp_dir / "dl", head)
                if remote is not None:
                    shutil.copy2(remote, mirror._path(group))
                before = mirror.read(group)
                for directory, is_seed in folders:
                    if is_seed and before is not None:
                        continue            # a seed only starts a group the hub does not hold
                    frame = LocalStore(directory).read(group)
                    if frame is not None and not frame.empty:
                        mirror.write(group, frame)
                after = mirror.read(group)
                if after is None:
                    continue
                changed = before is None or _fingerprint(before) != _fingerprint(after)
                result["groups"][group] = {
                    "rows_before": 0 if before is None else len(before),
                    "rows_after": len(after), "changed": changed}
                if changed:
                    ops.append(CommitOperationAdd(path_in_repo=group_path(group),
                                                  path_or_fileobj=str(mirror._path(group))))
            if models_dir is not None:
                result["models"], model_ops = self._model_operations(
                    Path(models_dir), tmp_dir, head, CommitOperationAdd, CommitOperationDelete)
                ops.extend(model_ops)
            if ops:
                moved = sum(1 for g in result["groups"].values() if g["changed"])
                info = self.api.create_commit(
                    repo_id=self.repo, repo_type=settings.HF_REPO_TYPE, operations=ops,
                    parent_commit=head,
                    commit_message=f"Sync {moved} feature group(s) and the champion bundle")
                result["commit"] = getattr(info, "oid", None) or str(info)
        return result

    def _model_operations(self, models_dir: Path, tmp_dir: Path, head: str, add, delete):
        from agentweather.store import model_store
        files = model_store.bundle_files(models_dir) if models_dir.exists() else []
        if not any(p.suffix == ".joblib" for p in files):
            return "no champion files to push", []
        digest = model_store.bundle_digest(models_dir)
        saved = self._fetch(model_path(DIGEST_FILE), tmp_dir / "dl", head)
        held = saved.read_text().strip() if saved is not None else None
        if held == digest:
            return "unchanged", []
        marker = tmp_dir / DIGEST_FILE
        marker.write_text(digest + "\n")
        ops = [add(path_in_repo=model_path(p.relative_to(models_dir).as_posix()),
                   path_or_fileobj=str(p)) for p in files]
        ops.append(add(path_in_repo=model_path(DIGEST_FILE), path_or_fileobj=str(marker)))
        keep = {op.path_in_repo for op in ops}
        for name in self.api.list_repo_files(repo_id=self.repo, repo_type=settings.HF_REPO_TYPE,
                                             revision=head):
            if name.startswith(f"{settings.HF_MODELS_DIR}/") and name not in keep:
                ops.append(delete(path_in_repo=name))
        return (f"pushed {len(files)} file(s) (hub bundle {(held or 'none')[:8]}, "
                f"local bundle {digest[:8]})"), ops

    # --- restoring the champion bundle --------------------------------------------------------

    def restore_models(self, models_dir: Path) -> str:
        """Copy the champion bundle from the hub into ``models_dir``.

        Returns ``"restored"``, ``"missing"`` (the hub holds no bundle) or ``"error"`` (a file
        was absent or the bundle did not match its hash). Nothing is written to ``models_dir``
        until every file has downloaded and checked out.
        """
        from agentweather.store import model_store
        prefix = f"{settings.HF_MODELS_DIR}/"
        names = [n for n in self.api.list_repo_files(repo_id=self.repo,
                                                     repo_type=settings.HF_REPO_TYPE)
                 if n.startswith(prefix) and n != model_path(DIGEST_FILE)]
        if not any(n.endswith(".joblib") for n in names):
            return "missing"
        with tempfile.TemporaryDirectory() as tmp:
            staged = Path(tmp) / "bundle"
            for name in names:
                got = self._fetch(name, Path(tmp) / "dl")
                if got is None:
                    return "error"
                target = staged / name[len(prefix):]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(got, target)
            saved = self._fetch(model_path(DIGEST_FILE), Path(tmp) / "dl")
            if saved is not None and saved.read_text().strip() != model_store.bundle_digest(staged):
                return "error"
            models_dir.mkdir(parents=True, exist_ok=True)
            for item in staged.rglob("*"):
                if item.is_file():
                    destination = models_dir / item.relative_to(staged)
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(item, destination)
        return "restored"
