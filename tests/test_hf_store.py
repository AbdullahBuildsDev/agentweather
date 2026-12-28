"""The Hugging Face copy: push, idempotency, no token, failures as warnings, restore fallback."""
import argparse
import re
from pathlib import Path

import pandas as pd
import pytest

pytest.importorskip("huggingface_hub")
from huggingface_hub.errors import EntryNotFoundError

from agentweather.config import settings
from agentweather.pipelines import hf_sync
from agentweather.store import cloud_status, hf_store, model_store
from agentweather.store.local_store import LocalStore

ROOT = Path(__file__).resolve().parents[1]


class FakeHub:
    """Just enough of HfApi: files in a dict, one commit at a time, a moving head."""

    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.commits: list[str] = []
        self.fail_commits = 0
        self.head = "c0"

    class _Info:
        def __init__(self, sha):
            self.sha = sha

    def repo_info(self, repo_id, repo_type):
        return self._Info(self.head)

    def list_repo_files(self, repo_id, repo_type, revision=None):
        return sorted(self.files)

    def hf_hub_download(self, repo_id, filename, repo_type, revision=None, local_dir=None):
        if filename not in self.files:
            raise EntryNotFoundError(filename)
        target = Path(local_dir) / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self.files[filename])
        return str(target)

    def create_commit(self, repo_id, repo_type, operations, parent_commit, commit_message):
        if self.fail_commits:
            self.fail_commits -= 1
            raise OSError("storage error")
        if parent_commit != self.head:
            raise OSError("the repository moved since it was read")
        for op in operations:
            if type(op).__name__ == "CommitOperationDelete":
                self.files.pop(op.path_in_repo, None)
            else:
                self.files[op.path_in_repo] = Path(op.path_or_fileobj).read_bytes()
        self.head = f"c{len(self.commits) + 1}"
        self.commits.append(commit_message)

        class _Commit:
            oid = self.head
        return _Commit()


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch):
    monkeypatch.setattr("agentweather.store.hf_store.time.sleep", lambda s: None)
    monkeypatch.delenv("HF_TOKEN", raising=False)


def _raw(city="lahore", start="2026-12-01", hours=3, temperature=10.0):
    stamps = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return pd.DataFrame({
        "city": city, "timestamp": stamps, "temperature": temperature,
        "temperature_source": "openmeteo_archive", "aqi": 100.0,
        "aqi_source": "openmeteo_air_quality", "anomaly_flag": False})


def _buffer(tmp_path, **groups):
    folder = tmp_path / "buffer"
    store = LocalStore(folder)
    for name, frame in groups.items():
        store.write(name, frame)
    return folder


def _models(tmp_path, content="a"):
    folder = tmp_path / "models"
    folder.mkdir(exist_ok=True)
    (folder / "registry.json").write_text('{"v": 1}')
    (folder / "lahore_aqi.joblib").write_text(content)
    return folder


def test_a_push_puts_one_parquet_per_group_in_a_single_commit(tmp_path):
    hub = FakeHub()
    buffer = _buffer(tmp_path, raw_observations=_raw(), forecasts=_raw(hours=2))
    result = hf_store.HfStore(api=hub, repo="o/r").push(buffer)
    assert len(hub.commits) == 1 and result["commit"] == "c1"
    assert set(hub.files) == {"feature_store/raw_observations_v3/data.parquet",
                              "feature_store/forecasts_v3/data.parquet"}
    assert result["groups"]["raw_observations"] == {"rows_before": 0, "rows_after": 3,
                                                    "changed": True}


def test_pushing_the_same_rows_again_changes_nothing(tmp_path):
    hub = FakeHub()
    buffer = _buffer(tmp_path, raw_observations=_raw(hours=48))
    store = hf_store.HfStore(api=hub, repo="o/r")
    store.push(buffer)
    again = store.push(buffer)
    assert again["commit"] is None and len(hub.commits) == 1
    assert again["groups"]["raw_observations"]["changed"] is False
    assert len(store.read_group("raw_observations")) == 48            # no doubled rows


def test_new_rows_merge_into_what_the_hub_holds_and_newer_values_win(tmp_path):
    hub = FakeHub()
    store = hf_store.HfStore(api=hub, repo="o/r")
    store.push(_buffer(tmp_path, raw_observations=_raw(hours=3)))
    later = tmp_path / "later"
    LocalStore(later).write("raw_observations", _raw(start="2026-12-01 02:00", hours=3,
                                                     temperature=99.0))
    result = store.push(later)
    merged = store.read_group("raw_observations").sort_values("timestamp")
    assert len(merged) == 5 and result["groups"]["raw_observations"]["rows_before"] == 3
    assert merged["temperature"].tolist() == [10.0, 10.0, 99.0, 99.0, 99.0]


def test_an_empty_value_never_overwrites_one_the_hub_holds(tmp_path):
    hub = FakeHub()
    store = hf_store.HfStore(api=hub, repo="o/r")
    store.push(_buffer(tmp_path, raw_observations=_raw(hours=2)))
    gappy = _raw(hours=2).assign(temperature=float("nan"))
    later = tmp_path / "later"
    LocalStore(later).write("raw_observations", gappy)
    store.push(later)
    assert store.read_group("raw_observations")["temperature"].tolist() == [10.0, 10.0]


def test_a_seed_only_starts_a_group_the_hub_does_not_hold(tmp_path):
    hub = FakeHub()
    seed = tmp_path / "seed"
    LocalStore(seed).write("raw_observations", _raw(start="2026-11-01", hours=4))
    buffer = _buffer(tmp_path, raw_observations=_raw(start="2026-12-01", hours=2))
    store = hf_store.HfStore(api=hub, repo="o/r")
    store.push(buffer, seeds=(seed,))
    assert len(store.read_group("raw_observations")) == 6              # seed plus buffer
    LocalStore(seed).write("raw_observations", _raw(start="2026-10-01", hours=5))
    store.push(buffer, seeds=(seed,))
    assert len(store.read_group("raw_observations")) == 6              # not used a second time


def test_the_champion_bundle_is_pushed_once_and_stale_files_are_removed(tmp_path):
    hub = FakeHub()
    hub.files["models/old_model.joblib"] = b"stale"
    store = hf_store.HfStore(api=hub, repo="o/r")
    models = _models(tmp_path)
    first = store.push(tmp_path / "none", models_dir=models)
    assert first["models"].startswith("pushed 2 file(s)") and "models/old_model.joblib" not in hub.files
    assert {"models/registry.json", "models/lahore_aqi.joblib", "models/bundle.sha256"} <= set(hub.files)
    again = store.push(tmp_path / "none", models_dir=models)
    assert again["models"] == "unchanged" and again["commit"] is None
    (models / "lahore_aqi.joblib").write_text("b")
    assert store.push(tmp_path / "none", models_dir=models)["models"].startswith("pushed 2 file(s)")


def test_champions_restore_from_the_hub_and_match(tmp_path):
    hub = FakeHub()
    store = hf_store.HfStore(api=hub, repo="o/r")
    models = _models(tmp_path)
    store.push(tmp_path / "none", models_dir=models)
    target = tmp_path / "restored"
    assert store.restore_models(target) == "restored"
    assert model_store.bundle_digest(target) == model_store.bundle_digest(models)


def test_a_damaged_bundle_is_not_restored_and_an_empty_hub_is_missing(tmp_path):
    hub = FakeHub()
    store = hf_store.HfStore(api=hub, repo="o/r")
    assert store.restore_models(tmp_path / "x") == "missing"
    store.push(tmp_path / "none", models_dir=_models(tmp_path))
    hub.files["models/lahore_aqi.joblib"] = b"tampered"
    target = tmp_path / "restored"
    assert store.restore_models(target) == "error"
    assert not target.exists()                                  # nothing was written


def test_a_failed_commit_is_retried_from_the_hubs_current_state(tmp_path):
    hub = FakeHub()
    hub.fail_commits = 2
    store = hf_store.HfStore(api=hub, repo="o/r")
    result = store.push(_buffer(tmp_path, raw_observations=_raw()))
    assert result["commit"] == "c1" and len(hub.commits) == 1


def test_a_push_that_keeps_failing_raises_without_the_token(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    hub = FakeHub()
    hub.fail_commits = 99

    def boom(**kwargs):
        raise OSError("401 for hf_secret_value")
    hub.create_commit = boom
    with pytest.raises(RuntimeError) as err:
        hf_store.HfStore(api=hub, repo="o/r").push(_buffer(tmp_path, raw_observations=_raw()))
    assert "hf_secret_value" not in str(err.value) and "***" in str(err.value)


# --- the command: no token, warnings and the streak --------------------------------------------

def _args(tmp_path, **extra):
    base = {"buffer": tmp_path / "buffer", "seed": [], "models": tmp_path / "models",
            "no_models": True, "expect_no_change": False, "cloud": [], "snapshot": None}
    return argparse.Namespace(**{**base, **extra})


def test_without_a_token_the_push_is_skipped_with_a_warning(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(hf_store, "HfStore", lambda *a, **k: pytest.fail("must not connect"))
    assert hf_sync.push(_args(tmp_path)) == 0
    assert "::warning title=Hugging Face push skipped" in capsys.readouterr().out


def _failing(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(hf_sync, "_status_path", lambda: tmp_path / "hf_status.json")

    class Broken:
        def push(self, *a, **k):
            raise RuntimeError("hub down")
    monkeypatch.setattr(hf_store, "HfStore", lambda *a, **k: Broken())


def test_a_hub_failure_warns_and_does_not_fail_the_run(tmp_path, monkeypatch, capsys):
    _failing(monkeypatch, tmp_path)
    assert hf_sync.push(_args(tmp_path)) == 0
    assert "::warning title=Hugging Face push failed" in capsys.readouterr().out
    assert cloud_status.read(tmp_path / "hf_status.json")["consecutive_failures"] == 1


def test_a_lasting_hub_outage_or_strict_mode_fails_the_run(tmp_path, monkeypatch):
    _failing(monkeypatch, tmp_path)
    for _ in range(settings.CLOUD_FAIL_ESCALATE_AFTER - 1):
        assert hf_sync.push(_args(tmp_path)) == 0
    assert hf_sync.push(_args(tmp_path)) == 1
    monkeypatch.setattr(hf_sync, "_status_path", lambda: tmp_path / "fresh.json")
    monkeypatch.setenv("HF_STRICT", "1")
    assert hf_sync.push(_args(tmp_path)) == 1


def test_the_expect_no_change_check_fails_when_a_commit_is_made(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(hf_sync, "_status_path", lambda: tmp_path / "s.json")

    class Pushes:
        def push(self, *a, **k):
            return {"groups": {}, "models": "unchanged", "commit": "abc"}
    monkeypatch.setattr(hf_store, "HfStore", lambda *a, **k: Pushes())
    assert hf_sync.push(_args(tmp_path, expect_no_change=True)) == 1
    assert hf_sync.push(_args(tmp_path)) == 0


# --- the champion restore path -------------------------------------------------------------------

class _Hub:
    def __init__(self, outcome):
        self.outcome = outcome

    def restore_models(self, models_dir):
        return self.outcome


@pytest.mark.parametrize("hopsworks", ["offline", "error"])
def test_champions_fall_back_to_the_hub_when_hopsworks_is_unavailable(monkeypatch, tmp_path,
                                                                      hopsworks):
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(model_store, "_load_from_hopsworks", lambda d: hopsworks)
    monkeypatch.setattr(hf_store, "HfStore", lambda *a, **k: _Hub("restored"))
    assert model_store.load(tmp_path) == "restored_fallback"


def test_the_fallback_is_not_used_when_hopsworks_answered_or_there_is_no_token(monkeypatch,
                                                                              tmp_path):
    monkeypatch.setattr(hf_store, "HfStore", lambda *a, **k: pytest.fail("must not be asked"))
    monkeypatch.setenv("HF_TOKEN", "t")
    for answered in ("restored", "missing"):
        monkeypatch.setattr(model_store, "_load_from_hopsworks", lambda d, a=answered: a)
        assert model_store.load(tmp_path) == answered
    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setattr(model_store, "_load_from_hopsworks", lambda d: "offline")
    assert model_store.load(tmp_path) == "offline"


def test_a_hub_with_no_bundle_or_an_error_leaves_the_hopsworks_outcome(monkeypatch, tmp_path):
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(model_store, "_load_from_hopsworks", lambda d: "error")
    monkeypatch.setattr(hf_store, "HfStore", lambda *a, **k: _Hub("missing"))
    assert model_store.load(tmp_path) == "error"

    def broken(*a, **k):
        raise OSError("hub down")
    monkeypatch.setattr(hf_store, "HfStore", broken)
    assert model_store.load(tmp_path) == "error"


# --- the token ----------------------------------------------------------------------------------

def test_the_token_is_read_only_from_the_environment(monkeypatch):
    assert hf_store.token() is None and not hf_store.enabled()
    monkeypatch.setenv("HF_TOKEN", "abc")
    assert hf_store.token() == "abc" and hf_store.scrub("sent abc") == "sent ***"


def test_no_token_value_is_written_into_the_repository():
    pattern = re.compile(r"hf_[A-Za-z0-9]{20,}")
    for folder in ("src", "tests", ".github", "docs"):
        for path in (ROOT / folder).rglob("*"):
            if path.is_file() and path.suffix in {".py", ".yml", ".md", ".txt", ".json"}:
                assert not pattern.search(path.read_text(errors="ignore")), path


def _workflow(name):
    import yaml
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text())


def _steps(name):
    doc = _workflow(name)
    return next(iter(doc["jobs"].values()))["steps"]


def test_every_use_of_the_token_in_a_workflow_is_the_secret():
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        lines = [ln.strip() for ln in path.read_text().splitlines()
                 if "HF_TOKEN" in ln and not ln.strip().startswith("#")]
        assert all(ln == "HF_TOKEN: ${{ secrets.HF_TOKEN }}" for ln in lines), path.name


def test_the_hourly_run_copies_to_the_hub_without_being_able_to_fail():
    steps = _steps("hourly.yml")
    names = [s.get("name", "") for s in steps]
    copy = steps[next(i for i, n in enumerate(names) if "Hugging Face" in n)]
    assert copy["continue-on-error"] is True and copy["timeout-minutes"] <= 10
    assert "hf_sync push" in copy["run"]
    order = {n: i for i, n in enumerate(names)}
    assert order["Run the agent graph"] < order[copy["name"]] < order[
        "Upload local buffer as a safety mirror"]                  # after the agents, in the artifact
    with_token = [s["name"] for s in steps if "HF_TOKEN" in (s.get("env") or {})]
    assert with_token == ["Run the agent graph", copy["name"]]     # the restore and the copy only


def test_training_restores_with_the_fallback_and_copies_training_features():
    steps = _steps("training_pipeline.yml")
    train = next(s for s in steps if s.get("name") == "Run training pipeline")
    assert "HF_TOKEN" in train["env"]
    copy = next(s for s in steps if "Hugging Face" in s.get("name", ""))
    assert copy["continue-on-error"] is True and "--cloud training_features" in copy["run"]
    assert [s["name"] for s in steps if "HF_TOKEN" in (s.get("env") or {})] == [
        "Run training pipeline", copy["name"]]


def test_the_check_workflow_has_no_branch_trigger_but_a_daily_safety_sync():
    triggers = _workflow("hf_sync.yml").get("on") or _workflow("hf_sync.yml").get(True)
    assert "push" not in triggers and "workflow_dispatch" in triggers and "schedule" in triggers
    text = (ROOT / ".github" / "workflows" / "hf_sync.yml").read_text()
    assert "hf_sync push" in text and "--expect-no-change" in text


def test_a_group_read_from_the_cloud_is_merged_after_the_buffer(tmp_path):
    hub = FakeHub()
    store = hf_store.HfStore(api=hub, repo="o/r")
    cloud = tmp_path / "cloud"
    LocalStore(cloud).write("training_features", _raw(hours=5))
    result = store.push(tmp_path / "no_local_buffer", extra=(cloud,))
    assert result["groups"]["training_features"]["rows_after"] == 5
    assert store.push(tmp_path / "no_local_buffer", extra=(cloud,))["commit"] is None


def test_the_cloud_option_reads_whole_groups_and_skips_when_hopsworks_is_away(tmp_path,
                                                                            monkeypatch, capsys):
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(hf_sync, "_status_path", lambda: tmp_path / "s.json")
    seen = {}

    class Hub:
        def push(self, buffer, seeds, models, extra):
            seen["extra"] = extra
            return {"groups": {}, "models": "not pushed", "commit": None}
    monkeypatch.setattr(hf_store, "HfStore", lambda *a, **k: Hub())

    class Away:
        cloud_available = False
    monkeypatch.setattr("agentweather.store.feature_store.FeatureStore", lambda: Away())
    assert hf_sync.push(_args(tmp_path, cloud=["training_features"])) == 0
    assert seen["extra"] == () and "Hopsworks is not reachable" in capsys.readouterr().out

    class Frame:
        def read(self):
            return _raw(hours=2)

    class Here:
        cloud_available = True

        class fs:
            @staticmethod
            def get_feature_group(name, version):
                return Frame()
    monkeypatch.setattr("agentweather.store.feature_store.FeatureStore", lambda: Here())
    hf_sync.push(_args(tmp_path, cloud=["training_features"]))
    assert len(seen["extra"]) == 1


def test_the_snapshot_is_stamped_with_the_copys_status(tmp_path, monkeypatch):
    import json
    monkeypatch.setenv("HF_TOKEN", "t")
    monkeypatch.setattr(hf_sync, "_status_path", lambda: tmp_path / "hf_status.json")

    class Hub:
        def push(self, *a, **k):
            return {"groups": {}, "models": "unchanged", "commit": None}
    monkeypatch.setattr(hf_store, "HfStore", lambda *a, **k: Hub())
    snap = tmp_path / "snap.json"
    snap.write_text(json.dumps({"forecasts": {}}))
    hf_sync.push(_args(tmp_path, snapshot=snap))
    stamped = json.loads(snap.read_text())
    assert stamped["forecasts"] == {} and stamped["hf_status"]["consecutive_failures"] == 0
    assert stamped["hf_status"]["last_ok_at"]
    _failing(monkeypatch, tmp_path)
    hf_sync.push(_args(tmp_path, snapshot=snap))
    assert json.loads(snap.read_text())["hf_status"]["consecutive_failures"] == 1
