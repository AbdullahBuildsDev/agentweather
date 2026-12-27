"""Statistics off, bounded insert retries, and a cloud failure that warns before it fails."""
import json

import pandas as pd
import pytest

from agentweather.config import settings
from agentweather.pipelines import disable_statistics, feature_pipeline
from agentweather.store import cloud_status
from agentweather.store.feature_store import FeatureStore, _is_transient


class _Group:
    def __init__(self, fail_times=0, message="Object at location _delta_log/1.json not found"):
        self.fail_times, self.message, self.calls, self.features = fail_times, message, 0, []

    def insert(self, frame, write_options=None):
        self.calls += 1
        if self.calls <= self.fail_times:
            raise RuntimeError(self.message)


class _Fs:
    def __init__(self, group):
        self.group, self.created_with = group, []

    def get_or_create_feature_group(self, **kwargs):
        self.created_with.append(kwargs)
        return self.group


def _store(tmp_path, group, monkeypatch):
    monkeypatch.setattr("agentweather.store.feature_store.time.sleep", lambda s: None)
    store = FeatureStore(use_cloud=False)
    store.local.root = tmp_path
    store.fs = _Fs(group)
    return store


def _frame():
    return pd.DataFrame({"city": ["lahore"], "timestamp": [pd.Timestamp("2026-12-27", tz="UTC")],
                         "aqi": [1.0]})


def test_groups_are_created_with_statistics_off(tmp_path, monkeypatch):
    store = _store(tmp_path, _Group(), monkeypatch)
    store.write("g", _frame())
    assert store.fs.created_with[0]["statistics_config"]["enabled"] is False


def test_a_brief_storage_error_is_retried_and_then_succeeds(tmp_path, monkeypatch):
    group = _Group(fail_times=2)
    store = _store(tmp_path, group, monkeypatch)
    store.write("g", _frame())
    assert group.calls == 3 and store.cloud_write_failed is False


def test_the_retries_are_bounded(tmp_path, monkeypatch):
    group = _Group(fail_times=99)
    store = _store(tmp_path, group, monkeypatch)
    store.write("g", _frame())
    assert group.calls == settings.CLOUD_INSERT_ATTEMPTS and store.cloud_write_failed is True
    assert store.local.read("g") is not None                     # the buffer kept the rows


def test_a_schema_mismatch_is_not_retried(tmp_path, monkeypatch):
    group = _Group(fail_times=99, message="Features are not compatible with Feature Group "
                                          "schema: - x has the wrong type")
    store = _store(tmp_path, group, monkeypatch)
    store.write("g", _frame())
    assert group.calls == 1 and store.cloud_write_failed is True
    assert not _is_transient(RuntimeError("has the wrong type"))


class _Summary:
    pass


def _main(monkeypatch, tmp_path, cloud_failed, strict=False):
    monkeypatch.setattr(cloud_status, "status_path", lambda: tmp_path / "cloud_status.json")
    monkeypatch.setattr(feature_pipeline, "run", lambda: {
        "cloud_available": True, "cloud_expected": True, "cities": {}, "failed_cities": [],
        "failed_writes": [], "write_seconds": {}, "cloud_write_failed": cloud_failed})
    if strict:
        monkeypatch.setenv("HOPSWORKS_STRICT", "1")
    else:
        monkeypatch.delenv("HOPSWORKS_STRICT", raising=False)
    feature_pipeline.main()


def test_a_cloud_write_failure_warns_but_does_not_fail_the_run(monkeypatch, tmp_path, capsys):
    _main(monkeypatch, tmp_path, cloud_failed=True)
    out = capsys.readouterr().out
    assert "::warning title=Hopsworks write failed" in out
    assert cloud_status.read()["consecutive_failures"] == 1


def test_a_lasting_outage_turns_the_run_red(monkeypatch, tmp_path):
    for _ in range(settings.CLOUD_FAIL_ESCALATE_AFTER - 1):
        _main(monkeypatch, tmp_path, cloud_failed=True)
    with pytest.raises(SystemExit):
        _main(monkeypatch, tmp_path, cloud_failed=True)


def test_a_good_run_resets_the_count(monkeypatch, tmp_path):
    _main(monkeypatch, tmp_path, cloud_failed=True)
    _main(monkeypatch, tmp_path, cloud_failed=False)
    assert cloud_status.read()["consecutive_failures"] == 0


def test_strict_mode_fails_at_once(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _main(monkeypatch, tmp_path, cloud_failed=True, strict=True)


def test_a_local_write_failure_still_fails_the_run(monkeypatch, tmp_path):
    monkeypatch.setattr(cloud_status, "status_path", lambda: tmp_path / "cloud_status.json")
    monkeypatch.setattr(feature_pipeline, "run", lambda: {
        "cloud_available": True, "cloud_expected": True, "cities": {}, "failed_cities": [],
        "failed_writes": ["raw_observations"], "write_seconds": {}, "cloud_write_failed": False})
    with pytest.raises(SystemExit):
        feature_pipeline.main()


class _Cfg:
    def __init__(self, enabled):
        self.enabled = enabled


class _MetaGroup:
    """Like the real group: assigning a dict to statistics_config converts it to a config."""

    def __init__(self, enabled, sticks=True):
        self._config, self.updated, self.sticks = _Cfg(enabled), False, sticks
        self._pending = None

    @property
    def statistics_config(self):
        return self._config

    @statistics_config.setter
    def statistics_config(self, value):
        self._pending = _Cfg(value["enabled"])

    def update_statistics_config(self):
        self.updated = True
        if self.sticks:
            self._config = self._pending


class _MetaFs:
    def __init__(self, groups):
        self.groups = groups

    def get_feature_group(self, name, version):
        if name not in self.groups:
            raise KeyError(name)
        return self.groups[name]


def test_existing_groups_are_switched_off_and_confirmed():
    fs = _MetaFs({"a": _MetaGroup(True), "b": _MetaGroup(False), "c": _MetaGroup(True, sticks=False)})
    out = disable_statistics.disable(fs, ("a", "b", "c", "d"))
    assert out == {"a": "turned off", "b": "already off", "c": "STILL ON",
                   "d": "not found (KeyError)"}
    assert not fs.groups["b"].updated


def test_a_dry_run_changes_nothing():
    fs = _MetaFs({"a": _MetaGroup(True)})
    assert disable_statistics.disable(fs, ("a",), dry_run=True) == {"a": "would turn off"}
    assert not fs.groups["a"].updated


def test_the_status_file_is_valid_json(monkeypatch, tmp_path):
    monkeypatch.setattr(cloud_status, "status_path", lambda: tmp_path / "s.json")
    cloud_status.record(False, "boom")
    assert json.loads((tmp_path / "s.json").read_text())["last_error"] == "boom"
