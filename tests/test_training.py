"""Training-data sourcing, freshness and model-store fallback checks (offline)."""

import pandas as pd

from agentweather.config import settings
from agentweather.pipelines import bootstrap, training_data, training_pipeline
from agentweather.store import model_store


def _raw(rows_per_city: int = 400) -> pd.DataFrame:
    now = pd.Timestamp.now(tz="UTC").floor("h")
    frames = []
    for city in ("islamabad", "lahore"):
        idx = pd.date_range(end=now, periods=rows_per_city, freq="h")
        data = {"timestamp": idx, "city": city}
        for metric in settings.TARGET_METRICS:
            data[metric] = 1.0
        data["wind_direction"] = 45.0
        frames.append(pd.DataFrame(data))
    return pd.concat(frames, ignore_index=True)


class _FakeStore:
    cloud_expected = False
    cloud_available = False

    def __init__(self, frame):
        self._frame = frame
        self.writes = {}

    def read(self, name):
        return self._frame

    def write(self, name, frame, description=""):
        self.writes[name] = frame
        return len(frame)


def test_load_uses_store_data_and_builds_targets_per_city(monkeypatch):
    monkeypatch.setattr(training_data, "MIN_RAW_ROWS_PER_CITY", 100)
    frames, report = training_data.load_city_training_frames(store=_FakeStore(_raw()))
    assert set(frames) == {"islamabad", "lahore"}
    assert "target_temperature" in frames["islamabad"].columns
    assert report["stale"] is False


def test_regenerates_from_backfill_when_store_is_empty(monkeypatch):
    monkeypatch.setattr(training_data.backfill, "run_backfill", dict)
    monkeypatch.setattr(training_data, "_read_local_raw", lambda: _raw())
    monkeypatch.setattr(training_data, "MIN_RAW_ROWS_PER_CITY", 100)
    store = _FakeStore(None)
    frames, _ = training_data.load_city_training_frames(store=store)
    assert "islamabad" in frames
    # the regenerated backfill is seeded into the raw group so the loop connects
    assert settings.FG_RAW in store.writes


def test_regenerates_when_a_city_has_too_little_history(monkeypatch):
    thin = _raw(rows_per_city=50)   # below the per-city minimum -> must regenerate
    calls = {"backfill": 0}

    def fake_backfill():
        calls["backfill"] += 1
        return {}

    monkeypatch.setattr(training_data.backfill, "run_backfill", fake_backfill)
    monkeypatch.setattr(training_data, "_read_local_raw", lambda: _raw())
    training_data.load_city_training_frames(store=_FakeStore(thin))
    assert calls["backfill"] == 1


def test_bootstrap_seeds_the_raw_group_from_the_backfill(monkeypatch, tmp_path):
    monkeypatch.setattr(bootstrap.settings, "RAW_DIR", tmp_path)
    monkeypatch.setattr(bootstrap.backfill, "run_backfill", dict)
    full = _raw(rows_per_city=10)
    for city in ("islamabad", "lahore"):
        full[full["city"] == city].to_parquet(tmp_path / f"{city}.parquet")
    store = _FakeStore(None)
    rows = bootstrap.run_bootstrap(store=store)
    assert rows == 20
    assert settings.FG_RAW in store.writes


def test_bootstrap_fails_loud_when_the_backfill_is_empty(monkeypatch, tmp_path):
    monkeypatch.setattr(bootstrap.settings, "RAW_DIR", tmp_path)   # no parquet files written
    monkeypatch.setattr(bootstrap.backfill, "run_backfill", dict)
    try:
        bootstrap.run_bootstrap(store=_FakeStore(None))
        raise AssertionError("expected a failure on an empty backfill")
    except RuntimeError:
        pass


def test_freshness_report_flags_stale_data():
    old = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=30)
    report = training_data._freshness_report(pd.DataFrame({"timestamp": [old]}))
    assert report["stale"] is True


def test_model_store_save_is_a_noop_without_artifacts(tmp_path):
    assert model_store.save(tmp_path) is False


def test_model_store_save_returns_false_when_cloud_unreachable(tmp_path, monkeypatch):
    (tmp_path / "isb__temperature__ridge.joblib").write_bytes(b"0")
    monkeypatch.setattr(model_store.hopsworks_client, "connect", lambda: None)
    assert model_store.save(tmp_path) is False


def _run_with_restore(tmp_path, monkeypatch, status):
    monkeypatch.setattr(training_pipeline.training_data, "load_city_training_frames",
                        lambda *_a, **_k: ({}, {"stale": False, "newest": "n", "age_days": 0}))
    monkeypatch.setattr(training_pipeline.model_store, "load", lambda *_a, **_k: status)
    saved = {"called": False}
    monkeypatch.setattr(training_pipeline.model_store, "save",
                        lambda *_a, **_k: saved.__setitem__("called", True) or True)
    _report, _fresh, publish_ok = training_pipeline.run(
        models_dir=tmp_path / "m", reports_dir=tmp_path / "r")
    return publish_ok, saved["called"]


def test_run_skips_cloud_publish_when_an_existing_bundle_cannot_be_restored(tmp_path, monkeypatch):
    # A bundle exists but the restore failed: publishing now would push only this run's
    # targets, so the run must skip the push and signal failure instead of overwriting it.
    publish_ok, saved = _run_with_restore(tmp_path, monkeypatch, "error")
    assert publish_ok is False
    assert saved is False


def test_run_publishes_on_first_run_bootstrap(tmp_path, monkeypatch):
    # No bundle exists yet ("missing"): the run must publish so the loop is never stuck
    # waiting for a bundle that only a publish can create.
    publish_ok, saved = _run_with_restore(tmp_path, monkeypatch, "missing")
    assert publish_ok is True
    assert saved is True
