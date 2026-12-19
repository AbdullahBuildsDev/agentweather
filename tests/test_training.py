"""Training-data sourcing, freshness and model-store fallback checks (offline)."""

import pandas as pd

from agentweather.config import settings
from agentweather.pipelines import training_data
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
    def __init__(self, frame):
        self._frame = frame

    def read(self, name):
        return self._frame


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
    frames, _ = training_data.load_city_training_frames(store=_FakeStore(None))
    assert "islamabad" in frames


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
