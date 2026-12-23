"""Training-data sourcing, freshness and model-store fallback checks (offline)."""

import json

import numpy as np
import pandas as pd
import pytest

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

    def __init__(self, frame, groups=None):
        self._frame = frame
        self._groups = groups or {}
        self.writes = {}

    def read(self, name):
        if name in self._groups:
            return self._groups[name]
        return None if name == settings.FG_TRAINING else self._frame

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


# --- engineered features and targets come from the store ----------------------------

@pytest.fixture(autouse=False)
def offline(monkeypatch):
    """Enough history that nothing regenerates, and a backfill that fails the test if called."""
    monkeypatch.setattr(training_data, "MIN_RAW_ROWS_PER_CITY", 100)

    def no_backfill(*args, **kwargs):
        raise AssertionError("the backfill must not run in this test")

    monkeypatch.setattr(training_data.backfill, "run_backfill", no_backfill)


def _walk_raw(city: str, seed: int, hours: int = 900) -> pd.DataFrame:
    """Hourly raw rows with gaps and an invalid value, ending at the current hour."""
    rng = np.random.default_rng(seed)
    idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"), periods=hours, freq="h")
    data = {"timestamp": idx, "city": city}
    for metric in settings.TARGET_METRICS:
        data[metric] = 20 + np.cumsum(rng.normal(0, 0.4, hours))
        data[f"{metric}_source"] = "openmeteo_forecast"
    frame = pd.DataFrame(data)
    frame["humidity"] = frame["humidity"].clip(0, 100)
    frame["wind_direction"] = frame["wind_direction"] % 360
    frame.loc[[100, 101, 102, 103, 104, 105, 400, 401], "temperature"] = np.nan   # gaps
    frame.loc[600, "humidity"] = 999.0                                            # invalid
    return frame


def _both_cities() -> pd.DataFrame:
    return pd.concat([_walk_raw("islamabad", 0), _walk_raw("lahore", 1)], ignore_index=True)


def _same(a: pd.DataFrame, b: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b[a.columns].reset_index(drop=True),
                                  check_dtype=False, check_exact=False)


def _city(raw: pd.DataFrame, city: str) -> pd.DataFrame:
    return raw[raw["city"] == city]


def test_first_run_rebuilds_from_raw_and_publishes_the_engineered_rows(offline):
    raw = _both_cities()
    store = _FakeStore(raw)
    frames, report = training_data.load_city_training_frames(store=store)
    for city in ("islamabad", "lahore"):
        _same(frames[city], training_data.build_features(_city(raw, city), with_targets=True))
    assert report["features"] == {"islamabad": "rebuilt", "lahore": "rebuilt"}
    assert len(store.writes[settings.FG_TRAINING]) == len(frames["lahore"])   # last write


def test_stored_features_plus_a_recomputed_tail_equal_a_full_rebuild(offline):
    raw = _both_cities()
    isb = _city(raw, "islamabad")
    # The previous run saw the first 800 hours; its newest rows had no target yet.
    earlier = training_data.build_features(isb.iloc[:800], with_targets=True)
    store = _FakeStore(raw, {settings.FG_TRAINING: earlier})
    frames, report = training_data.load_city_training_frames(store=store)

    full = training_data.build_features(isb, with_targets=True)
    _same(frames["islamabad"], full)                       # identical, features and targets
    assert report["features"] == {"islamabad": "stored+tail", "lahore": "rebuilt"}
    # rows that had no target last time have one now
    assert frames["islamabad"].iloc[790:800]["target_temperature"].notna().any()


def test_only_the_refreshed_tail_is_written_back_when_stored_rows_are_reused(offline):
    raw = _both_cities()
    earlier = training_data.build_features(_city(raw, "islamabad").iloc[:800], with_targets=True)
    written = []

    class Recording(_FakeStore):
        def write(self, name, frame, description=""):
            written.append((name, frame["city"].iloc[0], len(frame)))
            return len(frame)

    training_data.load_city_training_frames(
        store=Recording(raw, {settings.FG_TRAINING: earlier}))
    sizes = {city: n for name, city, n in written if name == settings.FG_TRAINING}
    assert sizes["islamabad"] < 400 < sizes["lahore"]      # a tail, against a full publish


def test_stored_rows_that_do_not_line_up_with_raw_are_rebuilt(offline):
    raw = _both_cities()
    isb = _city(raw, "islamabad")
    earlier = training_data.build_features(isb.iloc[:800], with_targets=True)
    full = training_data.build_features(isb, with_targets=True)

    holed = earlier.drop(index=[50, 51, 52])               # a gap in the stored hours
    out, report = training_data.load_city_training_frames(
        store=_FakeStore(raw, {settings.FG_TRAINING: holed}))
    _same(out["islamabad"], full)
    assert report["features"]["islamabad"] == "rebuilt"

    renamed = earlier.rename(columns={"temperature_lag1": "temp_lag_1"})   # schema changed
    out, report = training_data.load_city_training_frames(
        store=_FakeStore(raw, {settings.FG_TRAINING: renamed}))
    _same(out["islamabad"], full)
    assert report["features"]["islamabad"] == "rebuilt"


def test_a_failed_write_back_does_not_fail_training(offline):
    store = _FakeStore(_both_cities())

    def broken(name, frame, description=""):
        raise OSError("quota")

    store.write = broken
    frames, _ = training_data.load_city_training_frames(store=store)
    assert not frames["islamabad"].empty


# --- the model registry gets a new version only when a champion changes ------------

def _published_at(models_dir, days_ago):
    stamp = (pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days_ago)).isoformat()
    (models_dir / model_store.PUBLISHED_FILE).write_text(json.dumps({"published_at": stamp}))


def test_publish_decision_rules(tmp_path):
    decide = training_pipeline._should_publish
    assert decide("missing", [], [], tmp_path)[0] is True                  # no bundle yet
    assert decide("restored", ["islamabad/aqi"], [], tmp_path)[0] is True  # a champion changed
    assert decide("restored", [], [], tmp_path) == (False, "no champion changed")
    # Re-fitted champions alone wait for the weekly refresh.
    _published_at(tmp_path, days_ago=2)
    assert decide("restored", [], ["lahore/aqi"], tmp_path)[0] is False
    _published_at(tmp_path, days_ago=8)
    assert decide("restored", [], ["lahore/aqi"], tmp_path)[0] is True


def _run_with_results(tmp_path, monkeypatch, results, registered):
    """Run training with canned per-target results; returns whether a version was published."""
    frame = pd.DataFrame({"city": ["islamabad"], "timestamp": [pd.Timestamp("2026-01-01", tz="UTC")]})
    monkeypatch.setattr(training_pipeline.training_data, "load_city_training_frames",
                        lambda *_a, **_k: ({"islamabad": frame}, {"stale": False}))
    monkeypatch.setattr(training_pipeline.model_store, "load", lambda *_a, **_k: "restored")
    monkeypatch.setattr(training_pipeline.registry, "champion_entry",
                        lambda city, metric, *a, **k: registered.get(metric))
    monkeypatch.setattr(training_pipeline, "_save_champion", lambda *a, **k: None)
    monkeypatch.setattr(training_pipeline, "evaluate_city_metric",
                        lambda frame, metric, champion: results.get(metric))
    saved = []
    monkeypatch.setattr(training_pipeline.model_store, "save",
                        lambda *a, **k: saved.append(1) or True)
    models = tmp_path / "m"
    models.mkdir(exist_ok=True)
    for metric, entry in registered.items():              # the registered artifacts exist
        (models / f"islamabad__{metric}__{entry['model']}.joblib").write_bytes(b"0")
    _report, info, ok = training_pipeline.run(models_dir=models, reports_dir=tmp_path / "r")
    return bool(saved), info["registry"], ok


def _result(best, promote):
    row = {"city": "islamabad", "metric": "x", "model": best, "family": "classical", "rmse": 1.0,
           "mae": 1.0, "r2": 0.5, "circular": False, "baseline_rmse": 2.0,
           "climatology_rmse": 2.0, "is_best": True, "beats_baseline": True,
           "beats_climatology": True, "low_skill": False}
    return {"rows": [row], "best_name": best, "production": object(), "promote": promote,
            "chal_rmse": 1.0, "base_rmse": 2.0}


def test_a_refit_of_an_unchanged_champion_does_not_create_a_registry_version(tmp_path, monkeypatch):
    registered = {"aqi": {"model": "ridge", "rmse": 1.0}}
    (tmp_path / "m").mkdir()
    _published_at(tmp_path / "m", days_ago=1)                  # the bundle was published yesterday
    published, why, ok = _run_with_results(
        tmp_path, monkeypatch, {"aqi": _result("ridge", promote=True)}, registered)
    assert ok and not published and "no champion changed" in why


def test_an_unknown_publish_age_publishes_once_to_start_the_clock(tmp_path, monkeypatch):
    registered = {"aqi": {"model": "ridge", "rmse": 1.0}}      # no published.json yet
    published, why, _ok = _run_with_results(
        tmp_path, monkeypatch, {"aqi": _result("ridge", promote=True)}, registered)
    assert published and "weekly refresh" in why


def test_a_champion_that_switches_family_is_published(tmp_path, monkeypatch):
    registered = {"aqi": {"model": "ridge", "rmse": 1.0}}
    published, why, ok = _run_with_results(
        tmp_path, monkeypatch, {"aqi": _result("random_forest", promote=True)}, registered)
    assert ok and published and "islamabad/aqi" in why


def test_nothing_promoted_means_nothing_published(tmp_path, monkeypatch):
    registered = {"aqi": {"model": "ridge", "rmse": 1.0}}
    published, _why, _ok = _run_with_results(
        tmp_path, monkeypatch, {"aqi": _result("ridge", promote=False)}, registered)
    assert not published


# --- old registry versions are pruned -------------------------------------------------

class _Version:
    def __init__(self, version, fail=False):
        self.version, self._fail, self.deleted = version, fail, False

    def delete(self):
        if self._fail:
            raise RuntimeError("denied")
        self.deleted = True


class _Registry:
    def __init__(self, versions):
        self.versions = versions
        self.python = self

    def get_models(self, name):
        return self.versions

    def create_model(self, name, description):
        return type("M", (), {"save": lambda self, path: None})()

    def get_model_registry(self):
        return self


def test_prune_keeps_the_newest_versions_and_survives_a_failed_delete():
    versions = [_Version(v) for v in (1, 2, 3, 4, 5)]
    versions[0] = _Version(1, fail=True)
    assert model_store.prune(_Registry(versions), keep=3) == 1        # v2 deleted, v1 refused
    assert [v.deleted for v in versions] == [False, True, False, False, False]


def test_save_stamps_the_bundle_and_prunes(tmp_path, monkeypatch):
    (tmp_path / "islamabad__aqi__ridge.joblib").write_bytes(b"0")
    versions = [_Version(v) for v in range(1, 6)]
    monkeypatch.setattr(model_store.hopsworks_client, "connect", lambda: _Registry(versions))
    assert model_store.save(tmp_path) is True
    assert model_store.published_age_days(tmp_path) < 0.01
    assert sum(v.deleted for v in versions) == 2                      # v1, v2 pruned


def test_a_failed_publish_does_not_leave_a_false_stamp(tmp_path, monkeypatch):
    (tmp_path / "islamabad__aqi__ridge.joblib").write_bytes(b"0")

    class Broken(_Registry):
        def create_model(self, name, description):
            raise RuntimeError("quota")

    monkeypatch.setattr(model_store.hopsworks_client, "connect", lambda: Broken([]))
    assert model_store.save(tmp_path) is False
    assert model_store.published_age_days(tmp_path) is None
