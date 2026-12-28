"""Hopsworks decoupling: the hourly run writes locally, a periodic sync upserts to the cloud."""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

from agentweather.agents import forecast_agent
from agentweather.config import settings
from agentweather.pipelines import feature_pipeline, hopsworks_sync
from agentweather.store import cloud_status
from agentweather.store.feature_store import FeatureStore, batch_mode, union_frames
from agentweather.store.local_store import LocalStore

ROOT = Path(__file__).resolve().parents[1]
NOW = pd.Timestamp("2026-12-28 18:00", tz="UTC")


def _rows(city="lahore", end=NOW, hours=6, value=1.0, tz="UTC"):
    stamps = pd.date_range(end=end, periods=hours, freq="h", tz=tz)
    return pd.DataFrame({"city": city, "timestamp": stamps, "temperature": value,
                         "temperature_lag24": value})


class FakeGroup:
    def __init__(self, cloud, name):
        self.cloud, self.name, self.features = cloud, name, []

    def read(self):
        self.cloud.attempts.append(self.name)
        if self.cloud.read_fails:
            raise OSError("query service down")
        self.cloud.reads.append(self.name)
        return self.cloud.groups.get(self.name, pd.DataFrame()).copy()

    def select(self, columns):
        group = self

        class Query:
            @staticmethod
            def read():
                return group.read()[columns]
        return Query()

    def insert(self, frame, write_options=None):
        if self.cloud.insert_fails:
            raise RuntimeError("Object at location _delta_log/1.json not found")
        held = self.cloud.groups.get(self.name)
        merged = frame if held is None else pd.concat([held, frame])
        self.cloud.groups[self.name] = (merged.drop_duplicates(["city", "timestamp"], keep="last")
                                        .reset_index(drop=True))
        self.cloud.inserts.append((self.name, len(frame)))


class FakeCloud:
    def __init__(self, **groups):
        self.groups = dict(groups)
        self.reads, self.attempts, self.inserts = [], [], []
        self.read_fails = self.insert_fails = False

    def get_feature_group(self, name, version):
        return FakeGroup(self, name)

    def get_or_create_feature_group(self, **kwargs):
        return FakeGroup(self, kwargs["name"])


def _store(tmp_path, monkeypatch, cloud=None, mode="batch"):
    if mode:
        monkeypatch.setenv("HOPSWORKS_WRITE_MODE", mode)
    else:
        monkeypatch.delenv("HOPSWORKS_WRITE_MODE", raising=False)
    monkeypatch.setattr("agentweather.store.feature_store.time.sleep", lambda s: None)
    store = FeatureStore(use_cloud=False)
    store.local = LocalStore(tmp_path / "buffer")
    store.fs = cloud
    return store


# --- writes -------------------------------------------------------------------------------------

def test_in_batch_mode_a_write_stays_local_and_never_touches_the_cloud(tmp_path, monkeypatch):
    cloud = FakeCloud()
    store = _store(tmp_path, monkeypatch, cloud)
    store.write(settings.FG_RAW, _rows())
    assert cloud.inserts == [] and store.cloud_write_failed is False
    assert len(store.local.read(settings.FG_RAW)) == 6


def test_by_default_a_write_still_goes_to_the_cloud_at_once(tmp_path, monkeypatch):
    cloud = FakeCloud()
    store = _store(tmp_path, monkeypatch, cloud, mode=None)
    store.write(settings.FG_RAW, _rows())
    assert cloud.inserts == [(settings.FG_RAW, 6)] and not batch_mode()


# --- reads: the forecast must see the newest live features ------------------------------------

def test_the_forecast_agent_reads_live_features_from_the_local_buffer_not_hopsworks(
        tmp_path, monkeypatch):
    """The cloud copy is hours behind in batch mode; the agents must not forecast from it."""
    stale = _rows(end=NOW - pd.Timedelta(hours=6), value=-99.0)
    cloud = FakeCloud(**{settings.FG_LIVE: stale})
    cloud.read_fails = True                       # any read of the cloud would raise
    store = _store(tmp_path, monkeypatch, cloud)
    store.write(settings.FG_LIVE, _rows(end=NOW, value=20.0))

    frames = forecast_agent.load_live_frames(store)
    live = frames["lahore"]
    assert pd.to_datetime(live["timestamp"], utc=True).max() == NOW
    assert (live["temperature"] > 0).all()                 # none of the stale -99 rows
    assert cloud.attempts == []                            # the cloud was not even asked

    seen = {}

    def capture(frame, key):
        seen[key] = frame
        return {"ok": key}
    monkeypatch.setattr(forecast_agent, "FeatureStore", lambda: store)
    monkeypatch.setattr(forecast_agent.inference, "forecast_city", capture)
    out = forecast_agent.forecast_node({})
    assert out["forecasts"] == {"lahore": {"ok": "lahore"}}
    assert pd.to_datetime(seen["lahore"]["timestamp"], utc=True).max() == NOW


def test_without_batch_mode_the_same_read_would_have_used_the_stale_cloud_copy(
        tmp_path, monkeypatch):
    stale = _rows(end=NOW - pd.Timedelta(hours=6), value=-99.0)
    store = _store(tmp_path, monkeypatch, FakeCloud(**{settings.FG_LIVE: stale}), mode=None)
    store.local.write(settings.FG_LIVE, _rows(end=NOW, value=20.0))
    live = forecast_agent.load_live_frames(store)["lahore"]
    assert (live["temperature"] == -99.0).all()     # why batch mode reads the buffer instead


def test_live_features_fall_back_to_the_cloud_only_when_the_buffer_is_empty(tmp_path, monkeypatch):
    cloud = FakeCloud(**{settings.FG_LIVE: _rows(value=5.0)})
    store = _store(tmp_path, monkeypatch, cloud)
    assert len(store.read(settings.FG_LIVE)) == 6 and cloud.reads == [settings.FG_LIVE]


def test_other_groups_are_the_cloud_history_merged_with_the_newest_local_rows(tmp_path,
                                                                             monkeypatch):
    old = _rows(end=NOW - pd.Timedelta(hours=10), hours=20, value=1.0)
    cloud = FakeCloud(**{settings.FG_RAW: old})
    store = _store(tmp_path, monkeypatch, cloud)
    store.local.write(settings.FG_RAW, _rows(end=NOW, hours=4, value=9.0))
    merged = store.read(settings.FG_RAW).sort_values("timestamp")
    assert len(merged) == 24
    assert pd.to_datetime(merged["timestamp"], utc=True).max() == NOW
    assert merged["temperature"].iloc[-1] == 9.0 and merged["temperature"].iloc[0] == 1.0
    assert not merged.duplicated(["city", "timestamp"]).any()


def test_a_cloud_read_failure_leaves_the_local_rows(tmp_path, monkeypatch):
    cloud = FakeCloud(**{settings.FG_RAW: _rows()})
    cloud.read_fails = True
    store = _store(tmp_path, monkeypatch, cloud)
    store.local.write(settings.FG_RAW, _rows(value=3.0))
    assert store.read(settings.FG_RAW)["temperature"].eq(3.0).all()


def test_the_union_handles_naive_cloud_timestamps_and_prefers_the_local_row():
    cloud = _rows(hours=3, value=1.0)
    cloud["timestamp"] = cloud["timestamp"].dt.tz_localize(None)         # a naive cloud column
    local = _rows(hours=2, value=2.0)
    merged = union_frames(cloud, local).sort_values("timestamp")
    assert len(merged) == 3 and merged["temperature"].tolist() == [1.0, 2.0, 2.0]


# --- the periodic sync ---------------------------------------------------------------------------

def _buffer(tmp_path, **groups):
    folder = tmp_path / "buffer"
    for name, frame in groups.items():
        LocalStore(folder).write(name, frame)
    return folder


def test_only_rows_newer_than_the_watermark_less_the_overlap_are_sent(tmp_path, monkeypatch):
    cloud = FakeCloud(**{settings.FG_RAW: _rows(end=NOW - pd.Timedelta(hours=100), hours=24)})
    store = _store(tmp_path, monkeypatch, cloud)
    buffer = _buffer(tmp_path, **{settings.FG_RAW: _rows(end=NOW, hours=200)})
    result = hopsworks_sync.sync(store, buffer, overlap_hours=2)
    sent = result["groups"][settings.FG_RAW]["sent"]
    assert sent == 102                      # the 100 hour gap and 2 hours of overlap, not all 200
    assert result["failed"] == {}


def test_the_first_sync_into_an_empty_group_sends_everything(tmp_path, monkeypatch):
    cloud = FakeCloud()
    store = _store(tmp_path, monkeypatch, cloud)
    result = hopsworks_sync.sync(store, _buffer(tmp_path, **{settings.FG_FORECASTS: _rows()}))
    assert result["groups"][settings.FG_FORECASTS]["sent"] == 6
    assert len(cloud.groups[settings.FG_FORECASTS]) == 6


def test_syncing_again_adds_no_rows_and_changes_nothing(tmp_path, monkeypatch):
    cloud = FakeCloud()
    store = _store(tmp_path, monkeypatch, cloud)
    buffer = _buffer(tmp_path, **{settings.FG_RAW: _rows(hours=30)})
    hopsworks_sync.sync(store, buffer)
    first = cloud.groups[settings.FG_RAW].sort_values("timestamp").reset_index(drop=True)
    again = hopsworks_sync.sync(store, buffer, overlap_hours=0)
    assert again["groups"][settings.FG_RAW]["sent"] == 0
    hopsworks_sync.sync(store, buffer)                      # with the default overlap re-sent
    second = cloud.groups[settings.FG_RAW].sort_values("timestamp").reset_index(drop=True)
    assert len(second) == 30 and second.equals(first)       # no duplicates, same content


def test_a_correction_inside_the_overlap_reaches_the_cloud(tmp_path, monkeypatch):
    cloud = FakeCloud()
    store = _store(tmp_path, monkeypatch, cloud)
    buffer = _buffer(tmp_path, **{settings.FG_RAW: _rows(hours=10, value=1.0)})
    hopsworks_sync.sync(store, buffer)
    LocalStore(buffer).write(settings.FG_RAW, _rows(hours=10, value=5.0))      # values revised
    hopsworks_sync.sync(store, buffer)
    assert cloud.groups[settings.FG_RAW]["temperature"].eq(5.0).all()


def test_a_failing_group_is_recorded_and_the_others_still_go_through(tmp_path, monkeypatch):
    cloud = FakeCloud()
    store = _store(tmp_path, monkeypatch, cloud)
    buffer = _buffer(tmp_path, **{settings.FG_RAW: _rows(), settings.FG_FORECASTS: _rows()})
    original = store.push_cloud

    def flaky(name, frame, description=""):
        if name == settings.FG_RAW:
            raise RuntimeError("storage error")
        original(name, frame, description)
    store.push_cloud = flaky
    result = hopsworks_sync.sync(store, buffer)
    assert list(result["failed"]) == [settings.FG_RAW]
    assert result["groups"][settings.FG_FORECASTS]["sent"] == 6


def _run_main(monkeypatch, tmp_path, store, argv_extra=()):
    status = tmp_path / "status.json"
    monkeypatch.setattr(hopsworks_sync, "FeatureStore", lambda: store)
    monkeypatch.setattr(sys, "argv", ["sync", "--buffer", str(tmp_path / "buffer"),
                                      "--status", str(status), *argv_extra])
    hopsworks_sync.main()
    return cloud_status.read(status)


def test_a_good_sync_records_what_it_sent_and_resets_the_failure_count(tmp_path, monkeypatch):
    cloud = FakeCloud()
    store = _store(tmp_path, monkeypatch, cloud)
    _buffer(tmp_path, **{settings.FG_RAW: _rows()})
    status_file = tmp_path / "status.json"
    status_file.write_text(json.dumps({"consecutive_failures": 3}))
    status = _run_main(monkeypatch, tmp_path, store)
    assert status["consecutive_failures"] == 0 and status["last_ok_at"]
    assert status["groups"][settings.FG_RAW]["sent"] == 6


def test_a_sync_that_cannot_log_in_warns_and_only_fails_the_run_after_a_streak(
        tmp_path, monkeypatch, capsys):
    store = _store(tmp_path, monkeypatch, None)
    _buffer(tmp_path, **{settings.FG_RAW: _rows()})
    for count in range(1, settings.CLOUD_FAIL_ESCALATE_AFTER):
        status = _run_main(monkeypatch, tmp_path, store)
        assert status["consecutive_failures"] == count
    assert "::warning title=Hopsworks sync failed" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, tmp_path, store)


# --- the hourly ingestion in batch mode ----------------------------------------------------------

def test_the_hourly_ingestion_in_batch_mode_does_not_connect_to_hopsworks(monkeypatch, capsys):
    monkeypatch.setenv("HOPSWORKS_WRITE_MODE", "batch")
    asked = {}

    class Local:
        cloud_available = False
        cloud_expected = True
        cloud_write_failed = False

        def write(self, name, frame, description=""):
            return len(frame)

    def make(use_cloud=True):
        asked["use_cloud"] = use_cloud
        return Local()
    monkeypatch.setattr(feature_pipeline, "FeatureStore", make)
    monkeypatch.setattr(feature_pipeline, "fetch_city_recent",
                        lambda city, hours: pd.DataFrame())
    with pytest.raises(SystemExit):                  # no data is still a failure, cloud or not
        feature_pipeline.main()
    assert asked["use_cloud"] is False
    assert "deferred to the periodic sync" in capsys.readouterr().out


# --- the workflows --------------------------------------------------------------------------------

def _workflow(name):
    import yaml
    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text())


def _steps(name):
    return next(iter(_workflow(name)["jobs"].values()))["steps"]


def test_only_the_hourly_ingest_and_agent_steps_run_in_batch_mode():
    for path in (ROOT / ".github" / "workflows").glob("*.yml"):
        carriers = [s["name"] for s in _steps(path.name)
                    if (s.get("env") or {}).get("HOPSWORKS_WRITE_MODE") == "batch"]
        if path.name == "hourly.yml":
            assert carriers == ["Ingest the latest observations", "Run the agent graph"]
        else:
            assert carriers == [], path.name


def test_the_sync_workflow_runs_every_three_hours_apart_from_the_hourly_job():
    doc = _workflow("hopsworks_sync.yml")
    triggers = doc.get("on") or doc.get(True)
    assert triggers["schedule"][0]["cron"].split()[1] == "*/3"
    text = (ROOT / ".github" / "workflows" / "hopsworks_sync.yml").read_text()
    assert "hopsworks_sync --status" in text and "hopsworks-sync-status" in text
    hourly = "\n".join(s.get("run", "") for s in _steps("hourly.yml"))
    assert "pipelines.hopsworks_sync" not in hourly        # the hourly job never runs the batch


def test_the_sync_workflow_has_no_branch_trigger_and_the_run_says_where_it_read_from(
        tmp_path, monkeypatch, caplog):
    triggers = _workflow("hopsworks_sync.yml").get("on") or _workflow("hopsworks_sync.yml").get(True)
    assert set(triggers) == {"schedule", "workflow_dispatch"}
    store = _store(tmp_path, monkeypatch, FakeCloud())
    store.local.write(settings.FG_LIVE, _rows())
    with caplog.at_level("INFO"):
        store.read(settings.FG_LIVE)
    assert "from the local buffer only (batch mode)" in caplog.text
