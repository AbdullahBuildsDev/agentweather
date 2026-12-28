"""The hourly ingestion: one insert per group, isolated cities, and loud failures."""

import numpy as np
import pandas as pd
import pytest

from agentweather.config import settings
from agentweather.pipelines import feature_pipeline


def _recent(city: str, hours: int) -> pd.DataFrame:
    idx = pd.date_range(end="2026-12-23 01:00", periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(len(city))
    data = {"timestamp": idx, "city": city}
    for metric in settings.TARGET_METRICS:
        data[metric] = 20 + rng.normal(0, 1, hours)
    data["wind_direction"] = rng.uniform(0, 360, hours)
    return pd.DataFrame(data)


class _Store:
    cloud_available = True
    cloud_expected = True
    cloud_write_failed = False

    def __init__(self, fail_on=None):
        self.writes = []
        self.fail_on = fail_on

    def write(self, name, frame, description=""):
        if name == self.fail_on:
            raise OSError("disk full")
        self.writes.append((name, frame))
        return len(frame)


@pytest.fixture
def pipeline(monkeypatch):
    def install(store, down=()):
        def fetch(city, hours):
            if city.key in down:
                return pd.DataFrame()
            return _recent(city.key, hours)

        monkeypatch.setattr(feature_pipeline, "FeatureStore", lambda **kwargs: store)
        monkeypatch.setattr(feature_pipeline, "fetch_city_recent", fetch)
        return store
    return install


def test_each_group_gets_one_insert_holding_every_city(pipeline):
    store = pipeline(_Store())
    summary = feature_pipeline.run()
    assert [name for name, _ in store.writes] == [settings.FG_RAW, settings.FG_LIVE]
    raw, live = (frame for _, frame in store.writes)
    assert set(raw["city"]) == set(live["city"]) == {"islamabad", "lahore"}
    assert summary["cities"] == {"islamabad": 48, "lahore": 48}
    assert set(summary["write_seconds"]) == {settings.FG_RAW, settings.FG_LIVE}
    assert summary["failed_cities"] == [] and summary["failed_writes"] == []


def test_only_fully_formed_rows_reach_the_live_group(pipeline):
    store = pipeline(_Store())
    feature_pipeline.run()
    live = dict(store.writes)[settings.FG_LIVE]
    assert len(live) == 2 * 48                                  # the warm-up rows are dropped
    assert live["temperature_lag24"].notna().all() and live["temperature_roll24_mean"].notna().all()


def test_a_city_that_cannot_be_fetched_does_not_stop_the_other(pipeline):
    store = pipeline(_Store(), down=("lahore",))
    summary = feature_pipeline.run()
    assert summary["failed_cities"] == ["lahore"] and summary["cities"] == {"islamabad": 48}
    assert set(dict(store.writes)[settings.FG_RAW]["city"]) == {"islamabad"}


def test_a_failed_write_is_recorded_and_the_other_group_still_goes_through(pipeline):
    store = pipeline(_Store(fail_on=settings.FG_RAW))
    summary = feature_pipeline.run()
    assert summary["failed_writes"] == [settings.FG_RAW]
    assert [name for name, _ in store.writes] == [settings.FG_LIVE]


def test_main_fails_loudly_when_nothing_could_be_stored(pipeline, capsys):
    pipeline(_Store(fail_on=settings.FG_LIVE))
    with pytest.raises(SystemExit) as exit_info:
        feature_pipeline.main()
    assert exit_info.value.code == 1
    assert "could not store: live_features" in capsys.readouterr().err
