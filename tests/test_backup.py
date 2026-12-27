"""The data backup merges the hourly buffer, fills raw gaps and never loses rows."""
import pandas as pd
import pytest

from agentweather.config import settings
from agentweather.pipelines import backup
from agentweather.store.local_store import LocalStore


def _raw(city, start, hours):
    stamps = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    return pd.DataFrame({"city": city, "timestamp": stamps, "temperature": 10.0, "aqi": 100.0})


def test_missing_ranges_lists_each_run_of_absent_hours():
    frame = pd.concat([_raw("lahore", "2026-12-01 00:00", 3), _raw("lahore", "2026-12-01 06:00", 2),
                       _raw("lahore", "2026-12-01 10:00", 1)], ignore_index=True)
    runs = backup.missing_ranges(frame)["lahore"]
    assert [(a.hour, b.hour) for a, b in runs] == [(3, 5), (8, 9)]
    assert backup.missing_ranges(_raw("lahore", "2026-12-01", 5)) == {}


def test_the_buffer_is_merged_in_and_newer_rows_win(tmp_path):
    root, buffer = tmp_path / "backup", tmp_path / "buffer"
    LocalStore(root / backup.STORE_DIR).write(settings.FG_RAW, _raw("lahore", "2026-12-01", 3))
    newer = _raw("lahore", "2026-12-01 02:00", 3).assign(temperature=99.0)
    LocalStore(buffer).write(settings.FG_RAW, newer)
    result = backup.refresh(root, buffer_dir=buffer, fill=False, models=False)
    merged = LocalStore(root / backup.STORE_DIR).read(settings.FG_RAW).sort_values("timestamp")
    assert len(merged) == 5 and merged["temperature"].iloc[-1] == 99.0
    assert merged["temperature"].iloc[0] == 10.0
    assert result["before"][settings.FG_RAW] == 3 and result["after"][settings.FG_RAW] == 5


def test_a_gap_between_the_branch_and_the_buffer_is_filled_from_the_source(tmp_path, monkeypatch):
    root, buffer = tmp_path / "backup", tmp_path / "buffer"
    LocalStore(root / backup.STORE_DIR).write(settings.FG_RAW, _raw("lahore", "2026-12-01", 3))
    LocalStore(buffer).write(settings.FG_RAW, _raw("lahore", "2026-12-01 08:00", 2))
    asked = []

    def fake_fetch(city, start, end):
        asked.append((city.key, str(start), str(end)))
        return _raw(city.key, "2026-12-01", 24).assign(temperature=7.0)

    monkeypatch.setattr(backup, "fetch_city_history", fake_fetch)
    store = LocalStore(root / backup.STORE_DIR)
    backup.merge_buffer(store, buffer)
    added = backup.fill_raw_gaps(store, fetch=fake_fetch)
    rows = store.read(settings.FG_RAW).sort_values("timestamp")
    assert added == 5 and len(rows) == 10 and asked[0][0] == "lahore"
    assert rows["timestamp"].diff().dropna().eq(pd.Timedelta(hours=1)).all()     # no gaps left
    assert rows["temperature"].tolist().count(7.0) == 5      # only the missing hours were taken


def test_a_source_outage_leaves_the_gap_and_does_not_fail(tmp_path):
    store = LocalStore(tmp_path / "s")
    store.write(settings.FG_RAW, pd.concat([_raw("lahore", "2026-12-01", 2),
                                            _raw("lahore", "2026-12-01 06:00", 2)]))

    def broken(city, start, end):
        raise RuntimeError("source down")

    assert backup.fill_raw_gaps(store, fetch=broken) == 0
    assert len(store.read(settings.FG_RAW)) == 4


def test_the_fill_is_capped_per_run(tmp_path):
    store = LocalStore(tmp_path / "s")
    store.write(settings.FG_RAW, pd.concat([_raw("lahore", "2026-12-01", 1),
                                            _raw("lahore", "2026-12-03", 1)]))
    got = []

    def fetch(city, start, end):
        got.append((start, end))
        return _raw(city.key, "2026-12-01", 72)

    backup.fill_raw_gaps(store, fetch=fetch, limit=10)
    assert len(store.read(settings.FG_RAW)) == 2 + 10


def test_the_backup_refuses_to_lose_rows(tmp_path, monkeypatch):
    root = tmp_path / "backup"
    store = LocalStore(root / backup.STORE_DIR)
    store.write(settings.FG_RAW, _raw("lahore", "2026-12-01", 5))

    def lose_rows(target, buffer):
        _raw("lahore", "2026-12-01", 1).to_parquet(target._path(settings.FG_RAW), index=False)
        return {}

    monkeypatch.setattr(backup, "merge_buffer", lose_rows)
    with pytest.raises(RuntimeError, match="lose rows"):
        backup.refresh(root, buffer_dir=tmp_path / "none", fill=False, models=False)


def test_the_readme_lists_the_files_with_counts(tmp_path):
    root = tmp_path / "backup"
    LocalStore(root / backup.STORE_DIR).write(settings.FG_RAW, _raw("lahore", "2026-12-01", 3))
    backup.write_readme(root, "champion models unchanged")
    text = (root / "README.md").read_text()
    assert "raw_observations.parquet`: 3 rows (lahore: 3), 2026-12-01 to 2026-12-01" in text
    assert "\u2014" not in text and "Last refreshed" in text


def test_the_model_archive_is_only_rebuilt_when_the_bundle_changes(tmp_path, monkeypatch):
    from agentweather.store import model_store

    def fake_load(models_dir):
        models_dir.mkdir(parents=True, exist_ok=True)
        (models_dir / "registry.json").write_text('{"v": 1}')
        return "restored"

    monkeypatch.setattr(model_store, "load", fake_load)
    assert backup.refresh_models(tmp_path) == "champion models updated"
    assert (tmp_path / backup.MODEL_ARCHIVE).exists()
    assert backup.refresh_models(tmp_path) == "champion models unchanged"
    monkeypatch.setattr(model_store, "load", lambda models_dir: "offline")
    assert "kept the saved archive" in backup.refresh_models(tmp_path)
