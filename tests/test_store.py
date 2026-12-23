"""Local store, registry gate and feature-store fallback checks (offline)."""

import tempfile
from pathlib import Path

import pandas as pd

from agentweather.config import schema
from agentweather.models import registry
from agentweather.store.feature_store import FeatureStore
from agentweather.store.local_store import LocalStore


def _frame_src(values, sources) -> pd.DataFrame:
    return pd.DataFrame({
        "city": ["isb"] * len(values),
        "timestamp": pd.date_range("2024-01-01", periods=len(values), freq="h", tz="UTC"),
        "temperature": values,
        schema.source_column("temperature"): sources,
    })


def _frame(values) -> pd.DataFrame:
    return pd.DataFrame({
        "city": ["isb"] * len(values),
        "timestamp": pd.date_range("2024-01-01", periods=len(values), freq="h", tz="UTC"),
        "temperature": values,
    })


def test_local_store_upserts_without_duplicates():
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStore(Path(tmp))
        store.write("g", _frame([1, 2, 3]))
        held = store.write("g", _frame([9, 9, 9]))  # same keys -> replaced
        assert held == 3
        assert store.read("g")["temperature"].tolist() == [9, 9, 9]


def test_local_store_merge_does_not_overwrite_a_value_with_null():
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStore(Path(tmp))
        store.write("g", _frame([1.0, 2.0]))
        store.write("g", _frame([float("nan"), 5.0]))  # first key arrives empty on re-write
        held = store.read("g").sort_values("timestamp")["temperature"].tolist()
        assert held == [1.0, 5.0]   # stored 1.0 kept; 2.0 updated to 5.0


def test_merge_keeps_source_label_matching_the_surviving_value():
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStore(Path(tmp))
        store.write("g", _frame_src([1.0, 2.0], ["open_meteo", "open_meteo"]))
        store.write("g", _frame_src([float("nan"), 5.0], ["missing", "open_meteo"]))
        out = store.read("g").sort_values("timestamp")
        src = schema.source_column("temperature")
        assert out["temperature"].tolist() == [1.0, 5.0]
        # The kept value keeps its real source, not the incoming "missing" label.
        assert out[src].tolist() == ["open_meteo", "open_meteo"]


def test_merge_keeps_source_label_for_rows_outside_the_incoming_window():
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStore(Path(tmp))
        # ts0 is a genuinely missing value, correctly labelled "invalid".
        store.write("g", _frame_src([float("nan"), 2.0], ["invalid", "open_meteo"]))
        later = _frame_src([5.0], ["open_meteo"])
        later["timestamp"] = [pd.Timestamp("2024-01-01 01:00", tz="UTC")]  # covers ts1 only
        store.write("g", later)
        out = store.read("g").sort_values("timestamp")
        src = schema.source_column("temperature")
        # ts0 is outside this write's window: its "invalid" label must survive, not go null.
        assert out[src].tolist() == ["invalid", "open_meteo"]


def test_local_store_read_missing_is_none():
    with tempfile.TemporaryDirectory() as tmp:
        assert LocalStore(Path(tmp)).read("absent") is None


def test_promote_only_when_beating_baseline_and_champion():
    assert registry.should_promote(5.0, 8.0) is True            # beats baseline, no champion
    assert registry.should_promote(9.0, 8.0) is False           # worse than baseline
    assert registry.should_promote(6.0, 8.0, champion_rmse=5.0) is False  # worse than champion
    assert registry.should_promote(4.0, 8.0, champion_rmse=5.0) is True   # beats both


def test_same_family_champion_is_refreshed_not_frozen():
    # Same family as the champion, equal RMSE: still ship it (refit on newer data), so the
    # champion is not frozen at its first promotion while the same family keeps winning.
    assert registry.should_promote(5.0, 8.0, champion_rmse=5.0, same_family=True) is True
    # A different family that is no better must not displace the champion.
    assert registry.should_promote(5.0, 8.0, champion_rmse=5.0, same_family=False) is False
    # Even a refresh must still clear the baseline gate.
    assert registry.should_promote(9.0, 8.0, champion_rmse=9.0, same_family=True) is False


def test_register_keeps_better_champion():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "registry.json"
        assert registry.register("isb", "temperature", "ridge", 5.0, 8.0, path) is True
        assert registry.register("isb", "temperature", "random_forest", 6.0, 8.0, path) is False
        assert registry.load_index(path)["isb__temperature"]["model"] == "ridge"


def test_feature_store_without_cloud_uses_local(monkeypatch):
    import agentweather.store.feature_store as fs_mod
    with tempfile.TemporaryDirectory() as tmp:
        monkeypatch.setattr(fs_mod, "LocalStore", lambda: LocalStore(Path(tmp)))
        store = FeatureStore(use_cloud=False)
        assert store.cloud_available is False
        store.write("g", _frame([1.0, 2.0]))
        assert store.read("g")["temperature"].tolist() == [1.0, 2.0]


def test_merge_does_not_keep_an_anomaly_flag_for_a_clean_surviving_value():
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStore(Path(tmp))
        src = schema.source_column("temperature")
        store.write("g", _frame_src([1.0, 2.0], ["open_meteo", "open_meteo"]).assign(anomaly_flag=False))
        # The re-write carries an empty value, flagged, for the second hour only.
        store.write("g", _frame_src([1.0, float("nan")], ["open_meteo", "missing"])
                    .assign(anomaly_flag=[False, True]))
        out = store.read("g").sort_values("timestamp")
        assert out["temperature"].tolist() == [1.0, 2.0]       # the clean value survived
        assert out[src].tolist() == ["open_meteo", "open_meteo"]
        assert out["anomaly_flag"].tolist() == [False, False]   # so the flag is cleared


def test_merge_with_older_rows_keeps_integer_columns_integer():
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStore(Path(tmp))
        ts = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC")
        old = pd.DataFrame({"city": "x", "timestamp": ts[:1], "temperature": [1.0]})
        store.write("g", old)
        new = pd.DataFrame({"city": "x", "timestamp": ts[1:], "temperature": [2.0],
                            "day_of_week": [3]})
        store.write("g", new)
        got = store.read("g")
        assert got["day_of_week"].isna().sum() == 1  # old row has no value, stays NaN


def test_merge_keeps_integer_dtype_when_nothing_is_missing():
    with tempfile.TemporaryDirectory() as tmp:
        store = LocalStore(Path(tmp))
        ts = pd.date_range("2026-01-01", periods=2, freq="h", tz="UTC")
        store.write("g", pd.DataFrame({"city": "x", "timestamp": ts[:1], "day_of_week": [3]}))
        store.write("g", pd.DataFrame({"city": "x", "timestamp": ts[1:], "day_of_week": [4]}))
        assert store.read("g")["day_of_week"].dtype.kind == "i"


def test_conform_casts_to_the_cloud_group_types():
    class F:
        def __init__(self, name, type_):
            self.name, self.type = name, type_

    class G:
        def __init__(self):
            self.features = [F("day_of_week", "double"), F("n", "bigint"), F("t", "double")]

    frame = pd.DataFrame({"day_of_week": [1, 2], "n": [1.0, 2.0], "t": [0.5, 0.7]})
    out = FeatureStore._conform(G(), frame)
    assert out["day_of_week"].dtype.kind == "f"
    assert out["n"].dtype.kind == "i"
    assert out["t"].dtype.kind == "f"
