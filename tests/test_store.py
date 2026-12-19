"""Local store, registry gate and feature-store fallback checks (offline)."""

import tempfile
from pathlib import Path

import pandas as pd

from agentweather.models import registry
from agentweather.store.feature_store import FeatureStore
from agentweather.store.local_store import LocalStore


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


def test_local_store_read_missing_is_none():
    with tempfile.TemporaryDirectory() as tmp:
        assert LocalStore(Path(tmp)).read("absent") is None


def test_promote_only_when_beating_baseline_and_champion():
    assert registry.should_promote(5.0, 8.0) is True            # beats baseline, no champion
    assert registry.should_promote(9.0, 8.0) is False           # worse than baseline
    assert registry.should_promote(6.0, 8.0, champion_rmse=5.0) is False  # worse than champion
    assert registry.should_promote(4.0, 8.0, champion_rmse=5.0) is True   # beats both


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
