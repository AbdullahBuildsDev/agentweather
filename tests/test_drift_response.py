"""Model drift, the retrain decision and trigger, and the drift agent's actions (offline)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from agentweather.agents import drift_agent, forecast_agent, graph
from agentweather.config import settings
from agentweather.models import registry
from agentweather.monitoring import drift, retrain
from agentweather.monitoring import logging as run_log
from agentweather.store import feature_store as fs_module
from agentweather.store import model_store
from agentweather.store.feature_store import FeatureStore
from agentweather.store.local_store import LocalStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    """An offline store on a throwaway directory and an empty log buffer, no cloud, no keys."""
    monkeypatch.setattr(fs_module, "LocalStore", lambda: LocalStore(Path(tmp_path)))
    monkeypatch.setattr(run_log, "_buffer", {name: [] for name in run_log.GROUPS})
    for name in ("GROQ_API_KEY", "HOPSWORKS_API_KEY", "HOPSWORKS_PROJECT", "RETRAIN_ON_DRIFT",
                 "GITHUB_TOKEN", "GITHUB_REPOSITORY"):
        monkeypatch.delenv(name, raising=False)
    return FeatureStore(use_cloud=False)


def _observed(hours: int = 24 * 12, end="2026-03-01") -> pd.DataFrame:
    ts = pd.date_range(end=end, periods=hours, freq="h", tz="UTC")
    rng = np.random.default_rng(0)
    return pd.DataFrame({"city": "islamabad", "timestamp": ts,
                         "temperature": 10 + rng.normal(0, 1, hours)})


def _forecasts(observed: pd.DataFrame, error: float, model: str = "ridge", n: int = 48):
    rows = observed.tail(n)
    return pd.DataFrame({"city": "islamabad", "timestamp": rows["timestamp"].to_numpy(),
                         "temperature": rows["temperature"].to_numpy() + error,
                         "temperature_model": model})


# --- model drift --------------------------------------------------------------

def test_model_drift_flags_error_well_above_the_registered_error():
    observed = _observed()
    far = drift.model_drift(_forecasts(observed, error=3.0), observed, {"temperature": 1.0})
    assert far["temperature"]["status"] == "drift"
    assert far["temperature"]["ratio"] == pytest.approx(3.0, rel=1e-6)
    ok = drift.model_drift(_forecasts(observed, error=1.0), observed, {"temperature": 1.0})
    assert ok["temperature"]["status"] == "ok"
    # exactly at the factor is not drift; just over it is
    edge = drift.model_drift(_forecasts(observed, error=1.5), observed, {"temperature": 1.0})
    assert edge["temperature"]["status"] == "ok"
    assert settings.MODEL_DRIFT_FACTOR == 1.5


def test_model_drift_needs_enough_pairs_and_ignores_baseline_forecasts():
    observed = _observed()
    few = drift.model_drift(_forecasts(observed, 5.0, n=10), observed, {"temperature": 1.0})
    assert few["temperature"]["status"] == "insufficient_data" and few["temperature"]["n"] == 10
    persistence = _forecasts(observed, 5.0, model="baseline")
    out = drift.model_drift(persistence, observed, {"temperature": 1.0})
    assert out["temperature"]["status"] == "insufficient_data" and out["temperature"]["n"] == 0
    none_yet = drift.model_drift(None, observed, {"temperature": 1.0})
    assert none_yet["temperature"]["status"] == "insufficient_data"


def test_model_drift_scores_wind_direction_with_wrap_aware_error():
    ts = pd.date_range("2026-03-01", periods=48, freq="h", tz="UTC")
    observed = pd.DataFrame({"timestamp": ts, "wind_direction": 359.0})
    forecasts = pd.DataFrame({"timestamp": ts, "wind_direction": 1.0, "wind_direction_model": "ridge"})
    out = drift.model_drift(forecasts, observed, {"wind_direction": 2.0})
    assert out["wind_direction"]["recent_rmse"] == pytest.approx(2.0)      # 2 degrees, not 358
    assert out["wind_direction"]["status"] == "ok"


# --- the retrain decision and trigger -----------------------------------------

def _statuses(**metrics):
    return {"islamabad": {m: {"status": s} for m, s in metrics.items()}}


def test_retrain_decision_rules():
    assert retrain.should_retrain({}, _statuses(aqi="drift")) is not None          # model drift
    assert retrain.should_retrain(_statuses(aqi="drift", humidity="drift"), {}) is None
    three = _statuses(aqi="drift", humidity="drift", temperature="drift", uv_index="ok")
    assert "data drifted" in retrain.should_retrain(three, {})
    assert retrain.should_retrain(_statuses(aqi="ok"), _statuses(aqi="ok")) is None


def test_retrain_is_only_recommended_without_the_opt_in(store, monkeypatch):
    called = []
    monkeypatch.setattr(requests, "post", lambda *a, **k: called.append(1))
    assert retrain.request_retrain("model drift", store) == retrain.RECOMMENDED
    monkeypatch.setenv("RETRAIN_ON_DRIFT", "1")              # opted in, but no token or repo
    assert retrain.request_retrain("model drift", store) == retrain.RECOMMENDED
    assert called == []                                       # nothing was dispatched


def _opt_in(monkeypatch):
    monkeypatch.setenv("RETRAIN_ON_DRIFT", "1")
    monkeypatch.setenv("GITHUB_TOKEN", "token")
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")


def test_retrain_dispatches_the_training_workflow(store, monkeypatch):
    _opt_in(monkeypatch)
    seen = {}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, auth=headers["Authorization"], body=json)
        return type("R", (), {"status_code": 204})()

    monkeypatch.setattr(requests, "post", fake_post)
    assert retrain.request_retrain("model drift", store) == retrain.REQUESTED
    assert seen["url"].endswith("/repos/owner/repo/actions/workflows/training_pipeline.yml/dispatches")
    assert seen["auth"] == "Bearer token" and seen["body"] == {"ref": "main"}


def test_retrain_failures_are_reported_not_raised(store, monkeypatch):
    _opt_in(monkeypatch)
    monkeypatch.setattr(requests, "post", lambda *a, **k: type("R", (), {"status_code": 403})())
    assert retrain.request_retrain("x", store) == "retrain_failed_http_403"

    def boom(*a, **k):
        raise requests.ConnectionError("down")

    monkeypatch.setattr(requests, "post", boom)
    assert retrain.request_retrain("x", store) == "retrain_failed_network"


def test_a_recent_request_suppresses_another(store, monkeypatch):
    _opt_in(monkeypatch)
    run_log.record_drift_event(city="islamabad", metric="aqi", drift_type="model", score=2.0,
                               threshold=1.5, action="team_alerted; retrain_requested")
    run_log.flush(store)
    monkeypatch.setattr(requests, "post", lambda *a, **k: pytest.fail("must not dispatch"))
    assert retrain.request_retrain("x", store) == retrain.COOLDOWN


# --- the drift agent -----------------------------------------------------------

def _seed_drifted_store(store: FeatureStore, monkeypatch):
    observed = _observed()
    store.local.write(settings.FG_RAW, observed)
    store.local.write(settings.FG_FORECASTS, _forecasts(observed, error=4.0))
    monkeypatch.setattr(registry, "champion_entry",
                        lambda city, metric, *a, **k: {"model": "ridge", "rmse": 1.0}
                        if metric == "temperature" else None)


def test_drift_agent_logs_events_alerts_the_team_and_recommends_retraining(store, monkeypatch):
    _seed_drifted_store(store, monkeypatch)
    out = drift_agent.drift_node({})
    assert out["model_drift"]["islamabad"]["temperature"]["status"] == "drift"
    [event] = out["drift_actions"]
    assert event["drift_type"] == "model" and event["metric"] == "temperature"
    assert event["action"] == "team_alerted; retrain_recommended"
    assert "islamabad/temperature (model)" in out["drift_notice"]

    run_log.flush(store)
    logged = run_log.read_log(settings.FG_DRIFT_LOG, store)
    assert logged.loc[0, ["city", "metric", "drift_type", "action"]].tolist() == [
        "islamabad", "temperature", "model", "team_alerted; retrain_recommended"]
    assert logged.loc[0, "score"] == pytest.approx(4.0, rel=0.05)
    assert logged.loc[0, "threshold"] == settings.MODEL_DRIFT_FACTOR


def test_drift_agent_starts_training_when_opted_in(store, monkeypatch):
    _seed_drifted_store(store, monkeypatch)
    _opt_in(monkeypatch)
    monkeypatch.setattr(requests, "post", lambda *a, **k: type("R", (), {"status_code": 204})())
    out = drift_agent.drift_node({})
    assert out["drift_actions"][0]["action"] == "team_alerted; retrain_requested"


def test_a_quiet_week_logs_nothing_and_requests_nothing(store, monkeypatch):
    observed = _observed()
    store.local.write(settings.FG_RAW, observed)
    store.local.write(settings.FG_FORECASTS, _forecasts(observed, error=0.5))
    monkeypatch.setattr(registry, "champion_entry",
                        lambda city, metric, *a, **k: {"model": "ridge", "rmse": 1.0}
                        if metric == "temperature" else None)
    out = drift_agent.drift_node({})
    assert out["drift_actions"] == [] and out["drift_notice"] == ""
    assert run_log.pending()[settings.FG_DRIFT_LOG] == 0


# --- a whole run leaves its logs in the store -----------------------------------

def test_a_run_leaves_agent_call_drift_and_failure_rows_in_the_store(store, monkeypatch, capsys):
    _seed_drifted_store(store, monkeypatch)
    ts = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("h"), periods=30, freq="h")
    live = pd.DataFrame({"city": "islamabad", "timestamp": ts})
    for metric in settings.TARGET_METRICS:
        live[metric] = 1.0
    monkeypatch.setattr(forecast_agent, "load_live_frames", lambda *a, **k: {"islamabad": live})
    monkeypatch.setattr(model_store, "load", lambda *a, **k: "offline")

    graph.main()                                   # no GROQ key: the LLM call fails and is logged

    stored_calls = run_log.read_log(settings.FG_AGENT_CALLS, store)
    assert set(stored_calls["status"]) == {"unavailable"} and len(stored_calls) == 1
    stored_drift = run_log.read_log(settings.FG_DRIFT_LOG, store)
    assert stored_drift.loc[0, "drift_type"] == "model"
    stored_failures = run_log.read_log(settings.FG_FAILURE_LOG, store)
    assert "llm" in set(stored_failures["component"])
    assert store.read(settings.FG_FORECASTS) is not None
    assert "::warning title=Drift detected::" in capsys.readouterr().out
