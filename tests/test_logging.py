"""Store-side logs: agent calls, drift events and failures persist across runs."""

import json
from pathlib import Path

import pytest

from agentweather.agents import llm
from agentweather.config import settings
from agentweather.monitoring import logging as run_log
from agentweather.store import feature_store as fs_module
from agentweather.store.feature_store import FeatureStore
from agentweather.store.local_store import LocalStore


@pytest.fixture
def store(tmp_path, monkeypatch):
    """An offline feature store on a throwaway directory, with an empty log buffer."""
    monkeypatch.setattr(fs_module, "LocalStore", lambda: LocalStore(Path(tmp_path)))
    monkeypatch.setattr(run_log, "_buffer", {name: [] for name in run_log.GROUPS})
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return FeatureStore(use_cloud=False)


class _Resp:
    def __init__(self, text):
        self.choices = [type("C", (), {"message": type("M", (), {"content": text})()})()]


class _Client:
    def __init__(self, behaviours):
        self._behaviours = list(behaviours)
        self.chat = type("Chat", (), {"completions": self})()

    def create(self, model, messages, temperature):
        behaviour = self._behaviours.pop(0)
        if isinstance(behaviour, Exception):
            raise behaviour
        return _Resp(behaviour)


def test_events_are_buffered_then_written_once_per_group(store):
    run_log.record_llm_call(model="m", prompt="p", response="r", latency_ms=12.5, status="ok")
    run_log.record_drift_event(city="lahore", metric="aqi", drift_type="data",
                               score=9.1, threshold=3.0, action="retrain_requested")
    run_log.record_failure("forecast", "no live features")
    assert run_log.pending() == {settings.FG_AGENT_CALLS: 1, settings.FG_DRIFT_LOG: 1,
                                 settings.FG_FAILURE_LOG: 1}
    assert run_log.flush(store) == {settings.FG_AGENT_CALLS: 1, settings.FG_DRIFT_LOG: 1,
                                    settings.FG_FAILURE_LOG: 1}
    assert sum(run_log.pending().values()) == 0

    calls = run_log.read_log(settings.FG_AGENT_CALLS, store)
    assert calls.loc[0, ["model", "status", "latency_ms"]].tolist() == ["m", "ok", 12.5]
    drift_log = run_log.read_log(settings.FG_DRIFT_LOG, store)
    assert drift_log.loc[0, ["city", "metric", "drift_type", "score", "threshold", "action"]
                         ].tolist() == ["lahore", "aqi", "data", 9.1, 3.0, "retrain_requested"]
    failures = run_log.read_log(settings.FG_FAILURE_LOG, store)
    assert failures.loc[0, ["component", "message"]].tolist() == ["forecast", "no live features"]


def test_failures_accumulate_across_runs(store):
    run_log.record_failure("forecast", "first run problem")
    run_log.flush(store)
    run_log.record_failure("drift", "second run problem")
    run_log.flush(store)
    failures = run_log.read_log(settings.FG_FAILURE_LOG, store)
    assert set(failures["message"]) == {"first run problem", "second run problem"}
    assert failures["timestamp"].is_monotonic_decreasing      # newest first


def test_many_events_in_a_tight_loop_get_unique_keys(store):
    for i in range(300):
        run_log.record_failure("agent", f"event {i}")
    run_log.flush(store)
    assert len(run_log.read_log(settings.FG_FAILURE_LOG, store)) == 300


def test_ledger_errors_are_split_into_component_and_message(store):
    logged = run_log.record_ledger_errors([
        "forecast: islamabad live data is stale (74.1h old)",
        "report: LLM unavailable for islamabad; used template",     # logged per call instead
        "drift: no raw observations available"])
    assert logged == 2
    run_log.flush(store)
    failures = run_log.read_log(settings.FG_FAILURE_LOG, store)
    assert set(failures["component"]) == {"forecast", "drift"}


def test_a_failed_write_keeps_the_rows_buffered(store, monkeypatch):
    run_log.record_failure("forecast", "boom")

    def broken(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store, "write", broken)
    assert run_log.flush(store) == {}
    assert run_log.pending()[settings.FG_FAILURE_LOG] == 1      # nothing lost


def test_llm_calls_are_logged_with_latency_and_failures_reach_the_failure_log(store, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "not-a-real-key")
    behaviours = [TimeoutError("slow"), "A calm day."]
    monkeypatch.setattr(llm, "_client", lambda: _Client(behaviours))
    assert llm.complete("the facts", system="s", city="lahore") == "A calm day."
    run_log.flush(store)

    calls = run_log.read_log(settings.FG_AGENT_CALLS, store)
    by_model = {row["model"]: row for _, row in calls.iterrows()}
    assert by_model[settings.LLM_PRIMARY_MODEL]["status"] == "error"
    assert by_model[settings.LLM_FALLBACK_MODEL]["status"] == "ok"
    assert (calls["latency_ms"] >= 0).all() and (calls["prompt"] == "the facts").all()
    assert by_model[settings.LLM_FALLBACK_MODEL]["response"] == "A calm day."
    failures = run_log.read_log(settings.FG_FAILURE_LOG, store)
    assert len(failures) == 1 and failures.loc[0, "component"] == "llm"
    assert "TimeoutError" in failures.loc[0, "message"] and failures.loc[0, "city"] == "lahore"


def test_an_unavailable_llm_is_a_logged_failure_not_a_silent_skip(store):
    assert llm.complete("facts") is None          # no key in the environment
    run_log.flush(store)
    calls = run_log.read_log(settings.FG_AGENT_CALLS, store)
    assert calls.loc[0, "status"] == "unavailable"
    assert run_log.read_log(settings.FG_FAILURE_LOG, store).loc[0, "component"] == "llm"


def test_recent_logs_are_json_friendly(store):
    run_log.record_drift_event(city="lahore", metric="aqi", drift_type="model",
                               score=None, threshold=None, action="none")
    run_log.flush(store)
    payload = run_log.recent_logs(store)
    text = json.dumps(payload)                     # must serialise for the snapshot
    assert settings.FG_DRIFT_LOG in json.loads(text)
