"""The weather report is written daily or on a new alert, and reused in between."""
import json
from datetime import UTC, datetime, timedelta

from agentweather.agents import report_agent


def _forecast():
    return {"as_of": "2026-12-23T10:00:00+00:00", "horizon_hours": 24,
            "metrics": {"temperature": {"value": 9.3}, "aqi": {"value": 163.0}}}


def _state(alerts=()):
    return {"forecasts": {"islamabad": _forecast()}, "alerts": list(alerts)}


def _alert(metric="aqi", severity="warning"):
    return {"city": "islamabad", "metric": metric, "severity": severity, "audience": "public",
            "message": "Air quality is unhealthy."}


def _previous(tmp_path, monkeypatch, hours_old=2.0, alert_keys=(), source="llm"):
    written = (datetime.now(UTC) - timedelta(hours=hours_old)).isoformat()
    snap = {"reports": {"islamabad": "OLD REPORT"},
            "report_meta": {"islamabad": {"written_at": written, "alert_keys": list(alert_keys),
                                          "source": source}}}
    path = tmp_path / "prev.json"
    path.write_text(json.dumps(snap))
    monkeypatch.setenv("REPORT_STATE", str(path))


def _llm(monkeypatch, calls):
    # the LLM is unavailable (returns None); count how often it was asked
    monkeypatch.setattr(report_agent.llm, "complete", lambda *a, **k: calls.append(1))


def test_a_recent_report_is_reused_without_calling_the_llm(tmp_path, monkeypatch):
    _previous(tmp_path, monkeypatch)
    calls = []
    _llm(monkeypatch, calls)
    out = report_agent.report_node(_state())
    assert out["reports"]["islamabad"] == "OLD REPORT" and not calls
    assert out["report_meta"]["islamabad"]["source"] == "llm"


def test_an_old_report_is_written_again(tmp_path, monkeypatch):
    _previous(tmp_path, monkeypatch, hours_old=25)
    calls = []
    _llm(monkeypatch, calls)
    out = report_agent.report_node(_state())
    assert out["reports"]["islamabad"] != "OLD REPORT" and calls


def test_a_new_alert_triggers_a_fresh_report(tmp_path, monkeypatch):
    _previous(tmp_path, monkeypatch, alert_keys=[])
    calls = []
    _llm(monkeypatch, calls)
    out = report_agent.report_node(_state([_alert()]))
    assert out["reports"]["islamabad"] != "OLD REPORT" and calls
    assert out["report_meta"]["islamabad"]["alert_keys"] == ["aqi:warning"]


def test_an_alert_the_report_already_covers_does_not_trigger_one(tmp_path, monkeypatch):
    _previous(tmp_path, monkeypatch, alert_keys=["aqi:warning"])
    calls = []
    _llm(monkeypatch, calls)
    out = report_agent.report_node(_state([_alert()]))
    assert out["reports"]["islamabad"] == "OLD REPORT" and not calls


def test_a_template_stand_in_is_not_reused(tmp_path, monkeypatch):
    _previous(tmp_path, monkeypatch, source="template")
    calls = []
    _llm(monkeypatch, calls)
    report_agent.report_node(_state())
    assert calls


def test_without_a_previous_snapshot_a_report_is_written(monkeypatch):
    monkeypatch.delenv("REPORT_STATE", raising=False)
    calls = []
    _llm(monkeypatch, calls)
    out = report_agent.report_node(_state())
    assert calls and out["report_meta"]["islamabad"]["source"] == "template"
