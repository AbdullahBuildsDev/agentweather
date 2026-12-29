"""The hourly run starts periodic workflows that GitHub's own cron has not run on time."""
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import requests

from agentweather.config import settings
from agentweather.pipelines import dispatch_due

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 29, 12, 0, tzinfo=UTC)


class _Resp:
    def __init__(self, payload=None, status=200):
        self._payload, self.status_code = payload or {}, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _api(monkeypatch, ages_hours, post_status=204, fail_for=()):
    """Fake GitHub: the last run of each workflow began this many hours ago (None = never)."""
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setenv("GITHUB_REF_NAME", "main")
    sent = []

    def get(url, **kwargs):
        name = url.split("/workflows/")[1].split("/")[0]
        if name in fail_for:
            raise requests.ConnectionError("down")
        age = ages_hours.get(name)
        runs = [] if age is None else [{
            "created_at": (datetime.now(UTC) - timedelta(hours=age)).isoformat()}]
        return _Resp({"workflow_runs": runs})

    def post(url, **kwargs):
        sent.append((url.split("/workflows/")[1].split("/")[0], kwargs["json"]))
        return _Resp(status=post_status)
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr(requests, "post", post)
    return sent


RULES = (("a.yml", 3), ("b.yml", 24))


def test_a_workflow_that_ran_recently_is_left_alone(monkeypatch):
    sent = _api(monkeypatch, {"a.yml": 1.0, "b.yml": 10.0})
    out = dispatch_due.run(RULES)
    assert sent == [] and all(v.startswith("not due") for v in out.values())


def test_an_overdue_workflow_is_started_on_the_branch(monkeypatch):
    sent = _api(monkeypatch, {"a.yml": 5.0, "b.yml": 10.0})
    out = dispatch_due.run(RULES)
    assert sent == [("a.yml", {"ref": "main"})]
    assert out["a.yml"].startswith("started") and out["b.yml"].startswith("not due")


def test_a_workflow_that_never_ran_is_started(monkeypatch):
    sent = _api(monkeypatch, {})
    dispatch_due.run(RULES)
    assert [name for name, _ in sent] == ["a.yml", "b.yml"]


def test_a_dry_run_starts_nothing(monkeypatch):
    sent = _api(monkeypatch, {"a.yml": 9.0})
    assert dispatch_due.run((("a.yml", 3),), dry_run=True)["a.yml"].startswith("due")
    assert sent == []


def test_any_problem_is_a_warning_and_the_others_still_run(monkeypatch, capsys):
    sent = _api(monkeypatch, {"a.yml": 9.0, "b.yml": 99.0}, fail_for=("a.yml",))
    out = dispatch_due.run(RULES)
    assert out["a.yml"].startswith("could not check") and out["b.yml"].startswith("started")
    assert [name for name, _ in sent] == ["b.yml"]
    assert "::warning title=Due workflows" in capsys.readouterr().out


def test_a_refused_dispatch_is_reported_not_raised(monkeypatch):
    _api(monkeypatch, {"a.yml": 9.0}, post_status=403)
    assert "HTTP 403" in dispatch_due.run((("a.yml", 3),))["a.yml"]


def test_without_a_token_nothing_is_checked(monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert dispatch_due.run(RULES) == {}
    assert "nothing was checked" in capsys.readouterr().out


def test_the_age_is_measured_from_when_the_last_run_began(monkeypatch):
    _api(monkeypatch, {"a.yml": 4.0})
    age = dispatch_due.last_run_age_hours("o/r", "a.yml", "main")
    assert 3.99 < age < 4.01 and dispatch_due.is_due(age, 3) and not dispatch_due.is_due(2, 3)


def test_the_configured_workflows_exist_and_can_be_started_by_hand():
    import yaml
    for name, every in settings.DUE_WORKFLOWS:
        doc = yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text())
        triggers = doc.get("on") or doc.get(True)
        assert "workflow_dispatch" in triggers and every > 0, name
    assert {n for n, _ in settings.DUE_WORKFLOWS} == {
        "hopsworks_sync.yml", "backup.yml", "training_pipeline.yml"}


def test_the_hourly_run_starts_due_workflows_without_being_able_to_fail():
    import yaml
    doc = yaml.safe_load((ROOT / ".github" / "workflows" / "hourly.yml").read_text())
    steps = next(iter(doc["jobs"].values()))["steps"]
    step = next(s for s in steps if "periodic workflows" in s.get("name", ""))
    assert step["continue-on-error"] is True and step["timeout-minutes"] <= 5
    assert "pipelines.dispatch_due" in step["run"]
    assert doc["permissions"]["actions"] == "write"
    copy = next(s for s in steps if "Hugging Face" in s.get("name", ""))
    assert "--no-models" in copy["run"]          # only training pushes the champion bundle


@pytest.mark.parametrize("workflow", ["hopsworks_sync.yml", "backup.yml"])
def test_the_workflows_keep_their_own_schedule_as_a_second_trigger(workflow):
    text = (ROOT / ".github" / "workflows" / workflow).read_text()
    assert "schedule:" in text and "workflow_dispatch" in text
