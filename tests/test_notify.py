"""The drift issue: opened, refreshed quietly, and closed when drift clears."""
import requests

from agentweather.monitoring import notify


class _Resp:
    def __init__(self, payload=None):
        self._payload = payload if payload is not None else []

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


def _setup(monkeypatch, open_issues):
    sent = []
    monkeypatch.setenv("TEAM_ISSUES", "1")
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("GITHUB_REPOSITORY", "o/r")
    monkeypatch.setattr(requests, "get", lambda url, **k: _Resp(open_issues))
    monkeypatch.setattr(requests, "post",
                        lambda url, **k: sent.append(("post", url, k["json"])) or _Resp())
    monkeypatch.setattr(requests, "patch",
                        lambda url, **k: sent.append(("patch", url, k["json"])) or _Resp())
    return sent


def test_it_does_nothing_unless_opted_in(monkeypatch):
    monkeypatch.delenv("TEAM_ISSUES", raising=False)
    assert notify.sync_issue("drift") == notify.NOTHING


def test_drift_with_no_open_issue_opens_one(monkeypatch):
    sent = _setup(monkeypatch, [])
    assert notify.sync_issue("Drift detected in 2 metric(s)") == notify.OPENED
    assert sent[0][0] == "post" and sent[0][2]["title"] == notify.TITLE


def test_persisting_drift_edits_the_issue_without_a_new_comment(monkeypatch):
    sent = _setup(monkeypatch, [{"number": 7, "title": notify.TITLE}])
    assert notify.sync_issue("Drift detected in 3 metric(s)") == notify.UPDATED
    assert [s[0] for s in sent] == ["patch"]


def test_cleared_drift_comments_and_closes(monkeypatch):
    sent = _setup(monkeypatch, [{"number": 7, "title": notify.TITLE}])
    assert notify.sync_issue("") == notify.CLOSED
    assert sent[-1][2] == {"state": "closed"}


def test_no_drift_and_no_issue_does_nothing(monkeypatch):
    sent = _setup(monkeypatch, [])
    assert notify.sync_issue("") == notify.NOTHING and not sent


def test_a_pull_request_with_the_same_title_is_ignored(monkeypatch):
    sent = _setup(monkeypatch, [{"number": 3, "title": notify.TITLE, "pull_request": {}}])
    assert notify.sync_issue("drift") == notify.OPENED and sent[0][0] == "post"


def test_a_network_failure_never_raises(monkeypatch):
    _setup(monkeypatch, [])

    def boom(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr(requests, "get", boom)
    assert notify.sync_issue("drift") == notify.UNCHANGED
