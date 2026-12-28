"""Sanity checks on the workflow files, which no other test exercises."""

from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def _load(name: str) -> dict:
    doc = yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))
    doc["triggers"] = doc.get("on", doc.get(True)) or {}      # YAML 1.1 reads `on` as True
    return doc


def _steps(name: str) -> list[dict]:
    return next(iter(_load(name)["jobs"].values()))["steps"]


def test_every_workflow_file_parses_and_has_jobs():
    files = sorted(WORKFLOWS.glob("*.yml"))
    assert files
    for path in files:
        assert _load(path.name)["jobs"], path.name


def test_the_hourly_workflow_ingests_before_the_agents_in_one_job():
    doc = _load("hourly.yml")
    assert len(doc["jobs"]) == 1
    run = [s.get("run", "") for s in _steps("hourly.yml")]
    ingest = next(i for i, r in enumerate(run) if "pipelines.feature_pipeline" in r)
    agents = next(i for i, r in enumerate(run) if "agentweather.agents.graph" in r)
    assert ingest < agents
    # the agents still run (and forecast from stored data, flagged stale) if ingestion failed
    assert _steps("hourly.yml")[agents]["if"] == "${{ !cancelled() }}"
    assert doc["concurrency"]["group"] == "hourly"
    assert doc["permissions"]["actions"] == "write"        # drift can dispatch training
    assert "workflow_dispatch" in doc["triggers"]


def test_the_hourly_workflow_installs_what_both_steps_need():
    install = [s["run"] for s in _steps("hourly.yml") if s.get("run", "").startswith("pip install")]
    assert install == ["pip install -r requirements-agents.txt"]
    needed = (WORKFLOWS.parents[1] / "requirements-agents.txt").read_text()
    for package in ("hopsworks[python]", "langgraph", "groq", "scikit-learn", "requests"):
        assert package in needed


def test_the_buffer_artifact_name_carries_the_feature_group_version():
    from agentweather.config import settings
    text = (WORKFLOWS / "hourly.yml").read_text()
    assert text.count(f"feature-buffer-v{settings.FEATURE_GROUP_VERSION}") == 2


def test_only_the_hourly_workflow_is_scheduled_for_ingestion_and_agents():
    assert "schedule" in _load("hourly.yml")["triggers"]
    for name in ("feature_pipeline.yml", "agents.yml"):
        assert "schedule" not in _load(name)["triggers"]


def test_the_hourly_workflow_publishes_the_snapshot_to_the_branch_the_app_reads():
    from agentweather.config import settings
    doc = _load("hourly.yml")
    assert doc["permissions"]["contents"] == "write"
    publish = next(s for s in _steps("hourly.yml") if "Publish" in s.get("name", ""))
    assert "snapshot" in publish["run"] and "--force" in publish["run"]
    assert "/snapshot/forecast_snapshot.json" in settings.SNAPSHOT_URL


def test_the_deploy_requirements_stay_slim():
    text = (WORKFLOWS.parents[1] / "requirements.txt").read_text()
    for heavy in ("hopsworks", "scikit-learn", "langgraph", "groq", "shap", "statsmodels"):
        assert heavy not in text
    assert "streamlit" in text and "plotly" in text


def test_the_hourly_workflow_can_manage_the_drift_issue_and_reuse_the_report():
    assert _load("hourly.yml")["permissions"]["issues"] == "write"
    env = {k: v for s in _steps("hourly.yml") for k, v in (s.get("env") or {}).items()}
    assert env.get("TEAM_ISSUES") == "1" and "REPORT_STATE" in env


def test_training_publishes_its_reports_to_the_branch_the_dashboard_reads():
    from agentweather.config import settings
    assert _load("training_pipeline.yml")["permissions"]["contents"] == "write"
    publish = next(s for s in _steps("training_pipeline.yml") if "Publish" in s.get("name", ""))
    assert "model-reports" in publish["run"] and settings.REPORTS_URL.endswith("/model-reports/")


def test_the_manual_ingestion_workflow_uses_the_versioned_buffer_name():
    assert "feature-buffer-v3" in (WORKFLOWS / "feature_pipeline.yml").read_text()


def test_the_backup_workflow_adds_to_the_data_branch_without_forcing():
    doc = _load("backup.yml")
    assert "schedule" in doc["triggers"] and doc["permissions"]["contents"] == "write"
    text = (WORKFLOWS / "backup.yml").read_text()
    assert "git push origin HEAD:data" in text and "--force" not in text
    assert "agentweather.pipelines.backup" in text


def test_the_hourly_job_has_room_for_a_slow_hopsworks_day():
    job = next(iter(_load("hourly.yml")["jobs"].values()))
    assert job["timeout-minutes"] >= 90          # runs took 45+ minutes when inserts slowed down
