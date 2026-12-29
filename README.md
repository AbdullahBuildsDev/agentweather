# AgentWeather

Agentic multi-metric weather & air-quality forecasting system.

Forecasts six metrics for the next **24 hours** for **Islamabad and Lahore** - **AQI,
temperature, precipitation, humidity, UV index, and wind** - on an automated, serverless
stack. Each city is processed independently (city-keyed data, per-city models).
A LangGraph agent layer produces the forecast, writes alerts and a news-style
weather report, and monitors data and model drift.

> 10Pearls SHINE Internship - Cohort 10 - Data Science Track

## Architecture

`Collect -> Prepare -> Store -> Learn -> Act`, with **Monitor** looping back to
re-training.

| Stage | Where in the repo |
|-------|-------------------|
| 1. Collect | `src/agentweather/data/` |
| 2. Prepare | `src/agentweather/features/` |
| 3. Store | `src/agentweather/store/` |
| 4. Learn | `src/agentweather/models/`, `src/agentweather/pipelines/training_pipeline.py` |
| 5. Act (4 agents) | `src/agentweather/agents/` |
| Monitor | `src/agentweather/monitoring/` |
| Automation | `.github/workflows/` |
| Dashboard | `src/agentweather/dashboard/` (entrypoint `streamlit_app.py`) |

See [`docs/PLAN.md`](docs/PLAN.md) for the action plan and [`docs/PROGRESS.md`](docs/PROGRESS.md)
for daily progress. The project brief and a plain-language explainer are in [`docs/`](docs/).

## Tech stack

- **Data:** Open-Meteo (live + historical weather, air quality). AQI comes from
  Open-Meteo's air-quality model; it has no silent backup - if unavailable, AQI is left
  empty and flagged. (AQICN was evaluated as a secondary AQI source but is not wired in:
  its readings can be stale, which conflicts with the no-wrong-data policy.)
- **Feature store & model registry:** Hopsworks (local Parquet buffer as the fallback)
- **Models:** three families compared on the same test rows against two naive references.
  Classical (Ridge, Random Forest) supplies the champions; deep learning (a scikit-learn MLP)
  and statistical (SARIMAX, a rolling-origin 24h-ahead forecast) are scored as benchmarks.
  Prophet and an LSTM were not built.
- **Agents:** LangGraph + Groq (LLM)
- **Automation:** GitHub Actions
- **Dashboard:** Streamlit
- **Explainability:** SHAP on every promoted model (the brief allows SHAP or LIME; LIME is not used)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env   # then fill in your keys
```

## Running the pipelines

```bash
python -m agentweather.pipelines.backfill            # build historical training data
python -m agentweather.pipelines.feature_pipeline    # hourly ingestion + features
python -m agentweather.pipelines.training_pipeline   # train, evaluate, register best
python -m agentweather.analysis.eda                  # refresh reports/eda_summary.json
streamlit run streamlit_app.py                        # dashboard
```

## Schedules (GitHub Actions)
| Job | When |
|-----|------|
| Hourly pipeline (ingest, then agents) | every hour, `hourly.yml` |
| Training | daily, and on request when the drift agent asks for it |

`feature_pipeline.yml` and `agents.yml` are manual-only copies of the two halves.

GitHub's own cron is best effort and in practice fires every few hours, so `hourly.yml` is
also triggered from outside. Any scheduler that can send an HTTP request works (for example
cron-job.org): `POST https://api.github.com/repos/AbdullahBuildsDev/agentweather/actions/workflows/hourly.yml/dispatches`
with headers `Authorization: Bearer <token>`, `Accept: application/vnd.github+json`,
`X-GitHub-Api-Version: 2022-11-28` and body `{"ref":"main"}`, at minute 5 of every hour. A
success response is 204. Use a fine-grained token limited to this repository with the
Actions read and write permission. Runs share one concurrency group, so a scheduled and an
external trigger in the same hour do not overlap.

The weather report is written once a day, or sooner when an alert appears that the current
report does not cover; the hourly runs in between reuse it. The daily training run publishes
its metrics and SHAP files to the `model-reports` branch, which the dashboard reads.

Each hourly run also copies the feature-store buffer and the champion models to a private
Hugging Face dataset repository (`docs/hf_secondary.md`), in a step that only warns on failure.
If Hopsworks is unavailable the champions restore from that copy.

The hourly run does not wait on Hopsworks: it writes the local buffer and the Hugging Face copy,
and `hopsworks_sync.yml` upserts the new rows into Hopsworks every three hours. Because GitHub's own
cron can run hours late, the hourly run also starts the sync, the backup and the daily training when
they are overdue (`pipelines/dispatch_due.py`).

### What drift does

The drift agent checks data drift (PSI against a threshold calibrated on the same season of
earlier years) and model drift (the error of the forecasts the champions actually made over
the last week against the error each was registered with, `MODEL_DRIFT_FACTOR` = 1.5). Each
drift event is written to the `drift_log` group with the action taken, and the run prints a
workflow warning for the team. If any champion's error drifted, or three or more metrics of
one city drifted in distribution, the agent asks for an extra training run by dispatching the
training workflow. That dispatch is opt-in: it only happens when `RETRAIN_ON_DRIFT=1` and a
`GITHUB_TOKEN` with `actions: write` are present (the agents workflow sets both), and at most
once per 24 hours. Anywhere else the outcome is logged as `retrain_recommended`.

When drift is found, the hourly run also opens one GitHub issue titled "Drift detected",
refreshes it while the drift lasts and closes it when it clears (`TEAM_ISSUES=1`, needs the
`issues: write` permission the workflow already has).

### Run logs

LLM calls (prompt, response, latency, status), drift events and failures are kept in the
feature store (`agent_call_log`, `drift_log`, `failure_log`), so the dashboard can show failures
across runs.

## Deploying the dashboard
The hourly workflow ends by publishing the latest ledger (forecasts, alerts, reports, drift,
recent logs and the last 7 days of forecast history) as `forecast_snapshot.json` on the
`snapshot` branch. The dashboard reads that file from
`raw.githubusercontent.com`, so the deployed app needs no Hopsworks key, no model files and no
LLM key. Set `SNAPSHOT_URL` to read a different file.

On Streamlit Community Cloud: new app, repository `AbdullahBuildsDev/agentweather`, branch
`main`, main file `streamlit_app.py`, Python 3.11 under advanced settings. It installs the
slim `requirements.txt`; `requirements-dev.txt` adds the pipeline and test tools.

## Deliverables

- End-to-end automated forecasting system with a working agent layer
- Deployed dashboard (free host)
- Report: data sources, imputation, model choices, issues & fixes, agent performance
