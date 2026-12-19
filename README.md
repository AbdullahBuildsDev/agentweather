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
| Dashboard | `dashboard/` |

See [`docs/PLAN.md`](docs/PLAN.md) for the action plan and [`docs/PROGRESS.md`](docs/PROGRESS.md)
for daily progress. The project brief and a plain-language explainer are in [`docs/`](docs/).

## Tech stack

- **Data:** Open-Meteo (live + historical weather, air quality). AQI comes from
  Open-Meteo's air-quality model; it has no silent backup - if unavailable, AQI is left
  empty and flagged. (AQICN was evaluated as a secondary AQI source but is not wired in:
  its readings can be stale, which conflicts with the no-wrong-data policy.)
- **Feature store & model registry:** Hopsworks (local Parquet buffer as the fallback)
- **Models:** scikit-learn (classical); statsmodels / Prophet and TensorFlow (LSTM) planned
- **Agents:** LangGraph + Groq (LLM)
- **Automation:** GitHub Actions
- **Dashboard:** Streamlit
- **Explainability:** SHAP (LIME planned)

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in your keys
```

## Running the pipelines

```bash
python -m agentweather.pipelines.backfill            # build historical training data
python -m agentweather.pipelines.feature_pipeline    # hourly ingestion + features
python -m agentweather.pipelines.training_pipeline   # train, evaluate, register best
streamlit run dashboard/app.py                        # dashboard
```

## Schedules (GitHub Actions)

| Job | When |
|-----|------|
| Feature / ingestion | every hour |
| Training | daily, and on drift |

## Deliverables

- End-to-end automated forecasting system with a working agent layer
- Deployed dashboard (free host)
- Report: data sources, imputation, model choices, issues & fixes, agent performance
