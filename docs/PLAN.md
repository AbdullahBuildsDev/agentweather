# Action plan

The working plan for AgentWeather. It is the single reference for scope, data
rules, build order and progress, written so any contributor can pick up the work.

## Goal

Forecast six weather and air-quality metrics 24 hours ahead for **Islamabad and
Lahore**, on an automated serverless stack, with an agent layer that forecasts,
alerts, reports and monitors drift. Submission is the repository plus a deployed
dashboard and a written report.

## Cities

Two cities, processed independently. Rows are keyed by `city`; each city gets its
own models. Adding a city is a single entry in `config/settings.py`.

| City | Latitude | Longitude |
|------|----------|-----------|
| Islamabad | 33.6844 | 73.0479 |
| Lahore | 31.5204 | 74.3587 |

## Metrics and data sources

All data from Open-Meteo. Each metric has one fixed primary source and a fixed
backup order, used identically in backfill and the hourly job. Sources are never
swapped silently; the origin of every value is stored on the row.

| Metric | Primary | Backup | Field |
|--------|---------|--------|-------|
| Temperature | Historical Weather (ERA5) | Historical Forecast | `temperature_2m` |
| Precipitation (mm) | Historical Weather (ERA5) | Historical Forecast | `precipitation` |
| Precipitation probability | Historical Forecast | - | `precipitation_probability` |
| Humidity | Historical Weather (ERA5) | Historical Forecast | `relative_humidity_2m` |
| UV index | Historical Forecast | - | `uv_index` |
| Wind speed | Historical Weather (ERA5) | Historical Forecast | `wind_speed_10m` |
| Wind direction | Historical Weather (ERA5) | Historical Forecast | `wind_direction_10m` |
| AQI | Historical Air Quality | - | `us_aqi` |

UV index and precipitation probability come from the Historical Forecast API
because they are empty in the archive endpoint (checked: 100% null).

The archive and Historical Forecast endpoints are not independent measurements. For
temperature, humidity, wind and precipitation they returned identical values in checks over
2024 and 2026 windows (largest difference 0.0). The backup therefore protects against an
endpoint outage or an empty value, and switching to it does not change the numbers; it is
still recorded in `<metric>_source` so a switch is visible.

AQI has no silent backup: if the Open-Meteo air-quality model is unavailable, the value is
left empty and flagged rather than filled from another source. AQICN was evaluated as a
secondary AQI source but left unwired because its readings can be stale, which would break
the no-wrong-data policy; a freshness-checked AQICN fallback is possible future work.

## Data handling rules

- **No silent source switching.** A backup is used only when the primary has no value,
  and that metric's `<metric>_source` records which source was actually used - so a switch
  is visible per value, not hidden. The same rule applies every time.
- **Provenance and quality.** Every value carries its own origin in `<metric>_source`
  (the API it came from, a named backup, or a quality label: `imputed`, `invalid`,
  `missing`). This per-metric column is the authoritative provenance and quality record;
  the row-level `anomaly_flag` is a convenience that is true when any value on the row is
  imputed, invalid or missing.
- **Imputation.** Short gap: forward-fill a few hours from already-known values, labelled
  `imputed`. A value that fails validation, or a long outage: leave the gap empty, label it
  `invalid`/`missing`, and record the outage in the drift log.
- **No leakage.** Impute from past values only; fit scalers on the training split
  only; no rolling window that includes the target hour.
- **Circular features** (wind direction, hour, month) are encoded as sin/cos.

## Reliability: one verified fallback, never wrong data

Every component has one primary and one proven fallback. If both fail, the value is
left empty and flagged - it is never invented, guessed, or filled with wrong data.
"Fail loud, not wrong": a visible gap is safer than a wrong value passing as correct.

| Component | Primary | Verified fallback | Both fail |
|-----------|---------|-------------------|-----------|
| Data source | pinned source per metric | one fixed backup per metric | NaN, `<metric>_source` = `missing`, row flagged |
| Imputation | past-only short-gap fill | - | gap stays empty + flagged |
| Feature store | Hopsworks | local Parquet cache | stop + freshness flag |
| Models | champion (family chosen on validation, promoted on the held-out test window) | naive 24h baseline | baseline + flag, no garbage prediction |
| LLM (agents) | `gpt-oss-120b` | `gpt-oss-20b` | "unavailable"; numbers never invented |

A challenger replaces the champion only if it beats both the champion and the naive
baseline on the time-based split. Every row and prediction carries provenance
(`source`), quality (`anomaly_flag`) and a timestamp, so stale or shaky data cannot
pass as good.

## Pipeline

`Collect -> Prepare -> Store -> Learn -> Act`, with a drift monitor looping back
to re-training.

- **Collect** (`data/`): hourly fetch from the pinned sources, raw response stored.
- **Prepare** (`features/`): fuse, align to UTC hourly, impute, engineer features
  (calendar, lags 1h/3h/24h, rolling mean/std, rate of change).
- **Store** (`store/`): Hopsworks feature groups - raw, training, live, forecasts.
- **Learn** (`models/`, `pipelines/training_pipeline.py`): build targets by shifting
  24h; compare three families on one time-based split with RMSE, MAE, R² per metric per
  city: classical ML (Ridge/Random Forest, the champions), deep learning (an MLP) and
  statistical (SARIMAX as a rolling-origin 24h-ahead forecast), the last two as benchmarks.
  The family is chosen on a validation split and a model enters the registry only if it
  beats persistence, the climatology and the current champion on the held-out test window,
  which is stricter than a validation check because the test window never chooses anything.
  The registry gets a new version only when a champion changes (plus a weekly refresh).
- **Act** (`agents/`): four LangGraph nodes over one shared state.
  - Forecast - hourly, all six metrics.
  - Alert - fixed hazard rules for public, sensitive groups, outdoor workers.
  - Weather report - news-style summary from forecasts and alerts.
  - Drift - data drift (PSI against a threshold calibrated on the same season) and model
    drift (recent forecast error vs the registered error); logs each event, notifies the
    team and asks for an extra training run when drift is serious.

Every model must beat the naive baseline (value from 24 hours ago).

## Automation

GitHub Actions: feature pipeline and agents hourly, training daily and when the drift
agent asks for it. Secrets hold
the API keys; they are never committed.

## Dashboard

Streamlit on a free host: per-city 24h forecasts, the news-style report, an agent
activity panel with alerts, EDA and SHAP/LIME explanations, drift events, and failed
agent calls.

## Operational notes

- Hopsworks free tier resets in January. Keep a local copy of the best models and
  buffer new rows locally while the quota is used up, then sync on reset so the
  dashboard keeps forecasting throughout.

## Timeline

Window: ~19 Dec 2026 to ~8 Jan 2027 (20 days). Build to 100% in 7-8 days, then the
system runs live (daily collection and forecasting) while we watch for and resolve
ambiguities. Live collection is enabled early so real hourly history accumulates
during the build.

| Day | Focus |
|-----|-------|
| 1 | Data layer; start backfill; enable hourly collection |
| 2 | Full backfill (~3 years, both cities); EDA |
| 3 | Feature engineering (no leakage) |
| 4 | Feature store + models (baseline + three families) + evaluation |
| 5 | Model registry; explainability (SHAP/LIME) |
| 6 | Agents: forecast, alert, drift; logging |
| 7 | Report agent; LangGraph graph; automation wiring |
| 8 | Dashboard + deploy; report polish |
| 9-20 | Live running, monitoring, fixes, improvements |

## Conventions

Industry-standard Python 3.11: PEP 8, `ruff`-clean, type hints on public functions,
concise docstrings, small single-purpose functions, explicit error handling, tests
with `pytest`. Comments only where intent is non-obvious. Commits are small, daily,
and describe what changed.

## Progress

Tracked in [`PROGRESS.md`](PROGRESS.md), updated with each day's commits.
