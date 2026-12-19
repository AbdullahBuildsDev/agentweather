# Progress

A short daily log of what was done and how far the project has come. See
[`PLAN.md`](PLAN.md) for the full plan.

## Status

| Area | State |
|------|-------|
| Repo scaffold & structure | Done |
| Config: cities, metrics, source mapping | Done |
| Row schema: provenance + anomaly flag | Done |
| Plan & docs | Done |
| Data layer (fetch) | Done (history + per-metric provenance, backup routing, source isolation) |
| Backfill | Done (local Parquet) |
| EDA | Done |
| Feature engineering | Done |
| Models + evaluation | Done (baseline + classical) |
| Explainability | Done (SHAP) |
| Feature store + registry | Done (Hopsworks + local fallback) |
| Agents | Not started |
| Automation: hourly ingestion | Live (GitHub Actions, verified); fails loud on cloud outage |
| Automation: daily training | Runnable in CI (reads store, mirrors champions, artifact) |
| Collect → learn loop | Connected (training rebuilds from the growing raw group) |
| Dashboard + deploy | Not started |
| Report | Draft |

## Log

### 2026-12-19 — Day 4 (collect → learn loop + runnable CI training)
- **Training now sources data from the feature store.** It reads the raw-observations
  group (Hopsworks → local buffer → regenerate-from-backfill as the last resort) and
  rebuilds features and targets each run, so hourly-ingested data actually reaches the
  models instead of training forever on the static backfill.
- **Freshness gate.** The newest timestamp is checked; data older than the archive lag
  plus a margin is flagged and surfaced, so stale data is never trained on silently.
- **Continuous backfill.** Backfill now bridges the archive's ~5-day lag with recent
  forecast-source hours (via the new backup routing, recorded as that source), so history
  is gap-free up to the present and the loop has no hole.
- **CI training is runnable and durable.** The daily workflow reads from Hopsworks (not a
  gitignored local file), champions are saved locally, mirrored to the Hopsworks model
  registry (best-effort) and uploaded as a build artifact — so champion state survives the
  ephemeral runner. Registry JSON is never committed to `main`.
- **Durable-failure signal.** The hourly job now exits non-zero when Hopsworks is
  configured but unreachable (the runner's local buffer is ephemeral), and uploads the
  buffer as a safety artifact.
- **Correctness.** The baseline and every model are now scored on the same hold-out rows,
  so a missing current value no longer crashes evaluation and the comparison is fair.
- Workflow hygiene: least-privilege `permissions`, `concurrency`, `timeout-minutes`, and a
  slim `requirements-training.txt` for the daily job. Full suite green (38 tests).

### 2026-12-19 — Day 4 (live ingestion hardening)
- The hourly job now fetches a warm-up tail before the published window and publishes
  only rows whose lag/rolling features are fully formed. Previously the oldest ~24 rows
  of each 48-row window had empty `lag24`/`roll24` and overwrote complete rows already in
  the store (upsert keeps the last write), silently degrading history.
- Raw observations still cover the whole window; only the live-features group is trimmed
  to warmed-up rows. Test pins the invariant (no NaN lag24/roll24 past the warm-up).

### 2026-12-19 — Day 4 (foundation hardening: provenance & reliability)
Following a full audit of the offline core, hardening the data layer before the agents
build on it, so no stale or silently-swapped value can propagate.
- **Real per-metric provenance.** Every value now records its own origin in
  `<metric>_source` (the API it came from, a named backup, or `imputed`/`invalid`/
  `missing`). Dropped the hard-coded single `source = "primary"`; raw rows carry
  provenance and `anomaly_flag` from the fetch layer onward.
- **Backup routing + source isolation.** `fetch` reads each metric from its primary
  source and falls back to the fixed backup when the primary has no value, recording the
  switch. A source that fails is isolated (its metrics read `missing`) instead of
  aborting the city or the run.
- **Imputation semantics fixed.** Out-of-range values are left empty and labelled
  `invalid` (never forward-filled to a stale value); short gaps are forward-filled and
  labelled `imputed` so they are distinguishable from observations; `anomaly_flag` now
  means "contains an imputed/invalid/missing value", not a whole-row flag diluted by
  known-sparse fields.
- **Recent fetch** drops future hours (`timestamp <= last whole hour`) so no forecast or
  empty future row is ingested as an observation.
- Tests rewritten for the new behaviour: provenance recording, backup use, source-failure
  isolation, future-hour dropping, and the imputation labels. Full suite green (32 tests).

### 2026-12-19 — Day 0 (setup)
- Repository scaffolded: full package layout, workflows, tests, dashboard entry.
- Configured two cities (Islamabad, Lahore) and the metric → source mapping with
  provenance and anomaly handling.
- Added the action plan and this progress log.

### 2026-12-19 — Day 1 (data layer)
- Open-Meteo clients for the archive, historical forecast and air-quality endpoints.
- `fetch_city_history` assembles one hourly record per timestamp with metric columns.
- Verified a live pull for both cities: all eight metrics returned, no nulls, `us_aqi`
  present, UV index and precipitation probability from the forecast source.
- Offline tests cover the metric → field → source wiring.

### 2026-12-19 — Day 2 (backfill)
- Backfill pipeline writes ~3 years of hourly history per city to local Parquet
  (synced to the feature store later, once the free project is ready).
- Pulled both cities: 26,328 rows each (2023-12-14 to 2026-12-14). Values realistic
  (Lahore AQI peaks ~540 in winter smog; Islamabad milder).
- Known gap: `precipitation_probability` is empty for ~12% of early rows (the
  historical forecast source lacks it that far back). Handled in imputation and noted
  in the report.
- Next: EDA on each metric, then feature engineering.

### 2026-12-19 — Day 2 (EDA)
- Reusable analysis module (`analysis/eda.py`): summary stats, missing report, hourly
  and monthly profiles, correlations — shared by the notebook and the dashboard.
- EDA notebook (`notebooks/01_eda.ipynb`).
- Findings: Lahore is more polluted (mean AQI 154 vs 113; winter peaks ~540). Clear AQI
  seasonality (high Nov–Jan, low Mar–Apr). Temperature correlates with UV (0.55) and
  inversely with humidity (−0.34). AQI shows weak correlation with every weather metric,
  so it is likely the hardest of the six to forecast.
- Next: feature engineering (lags, rolling, sin/cos, targets) with no leakage.

### 2026-12-19 — Day 3 (feature engineering)
- `fusion.align_hourly`: reindex to a gap-free hourly UTC timeline.
- `imputation.impute`: forward-fill short gaps (past-only), flag long gaps and
  out-of-range values with `anomaly_flag`.
- `engineering`: calendar, sin/cos (hour, month, wind direction), lags (1/3/24h),
  rolling mean/std (6/24h), rate of change; 24h-ahead targets.
- `build.build_training_set`: raw → processed features per city.
- Ran on backfill: 84 features + 8 targets per city. Leakage check passes (newest 24
  rows have no target). 7 feature tests pass (lag, rolling, target shift, sin/cos range,
  alignment, range-flagging).
- Next: feature store (Hopsworks groups + local cache) and models.

### 2026-12-19 — Day 3 (models + evaluation)
- `dataset`: time-based split (oldest train / newest test, never shuffled), feature
  selection, (X, y) builder.
- `baseline`: naive 24h persistence — the bar every model must beat.
- `classical`: Ridge and Random Forest as pipelines (median imputer + scaler fitted on
  train only, so no leakage).
- `evaluate`: RMSE, MAE, R2.
- `training_pipeline`: per city and metric, scores the baseline and both models, saves the
  best winner, writes `reports/model_metrics.csv` and `reports/model_metrics.md`.
- Result: **best model beats the naive baseline on 16/16 city-metric targets.** Temperature
  and UV index forecast strongly (R2 ~0.92-0.96); precipitation and wind direction are hard
  but still improve on persistence. 5 model tests pass.
- Next: feature store (Hopsworks) and model registry (champion/challenger), then explainability.

### 2026-12-19 — Day 3 (explainability)
- `models/explain`: SHAP feature importance per model (tree explainer for the forest,
  linear explainer for ridge), ranked by mean absolute SHAP on recent data.
- Wrote `reports/feature_importance.csv` and a top-features-per-target `.md` summary.
- Findings read sensibly: temperature is driven by its own recent value and 24h lag plus
  UV; AQI by its own lag and seasonality (`month_cos`); UV by its own lags — which
  confirms the engineered features carry the signal. 2 explainability tests pass.
- Accounts ready and verified: Groq (LLM) and Hopsworks (project `agentweather_abdullah`).
- Next: feature store + model registry (Hopsworks), then the agent layer.

### 2026-12-19 — Day 3 (feature store + registry)
- Reliability policy baked in: one primary + one verified fallback per component; on total
  failure, leave empty and flag — never fill wrong data (see PLAN "Reliability").
- `store/local_store`: local Parquet store, always written — the buffer and fallback.
- `store/hopsworks_client`: fail-safe login (returns None instead of raising).
- `store/feature_store`: writes local always and inserts into Hopsworks when reachable;
  reads prefer Hopsworks, fall back to local.
- `store_pipeline`: published `raw_observations` and `training_features` for both cities.
  Verified live: feature groups created on Hopsworks (project 62613) and buffered locally.
- `models/registry`: champion/challenger with a baseline gate — a challenger is promoted
  only if it beats both the champion and the naive baseline; wired into training.
- 5 store tests pass (upsert, missing read, promotion gate, champion keep, local fallback).
- Next: the agent layer (LangGraph forecast/alert/report/drift + Groq LLM wrapper).

### 2026-12-19 — Day 3 (hourly ingestion)
- `fetch_city_recent`: pulls the latest hours from the forecast/air-quality sources
  (the archive lags ~5 days), documented as the recent-data source, not a silent swap.
- `feature_pipeline`: fetch recent -> engineer live features -> upsert the raw and live
  feature groups to the store (local always, Hopsworks when reachable).
- Verified live for both cities: recent 48h ingested to Hopsworks + local; the live
  feature group inserts cleanly once created.
- Slim `requirements-pipeline.txt` keeps the hourly GitHub Action fast; workflow updated.
- 24 tests pass across fetch, features, models, explainability and store.
- Secrets added to the repo and the hourly workflow verified on GitHub Actions: the run
  succeeded and ingested 48 recent hours per city to Hopsworks + local. **Live collection
  is now self-running on the hourly schedule** — real history will accumulate on its own.
- Next: the agent layer, then the dashboard and final report.
