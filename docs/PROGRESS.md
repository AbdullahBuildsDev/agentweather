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
| Data layer (fetch) | Done (history) |
| Backfill | Done (local Parquet) |
| EDA | Not started |
| Feature engineering | Not started |
| Feature store | Not started |
| Models + evaluation | Not started |
| Explainability | Not started |
| Agents | Not started |
| Automation (Actions wired) | Not started |
| Dashboard + deploy | Not started |
| Report | Draft |

## Log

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
