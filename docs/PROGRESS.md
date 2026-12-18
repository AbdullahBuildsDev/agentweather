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
| Backfill + EDA | Not started |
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
- Next: full backfill (~3 years, both cities) and EDA.
