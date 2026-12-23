# AgentWeather — data backup

A durable, free copy of the feature-store data, kept on this branch so nothing is lost
if the Hopsworks free-tier compute is paused or reset. Weather and air-quality rows only;
no secrets. Restore by reading these Parquet files and re-inserting them into the store.

Backed up: 2026-12-24

## Files

- `data/feature_store/forecasts.parquet` — 2 rows (islamabad: 1, lahore: 1), 2026-12-20 to 2026-12-20
- `data/feature_store/live_features.parquet` — 138 rows (islamabad: 69, lahore: 69), 2026-12-17 to 2026-12-19
- `data/feature_store/raw_observations.parquet` — 52,854 rows (islamabad: 26,427, lahore: 26,427), 2023-12-14 to 2026-12-19
- `data/processed/islamabad.parquet` — 26,328 rows (islamabad: 26,328), 2023-12-14 to 2026-12-14
- `data/processed/lahore.parquet` — 26,328 rows (lahore: 26,328), 2023-12-14 to 2026-12-14
- `data/raw/islamabad.parquet` — 26,427 rows (islamabad: 26,427), 2023-12-14 to 2026-12-19
- `data/raw/lahore.parquet` — 26,427 rows (lahore: 26,427), 2023-12-14 to 2026-12-19
- `models/model_artifacts.tar.gz` — the champion model files (14 models + registry.json), gzip-compressed.

## Restore
- Data: read each Parquet file and write it back into the feature store.
- Models: `tar xzf models/model_artifacts.tar.gz` from the repo root to recreate `models/artifacts/`.
