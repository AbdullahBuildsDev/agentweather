# AgentWeather data backup
A copy of the feature-store data that does not depend on Hopsworks, refreshed daily by
the backup workflow. Weather and air-quality rows only; no secrets.
Last refreshed: 2026-12-28 00:16 UTC
## Files
- `data/feature_store/agent_call_log.parquet`: 57 rows (islamabad: 28, lahore: 29), 2026-12-23 to 2026-12-27
- `data/feature_store/drift_log.parquet`: 366 rows (islamabad: 142, lahore: 224), 2026-12-25 to 2026-12-27
- `data/feature_store/failure_log.parquet`: 1 rows (system: 1), 2026-12-23 to 2026-12-23
- `data/feature_store/forecasts.parquet`: 232 rows (islamabad: 116, lahore: 116), 2026-12-20 to 2026-12-28
- `data/feature_store/live_features.parquet`: 466 rows (islamabad: 233, lahore: 233), 2026-12-17 to 2026-12-27
- `data/feature_store/raw_observations.parquet`: 53,280 rows (islamabad: 26,640, lahore: 26,640), 2023-12-14 to 2026-12-27
- `data/processed/islamabad.parquet`: 26,328 rows (islamabad: 26,328), 2023-12-14 to 2026-12-14
- `data/processed/lahore.parquet`: 26,328 rows (lahore: 26,328), 2023-12-14 to 2026-12-14
- `data/raw/islamabad.parquet`: 26,427 rows (islamabad: 26,427), 2023-12-14 to 2026-12-19
- `data/raw/lahore.parquet`: 26,427 rows (lahore: 26,427), 2023-12-14 to 2026-12-19
- `models/model_artifacts.tar.gz`: the champion model files, gzip-compressed (champion models updated).
`data/raw` and `data/processed` are copies from the first local backfill and are not refreshed; `data/feature_store` is.
## Restore
- Data: read each Parquet file and write it back into the feature store.
- Models: `tar xzf models/model_artifacts.tar.gz` from the repo root recreates `models/artifacts/`.
