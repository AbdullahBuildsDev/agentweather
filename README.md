# AgentWeather data backup
A copy of the feature-store data that does not depend on Hopsworks, refreshed daily by
the backup workflow. Weather and air-quality rows only; no secrets.
Last refreshed: 2026-12-29 11:38 UTC
## Files
- `data/feature_store/agent_call_log.parquet`: 62 rows (islamabad: 29, lahore: 33), 2026-12-23 to 2026-12-29
- `data/feature_store/drift_log.parquet`: 566 rows (islamabad: 222, lahore: 344), 2026-12-25 to 2026-12-29
- `data/feature_store/failure_log.parquet`: 1 rows (system: 1), 2026-12-23 to 2026-12-23
- `data/feature_store/forecasts.parquet`: 298 rows (islamabad: 149, lahore: 149), 2026-12-20 to 2026-12-30
- `data/feature_store/live_features.parquet`: 538 rows (islamabad: 269, lahore: 269), 2026-12-17 to 2026-12-29
- `data/feature_store/raw_observations.parquet`: 53,352 rows (islamabad: 26,676, lahore: 26,676), 2023-12-14 to 2026-12-29
- `data/processed/islamabad.parquet`: 26,328 rows (islamabad: 26,328), 2023-12-14 to 2026-12-14
- `data/processed/lahore.parquet`: 26,328 rows (lahore: 26,328), 2023-12-14 to 2026-12-14
- `data/raw/islamabad.parquet`: 26,427 rows (islamabad: 26,427), 2023-12-14 to 2026-12-19
- `data/raw/lahore.parquet`: 26,427 rows (lahore: 26,427), 2023-12-14 to 2026-12-19
- `models/model_artifacts.tar.gz`: the champion model files, gzip-compressed (champion models updated).
`data/raw` and `data/processed` are copies from the first local backfill and are not refreshed; `data/feature_store` is.
## Restore
- Data: read each Parquet file and write it back into the feature store.
- Models: `tar xzf models/model_artifacts.tar.gz` from the repo root recreates `models/artifacts/`.
