# AgentWeather data backup
A copy of the feature-store data that does not depend on Hopsworks, refreshed daily by
the backup workflow. Weather and air-quality rows only; no secrets.
Last refreshed: 2027-01-02 10:49 UTC
## Files
- `data/feature_store/agent_call_log.parquet`: 72 rows (islamabad: 33, lahore: 39), 2026-12-23 to 2027-01-02
- `data/feature_store/drift_log.parquet`: 848 rows (islamabad: 288, lahore: 560), 2026-12-25 to 2027-01-02
- `data/feature_store/failure_log.parquet`: 2 rows (system: 2), 2026-12-23 to 2027-01-02
- `data/feature_store/forecasts.parquet`: 486 rows (islamabad: 243, lahore: 243), 2026-12-20 to 2027-01-03
- `data/feature_store/live_features.parquet`: 728 rows (islamabad: 364, lahore: 364), 2026-12-17 to 2027-01-02
- `data/feature_store/raw_observations.parquet`: 53,542 rows (islamabad: 26,771, lahore: 26,771), 2023-12-14 to 2027-01-02
- `data/processed/islamabad.parquet`: 26,328 rows (islamabad: 26,328), 2023-12-14 to 2026-12-14
- `data/processed/lahore.parquet`: 26,328 rows (lahore: 26,328), 2023-12-14 to 2026-12-14
- `data/raw/islamabad.parquet`: 26,427 rows (islamabad: 26,427), 2023-12-14 to 2026-12-19
- `data/raw/lahore.parquet`: 26,427 rows (lahore: 26,427), 2023-12-14 to 2026-12-19
- `models/model_artifacts.tar.gz`: the champion model files, gzip-compressed (champion models unchanged).
`data/raw` and `data/processed` are copies from the first local backfill and are not refreshed; `data/feature_store` is.
## Restore
- Data: read each Parquet file and write it back into the feature store.
- Models: `tar xzf models/model_artifacts.tar.gz` from the repo root recreates `models/artifacts/`.
