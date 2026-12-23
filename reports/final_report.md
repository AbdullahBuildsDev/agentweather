# AgentWeather - Final Report

_Work in progress; filled in as the project develops._

## 1. Data sources

All data comes from Open-Meteo. Each metric is pinned to one primary source with a
fixed backup order, used identically in the historical backfill and the hourly job.
Sources are never swapped silently; the origin of every value is stored on the row.

| Metric | Primary source | Backup | API field |
|--------|----------------|--------|-----------|
| Temperature | Historical Weather (ERA5) | Historical Forecast | `temperature_2m` |
| Precipitation (mm) | Historical Weather (ERA5) | Historical Forecast | `precipitation` |
| Precipitation probability | Historical Forecast | - | `precipitation_probability` |
| Humidity | Historical Weather (ERA5) | Historical Forecast | `relative_humidity_2m` |
| UV index | Historical Forecast | - | `uv_index` |
| Wind speed | Historical Weather (ERA5) | Historical Forecast | `wind_speed_10m` |
| Wind direction | Historical Weather (ERA5) | Historical Forecast | `wind_direction_10m` |
| AQI | Historical Air Quality | - | `us_aqi` |

UV index and precipitation probability are taken from the Historical Forecast API
because they are empty in the archive endpoint. Cities: Islamabad and Lahore.

The archive and Historical Forecast endpoints return identical values for temperature,
humidity, wind and precipitation (checked over 2024 and 2026 windows), so the backup source
protects against an endpoint outage or an empty value, not against a different measurement.

## 2. Imputation strategy

- Short gap: forward-fill a few hours using only already-known values.
- Long outage or a value that fails validation: keep the row, set `anomaly_flag`,
  leave the gap empty, and record the outage in the drift log.
- A backup source is used only when the primary has no value, and that metric's source label records it.

## 3. Model choices

_TODO: statistical (SARIMAX/Prophet), classical ML (Ridge/RF), deep learning (LSTM);
per-city scores vs the naive baseline (value from 24 hours ago)._

## 4. Issues and fixes

- `precipitation_probability` from the Historical Forecast API is empty for roughly
  the earliest 12% of the 3-year window. It is imputed with the documented strategy
  and flagged; the metric is otherwise complete. All other metrics backfilled with no
  gaps for both cities (26,328 hourly rows each, 2023-12 to 2026-12).

## 5. Agent performance

- Alert quality - _TODO_
- Drift detection - _TODO_
- LLM call failures - _TODO_

## 6. Operational notes

- Hopsworks free tier resets in January; best models and buffered rows are cached
  locally so the dashboard keeps forecasting while the quota is used up, then synced.
