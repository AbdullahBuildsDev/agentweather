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
Each of the eight metrics has its own model per city, trained to predict the value 24 hours
ahead. The last 20% of the history is held out in time (never shuffled); a separate validation
split inside the earlier part chooses the model family, and the untouched test window gives
the scores in `reports/model_metrics.md`. Every model is compared with two references:
naive persistence (the value 24 hours ago, as the brief asks) and an hour-of-day climatology.

| Family | Model | Role | Beats persistence (of 16 targets) |
|--------|-------|------|-----------------------------------|
| Classical ML | Ridge | candidate for the live bundle | 14 |
| Classical ML | Random forest | candidate for the live bundle | 14 |
| Deep learning | MLP on lagged features, early stopping on the newest rows | benchmark | 12 |
| Statistical | SARIMAX(2,1,1)x(1,0,0,24), rolling origin | benchmark | 4 |

On the test window Ridge scores best for 13 targets and the random forest for 3 (the UV index
in both cities and Islamabad wind direction). The MLP and SARIMAX are scored on the same rows
and reported as benchmarks; the live bundle holds the classical models. Prophet and an LSTM
were not added: the brief lists them as examples, and one model from each of the three
families it names is enough to show the comparison.

A new model replaces the current champion only if it also scores better on the held-out test
window, which is stricter than the validation check in the brief. The registry keeps the
newest three versions and publishes a new one only when a champion is new or changes family,
or weekly for re-fitted ones.

Results (test window, 16 city and metric targets):
- 14 of 16 beat persistence, 13 of 16 beat the climatology.
- Temperature, humidity and the UV index are forecast well (R2 about 0.77 to 0.96).
- AQI is useful but weaker (R2 0.66 in Islamabad, 0.52 in Lahore).
- Precipitation, wind speed and wind direction in both cities, plus Lahore's precipitation
  probability, have low skill (R2 below 0.3; 7 of 16 targets). Nothing beats persistence for wind direction in either city, and three targets are
  served by the persistence fallback and labelled as such on the dashboard and in the report.

SHAP explains the champions for the 13 targets that have a promoted model and is rebuilt on
each training run; the dashboard shows it per city and metric and warns when the file was
computed for a different model than the current champion.

## 4. Issues and fixes
- **Missing precipitation probability.** The Historical Forecast API has no precipitation
  probability for the first months of the three-year window (6,346 of 52,880 rows across both
  cities). Those values are left empty, their source is recorded as `missing` and the row is
  flagged with `anomaly_flag`, so the metric is not invented. All other metrics backfilled
  with no hourly gaps for both cities (26,440 hourly rows each, December 2023 to now).
- **Seed gaps in Lahore.** The first backfill timed out and was rate limited (HTTP 429), which
  left holes in the forecast-sourced metrics. Requests now go in yearly windows with retries
  that honour the wait time, a backfill that cannot fetch a window fails instead of continuing
  with a gap, and a quality check blocks a seed that has too many missing values.
- **Slow cloud inserts.** Writing many small batches took minutes and timed out. Each group is
  now written in one insert, with the write time logged; jobs have a 30 minute timeout.
- **Cloud schema mismatch.** An old buffer restored by the workflow turned two integer
  features into floats, and the cloud group recorded them as double, so later inserts were
  refused. The merge now keeps integer columns, inserts are cast to the types the cloud group
  declares, and the buffer artifact is named by feature group version.
- **GitHub's own cron is not hourly.** Scheduled runs arrived about every five to six hours.
  An external scheduler now dispatches the workflow every hour, and the GitHub schedule stays
  as a fallback in the same concurrency group so they never overlap.
- **LLM reports that changed numbers.** The report text is checked against the forecast: every
  forecast value must appear, and any number that was not in the facts rejects the text and
  falls back to a template written from the same numbers. Reports are now written daily, or
  sooner when an alert appears that the current one does not cover.
- **Drift that fired on ordinary weeks.** The data drift limit is calibrated on the same
  season of earlier years, and model drift compares the error of forecasts the champions
  actually made with the error each was registered with.
- **A bogus forecast row.** An early run stored a placeholder forecast (all values 1.0). It
  was removed from the forecasts group so it does not enter the trend or the drift scores.

## 5. Agent performance
- Alert quality - _TODO: fill in from the live window (alerts raised, rules involved, a check
  of a sample against the observed values)._
- Drift detection - _TODO: drift events, the thresholds used, retraining requests and what
  they led to, from the drift log._
- LLM call failures - _TODO: call counts, usable-reply rate, latency and template fallbacks,
  from the agent call log and failure log (the dashboard's Agent activity tab shows them)._

## 6. Operational notes
- The hourly workflow ingests, then runs the four agents in one job. It is started every hour
  by an external scheduler (a request to the workflow dispatch API with a repository-limited
  token) and also by GitHub's own cron as a fallback. The daily training run is at 02:00 UTC
  and the drift agent can request an extra run, at most once a day.
- Logs (agent calls, drift events, failures) and the forecast ledger are feature groups in
  Hopsworks. Each hourly run also publishes a JSON snapshot to a branch of the repository,
  and the daily run publishes the model metrics and SHAP files to another; the deployed
  dashboard reads those files and needs no secrets.
- When drift is found, one GitHub issue is opened, refreshed while it lasts and closed when
  it clears.
- The repository is public. A scheduled workflow in a public repository is disabled after 60
  days without activity, and the dispatch token has an expiry date; both matter after the
  live window ends in early January.
- The Hopsworks free tier has a monthly quota. The local buffer keeps the last rows so the
  dashboard still shows a forecast if the quota is used up.
