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
### 4.1 Data and pipeline problems
- **Missing precipitation probability.** The Historical Forecast API has no precipitation
  probability for the first months of the three-year window (6,346 of 52,880 rows across both
  cities). Those values are left empty, their source is recorded as `missing` and the row is
  flagged with `anomaly_flag`, so the metric is not invented. All other metrics backfilled
  with no hourly gaps for both cities (26,440 hourly rows each, December 2023 to now).
- **Seed gaps in Lahore.** The first backfill timed out and was rate limited (HTTP 429), which
  left holes in the forecast-sourced metrics. Requests now go in yearly windows with retries
  that honour the wait time, a backfill that cannot fetch a window fails instead of continuing
  with a gap, and a quality check blocks a seed that has too many missing values.
- **Cloud schema mismatch.** An old buffer restored by the workflow turned two integer
  features into floats, and the cloud group recorded them as double, so later inserts were
  refused. The merge now keeps integer columns, inserts are cast to the types the cloud group
  declares, and the buffer artifact is named by feature group version.
- **LLM reports that changed numbers.** The report text is checked against the forecast: every
  forecast value must appear, and any number that was not in the facts rejects the text and
  falls back to a template written from the same numbers. Reports are now written daily, or
  sooner when an alert appears that the current one does not cover.
- **Drift that fired on ordinary weeks.** The data drift limit is calibrated on the same
  season of earlier years, and model drift compares the error of forecasts the champions
  actually made with the error each was registered with.
- **A bogus forecast row.** An early run stored a placeholder forecast (all values 1.0). It
  was removed from the forecasts group so it does not enter the trend or the drift scores.

### 4.2 The Hopsworks budget freeze
**What happened.** The Hopsworks project was created on 19 December and has a monthly compute
budget of $10. Hopsworks throttles compute at 90% of it and freezes compute at 100%. A warning
arrived at 80% ($8.19), and on 24 December, five days after the project started, the budget
was spent ($10.88) and compute was frozen. Stored data is not deleted by a freeze, and the
budget resets in January.

**Root cause.** The Jobs page of the project listed seven PySpark jobs and nothing else, one
called `<group>_3_compute_stats` for each feature group. Hopsworks starts a statistics job after
every insert, and each one ran for about a minute and a half. The hourly run wrote several
groups, so it started four or five of these jobs every hour. In the first 20 hours after the
version 3 groups were created the seven jobs ran for 15,500 seconds, about 4.3 hours of Spark
time. The project never reads those statistics, so this was compute spent on nothing, and these were the only
jobs the project had.

**What still worked, and what slowed down.** A freeze stops jobs, not storage or queries. Inserts,
reads through the query service and the model registry kept working, and the statistics jobs
began to fail within about four seconds. The inserts themselves became slow, from 30 to 90
seconds each to between 200 and 300 seconds. The hourly run grew from 7 to 10 minutes on 23
December to 15 to 31 minutes on 25 December, and on 28 December two runs reached the 45 minute
limit and skipped their snapshot. Two runs on 27 December also failed on a storage error from
Hopsworks (a Delta log file not found). The time limit of the hourly job was raised from 45
to 90 minutes as a stopgap.

**Fixes, in the order they were made.**
1. *Statistics switched off.* New feature groups are created without statistics, and a
   maintenance command (`pipelines/disable_statistics.py`) applies the same setting to existing
   groups. Whether the setting applies to groups that already exist was tested before it was
   used everywhere: statistics were turned off on `live_features` alone, and after the next
   hourly run its job count stayed at 137 while `raw_observations`, still on, started a new one.
   Then all seven groups were switched off, and the following runs started no new jobs for any of
   them. This is what keeps the January budget from being spent again.
2. *Insert retries and a quieter failure policy.* A cloud insert is tried up to three times with
   a short wait, except when the rows do not fit the group's schema. A failed cloud write no
   longer turns the hourly run red. It raises a warning, a counter kept between runs records how
   many runs in a row have failed, and the run fails only after six in a row, so a lasting
   outage is still visible.
3. *A copy that does not depend on Hopsworks.* The `data` branch of the repository held a backup
   that had stopped on 19 December. A daily workflow now merges the hourly buffer into it, fills
   any hourly gap from Open-Meteo, refreshes the champion model archive and adds a commit, so
   earlier backups stay as restore points.
4. *A Hugging Face replica.* A private Hugging Face dataset repository holds one Parquet file
   per feature group (`feature_store/<group>_v3/data.parquet`) and the champion bundle
   (`models/`). The hourly run merges its buffer into those files with the same merge the local
   buffer uses, in a single commit, so pushing the same rows twice changes nothing. This was
   checked live: a repeat push made no commit. If Hopsworks cannot supply the champions, they are
   restored from the hub (`restored_fallback`), which was also checked live with the Hopsworks
   credentials removed. The token is read only from the `HF_TOKEN` secret, and a failed push is a
   warning. One bug came up on the way: the registry download leaves a hidden marker file that
   changes on every download, so an unchanged bundle looked new each time. Hidden files are now
   left out of the bundle hash.
5. *Hopsworks taken out of the hourly path.* In batch mode (`HOPSWORKS_WRITE_MODE=batch`, set
   only by the hourly workflow) a write stays in the local buffer and goes to the Hugging Face
   copy. A separate workflow upserts the new rows into Hopsworks every three hours, keyed on
   (city, timestamp). It sends everything newer than what Hopsworks holds, less 48 hours of
   overlap, so repeating it adds no rows, a correction to a recent hour still arrives, and a
   freeze or outage is caught up by the next batch. Because Hopsworks now lags by a few hours, the
   forecast reads `live_features` from the local buffer alone, and a test proves it does not ask
   the cloud. Other groups are read as Hopsworks' history merged with the newest local rows.
   After a trial, the sync added 227 rows and left no duplicates in any group.
6. *Overdue workflows started by the hourly run.* GitHub's own cron proved unreliable here too,
   as it had for the hourly workflow earlier, when runs came about every five to six hours. The
   daily backup ran about nine hours late, and none of the first scheduled times of the
   three-hourly Hopsworks sync produced a run. The hourly run is started on time by an external
   scheduler, which sends a workflow dispatch request every hour. It now also starts the
   Hopsworks sync, the backup and the daily training when their last run is older than three, 24
   and 24 hours. A run of any outcome counts, so a workflow that keeps failing is retried at its
   own pace.

**Result.** The hourly job fell from 25 to 45 minutes to 2 to 3 minutes, and it no longer waits on
Hopsworks, so a frozen or slow Hopsworks cannot hold up a forecast or a snapshot. Hopsworks stays
the primary feature store and model registry, as the brief asks, and receives the same data
within about four hours. The Hugging Face copy and the `data` branch are replicas, documented
here as the project's answer to the freeze.

**Limits that remain.** The agents and the daily training still read Hopsworks for the long
history and the champions, so a Hopsworks outage would shorten the history the drift check sees
(the local buffer covers only the recent days) and let the champions fall back to the Hugging Face
copy. Training works on data that is up to about four hours old. The batch sync is slow on its
own (each insert took about seven minutes during the freeze), which is why it runs apart from the
hourly job. In hindsight, statistics should have been switched off when the groups were created,
and the project's compute usage should have been checked after the first day.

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
