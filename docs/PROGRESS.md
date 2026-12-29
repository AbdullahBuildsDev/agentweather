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
| EDA | Done (notebook runs top to bottom with stored outputs; dashboard EDA tab) |
| Feature engineering | Done (adds day-of-week and day-of-year) |
| Models + evaluation | Done (three families on the same test rows: classical champions, MLP and rolling-origin SARIMAX benchmarks; family chosen on validation, promoted on the test window; honest 14/16 beat persistence, 7 low-skill) |
| Explainability | Done (SHAP; robust to dropped columns) |
| Feature store + registry | Done (Hopsworks + local fallback; training reads stored features; registry version only on a champion change, old versions pruned) |
| Inference path | Done (champion -> baseline fallback -> empty+flag, never invented) |
| Agents | Done (forecast / alert / report / drift LangGraph + Groq; drift logs events, notifies and can request training; agent-call, drift and failure logs stored) |
| Automation: hourly ingestion | Live (GitHub Actions, verified); fails loud on cloud outage |
| Automation: daily training | Runnable in CI (reads store, mirrors champions, artifact) |
| Collect -> learn loop | Connected (raw group seeded from backfill, then grown by live rows) |
| Dashboard | Done (Streamlit: forecasts, alerts, report, EDA, skill, SHAP, drift, health incl. failures across runs); not yet deployed, and the snapshot publisher is still open |
| Report | Draft |

## Log

### 2026-12-23 - Day 8 (seed gap, slow ingestion, report rejections)
Looked at what the live runs were actually doing after the merge and fixed three causes.
- **Lahore was seeded with gaps.** The first v3 bootstrap succeeded but its log had two
  warnings, both Lahore: the 3-year historical-forecast request timed out at 30s and the
  recent-days request got a 429. The fetch marked those metrics missing and carried on, so
  Lahore's UV index and precipitation probability (and its last week of weather) were seeded
  empty. The client now fetches long ranges a year at a time with a pause, waits out a 429,
  allows 60s per request and does not retry rejected requests. Backfills are strict: a failed
  source raises instead of reading as missing, and the bootstrap refuses a history in which a
  metric is mostly empty. Checked against the live API: 14 months of Lahore in two windows per
  source, each request under 2s, 0% empty in every metric.
- **Ingestion had slowed to 7-14 minutes.** The log timeline shows each Hopsworks insert
  taking about 3 minutes (four per run); on 19 December the same four took 2.4 minutes in
  total, and one run was cancelled at the 15-minute limit. The pipeline now makes one insert
  per group for both cities, prints how long each write took, and the ingestion and agents
  jobs have a 30-minute limit (the agents job can make four inserts against a 10-minute
  limit). Why inserts slow down is not proven; it looks like cost that grows with the number
  of commits, and the v3 groups start fresh. Watch the `wrote '...' in Ns` lines.
- **LLM reports were always replaced by the template.** 23 of 24 city reports in the last
  twelve agents runs were rejected by the old substring check, which looked for "323.0" in
  text that said "323". The exact-number check from the review pass accepts the real model's
  text, and a report now only has to contain the AQI and temperature values (a bearing left
  out in words is thin, not wrong). Against the live model 12 of 12 reports for the real
  forecasts are accepted; that is a small sample.
### 2026-12-23 - Day 8 (review fixes)
Worked through the findings of a full audit on the `review-fixes` branch. Every acceptance
check below was run, on the real backfill unless noted, with no credentials and nothing sent
to the cloud.
- **Drift is calibrated (#1).** The fixed 0.2 PSI cut-off is replaced by max(0.2, the 95th
  percentile of the PSI that same-length windows of the reference score against the rest of
  it). Replaying 100 past weeks per city with no injected change: at most 15% of weeks flagged
  per metric (mean 5.4%; before: AQI 97%, temperature 92%, humidity 88%). A +15 C temperature
  shift is still flagged in both cities. Limit: a 7-day window only exposes a shift of about
  10 C or more in temperature (+8 C is not flagged), so smaller changes are for model drift to
  catch. Metrics with a reference too short or too zero-inflated to calibrate (precipitation)
  stay `insufficient_data`.
- **The drift agent acts (#2).** Added model drift: the error of the forecasts the champions
  made over the last week against the hold-out error each was registered with, drift above
  `MODEL_DRIFT_FACTOR` (1.5, previously unused), needing 24 matched pairs. Each event goes to
  the drift log with the action taken and the run prints a workflow warning for the team. If
  a champion's error drifted, or three or more metrics of one city did, the agent dispatches
  the training workflow (`workflow_dispatch`). Dispatch is opt-in (`RETRAIN_ON_DRIFT=1` plus a
  token, set only in the agents workflow, which now has `actions: write`) and has a 24h
  cooldown; elsewhere the outcome is `retrain_recommended`. Tested with a mocked GitHub API;
  the live dispatch has not been exercised yet. On the real data today there is nothing to
  flag: data drift is `ok` everywhere it can be judged and model drift is
  `insufficient_data` (no forecast history yet).
- **Logs are stored (#3).** `monitoring/logging.py` buffers LLM calls (prompt, response,
  latency, status), drift events and failures and writes them once per run to
  `agent_call_log`, `drift_log` and `failure_log` (local buffer always, Hopsworks when
  reachable). A real offline run left 2 call rows and 4 failure rows in the store. The Health
  tab shows failures across runs and recent calls with a success rate; the Drift tab shows
  model drift and the event log.
- **SARIMAX is a real 24h-ahead forecast (#4).** It forecast one multi-step curve over up to
  5,334 hours (forecast std 0.009 against 6.9 actual for temperature). It is now
  SARIMAX(2,1,1)x(1,0,0,24) fitted on the recent history and run per test row from data up to
  that row (filtered Kalman state, exact to statsmodels' own forecast, checked). Forecast
  spread now matches the series (ratio about 1.0 for smooth metrics), all 16 targets are
  scored on the same rows as the other families, median R2 went from -0.13 to 0.16 and
  temperature from about 0 to 0.86. It still loses to persistence on 12 of 16 targets.
- **EDA (#7).** The notebook failed because `eda.py` bound its default path at import time.
  Fixed; it now has a section per metric, correlations and modelling implications, was
  executed top to bottom from `notebooks/` and from the repo root, and keeps its outputs. The
  dashboard has an EDA tab fed by `reports/eda_summary.json`. Wind direction uses circular
  statistics.
- **Report faithfulness (#8).** Numbers in LLM text are parsed and compared exactly: every
  forecast value must appear and any number that was not in the facts rejects the text (29.3
  for 9.3, invented figures and ranges now fall back to the template). A correct number
  attached to the wrong metric cannot be detected from numbers alone.
- **Alerts (#9, #10).** Rules for every metric, including cold and dry air (below-threshold
  rules) and one rule per audience (public, sensitive groups, outdoor workers). Wind direction
  has no rule of its own, since a bearing is not a hazard; it is attached to wind-speed
  alerts. A non-numeric value skips only its own metric and is recorded in `errors`.
- **Smaller fixes.** Training reads engineered features and targets from the store and
  recomputes only the recent tail (equal to a full rebuild in a test; #13). Day-of-week and
  day-of-year features (#14; accuracy is unchanged, champion RMSE moved +0.3% on median and
  15 of 16 champion families are the same). The MLP stops early on the newest rows, not a
  random slice (#15); it now beats persistence on 12 of 16 targets (8 before) but is still a
  benchmark only. A registry version is made only when a champion is new or changes family, or
  weekly for re-fitted ones, and only the newest three versions are kept (#18). Raw rows carry
  `anomaly_flag` and the flag is recomputed after a merge (#19). The persistence fallback
  declines an out-of-range reading instead of clipping it into a plausible number (#22).
- **Docs (#16, #17, #20).** README and PLAN describe what exists. The promotion rule is worded
  as it works: the family is chosen on validation and a model is promoted on the held-out
  test window, which is stricter than the brief's "better on validation". The archive and
  Historical Forecast endpoints return identical values for the variables they share
  (largest difference 0.0 in 2024 and 2026 windows), so the backup is not an independent
  source.
- **Reports regenerated** from this code on the local backfill (data to 19 Dec): 14/16 beat
  persistence, 13/16 beat climatology, 7/16 low-skill, 13 champions with SHAP, three
  baseline-served targets.
- **Not touched, as agreed:** the snapshot publisher, version pins and the trend panel on a
  deploy.
- **When merging:** feature-group version moves to 3 (new columns), so run the bootstrap
  workflow once to seed the new raw group; the old v2 groups are left alone. The SARIMAX tests
  skip in CI because the slim `requirements.txt` has no statsmodels; they ran locally.
### 2026-12-23 - Day 8 (dashboard correctness and honesty hardening)
Worked through an audit of the dashboard for public deploy and fixed the real issues so the
page cannot mislead a visitor:
- **Alert colours were wrong.** Severities are advisory / warning / severe, but only
  "warning" was a colour key, so advisory and severe rendered grey. Added a severity colour
  map (amber / orange / red).
- **"No alerts" could be a false all-clear.** The green banner now shows only on a genuine
  all-clear; a missing or unusable forecast says "alerts unavailable", and a stale one adds a
  caveat.
- **Freshness is shown, not frozen.** The page reads `snapshot_at` and shows "Updated N ago",
  and warns when the snapshot is over 3 hours old (the pipeline may have stopped) - instead of
  a value frozen at generation time.
- **The live fallback is guarded** so a deploy without a backend shows a message, not a
  traceback, and the committed snapshot is tried even when a `SNAPSHOT_URL` is set but fails.
- **Card accent** now follows the selected city (it always used the Islamabad colour).
- **Full US-AQI scale.** AQI colour bands now cover all six official bands through hazardous
  (Lahore's winter smog reaches ~500), with the category name on the card; the old scale
  stopped at red.
- **Plain language for a public page**: model names ("linear model", "neural net"), a compass
  bearing on wind direction, "low confidence" instead of "low-skill", a sortable numeric
  comparison table, coloured drift statuses, and a footer disclaimer with Open-Meteo
  attribution. Snapshot-sourced text is HTML-escaped.
- **Stale SHAP fixed at the root.** The explainability report had drifted from the champions
  (it is in no workflow). The training pipeline now regenerates it with each run, and the tab
  warns if the explained model ever differs from the current champion, and the committed
  report is regenerated from the current champions. SHAP covers the 13 targets that have a
  promoted model; the other 3 (one precipitation, two wind-direction) do not beat the
  baseline, so they fall back to naive persistence and have no model to explain. Removed the
  dead top-level dashboard stub; README points at `streamlit_app.py`.
- Suite 86 green, `ruff` clean.

### 2026-12-20 - Day 5 (three model families for the comparison)
The brief requires training and evaluating at least three model families (statistical,
classical ML, deep learning) against the naive baseline; only the classical family (Ridge,
Random Forest) was wired. Added the missing two as benchmarks scored on the identical test
window, so all three families appear in the metrics report:
- **Deep learning** (`models/deep.py`): an MLP regressor built as the same leakage-safe
  pipeline (median impute -> scale -> net), so it uses the same fit/predict interface and
  needs no new dependency.
- **Statistical** (`models/statistical.py`): a SARIMAX forecast of each metric from its own
  recent history, fit on a bounded recent window to stay fast, and defensive - a missing
  `statsmodels` or a non-converging fit returns None and is reported as unavailable, never a
  wrong number.
- Both are benchmarks only: the promotion gate and the production champion stay classical, so
  inference, SHAP and the live model bundle are unchanged. Each metrics row now carries a
  `family` column. `statsmodels` added to the training requirements (not the deploy set).
- Three new model tests (family coverage, SARIMAX forecast, short-series fallback); suite 86
  green, `ruff` clean.

### 2026-12-20 - Day 5 (dashboard polish + deploy-ready)
Reworked the dashboard and made it publishable:
- Forecast metrics are colour-accented cards (AQI by its US-AQI band, low-skill in amber),
  aligned on a fixed grid, with the value and unit on one line and the model named below.
- A "Compare & map" view: a side-by-side table of both cities and a map with each city
  marker coloured by its forecast value. A "Trend" view plots a metric's forecast over time
  from the stored history (fills in as hourly runs land).
- The page reads a committed snapshot (`reports/forecast_snapshot.json`, or a `SNAPSHOT_URL`)
  when present and only runs the agent graph live as a local fallback - so a published copy
  needs no store, registry or LLM and cannot break when the cloud quota is used up. The live
  imports are lazy, and a root `streamlit_app.py` entrypoint plus a slimmed `requirements.txt`
  (the unused deep/statistical/lime deps removed) make it deployable on Streamlit Cloud.
- New chart/table/snapshot builders stay Streamlit-free and are unit-tested (84 green).

### 2026-12-20 - Day 5 (dashboard)
A Streamlit dashboard (`dashboard/app.py`, launched with `streamlit run`) that runs the
agent graph on each refresh and shows it in one place: per-metric forecast tiles labelled
with the model behind each value and a low-skill or stale badge; the written outlook and the
active alerts; champion R² per target by city (one axis, the two categorical colours, a
low-skill threshold line) with the honest metrics table; top SHAP features per city and
metric; the drift table; and a health panel listing the run's issues. Chart and table
builders live in `dashboard/charts.py`, kept free of Streamlit so they are unit-tested; the
palette and status colours follow the data-viz slots. Reads the committed skill and SHAP
reports and the live store - nothing is fabricated.

### 2026-12-20 - Day 5 (connect the learn loop for real)
The raw-observations group held only a couple of hundred rows, so daily training fell past
its per-city minimum and re-pulled three years from the backfill every run - the live rows
the hourly pipeline was accumulating never reached the models. Now when training has to
regenerate from the backfill it writes that history back into the raw group, so the next
run reads the growing store and the live rows build on top of it. A one-time
`pipelines.bootstrap` (and a manual `bootstrap.yml` workflow) does the same seed on demand,
idempotently, and fails loud if the backfill is empty or a configured cloud seed did not
run. Two tests cover the seed and the empty-backfill failure.

### 2026-12-20 - Day 5 (agents run on a schedule and persist their output)
The agent layer now has somewhere to run and somewhere to write, so a dashboard has real
data to read:
- **Forecasts are persisted.** `agents/persist.py` flattens each run's ledger into one row
  per city, keyed by the time it forecasts for (run time + 24h), with the predicted value
  and the model behind it per metric, the staleness flag and the generation time. Rows go
  through the feature store into the `forecasts` group (local buffer always, Hopsworks when
  reachable) - the previously unused `FG_FORECASTS`.
- **Champions are restored before forecasting.** `graph.main` now restores the champion
  bundle first; a fresh runner would otherwise have no local artifacts and fall back to the
  baseline for every metric.
- **An hourly workflow runs it.** `.github/workflows/agents.yml` runs the graph each hour
  (20 minutes past, after ingestion), with its own slim `requirements-agents.txt`. The run
  exits non-zero if no forecast could be produced.

### 2026-12-20 - Day 5 (drift: season-aware reference)
Data drift was comparing the recent week against all earlier history, so ordinary weather
seasonality (a winter week against three years of mixed seasons) could register as drift.
The reference was changed to the same season: the current window's months and the month on
either side, wrapping December to January, across all earlier years.

Correction (2026-12-23): this did not remove the false alarms. Replaying 100 past weeks per
city with no injected change still flagged AQI in 97% of weeks, temperature in 92% and
humidity in 88%, because a week of hourly weather is strongly autocorrelated and a week
differs from the seasonal mix far more than 0.2 PSI. The threshold is now calibrated (see the
2026-12-23 review entry).
### 2026-12-20 - Day 5 (agent-layer hardening, part 2)
Two more reliability gaps in the agent layer, each with a test:
- **Stale data is flagged, not hidden.** The inference path records the age of the newest
  live row; past `LIVE_STALE_HOURS` (6h) the forecast is marked `stale`, the forecast node
  records it in the ledger, and the report says the data is old rather than presenting a
  stale forecast as current.
- **The LLM report is checked against the numbers.** After the model phrases the summary,
  every forecast value it was given must appear verbatim; if any is missing or altered the
  deterministic template is used instead and the swap is recorded. An unfaithful report is
  never shipped.

### 2026-12-20 - Day 5 (agent-layer hardening)
Tightened the new agent layer against the reliability policy, with a test for each case:
- **No invented champion input.** Inference now declines the champion when a required
  feature is missing from the live row (the pipeline's median imputer would otherwise fill
  it silently); it falls back to the baseline on the real current value instead. Champion
  output is clipped to each metric's physical range and rejected if non-finite.
- **No false alerts from a NaN.** The alert node skips a missing or non-finite value rather
  than letting `nan < threshold` (which is False) fire the rule.
- **Drift is honest about zero-inflated series.** When the reference collapses to a single
  PSI bin (a near-constant or heavily zero-inflated metric such as hourly precipitation),
  drift is reported as `insufficient_data`, not a false "no drift".
- **Failures are visible.** The report node records LLM-unavailable and per-city failures in
  the ledger, the template now states when a value was carried forward or is low-confidence,
  and `graph.main` exits non-zero when no forecast could be produced. The alert and report
  nodes are guarded so one failure cannot discard the whole run.
- **Model restore fetches the latest bundle.** `model_store.load` now lists the bundle's
  versions and restores the newest (it was defaulting to version 1), and only an empty list
  counts as "missing" - a transient cloud error maps to "error" so a partial bundle is never
  published over the complete one.
- Normalised docs and comments to plain ASCII punctuation. Suite is 65 green, `ruff` clean.

### 2026-12-20 - Day 5 (Phase 7: the agent layer)
Built the "Act" layer - four LangGraph nodes over one shared Forecast Ledger, wired linearly
(forecast -> alert -> report -> drift) so each step sees the previous results.
- **Inference path** (`models/inference.py`): serves a 24h-ahead forecast from the latest
  live features - the champion model where one is registered and present, the naive baseline
  otherwise, and an empty, flagged value when neither is possible. A number is never invented.
  Low-skill targets are marked from the last metrics report.
- **Forecast agent** loads the live feature group per city and runs the inference path;
  a city that cannot be forecast is recorded in the ledger's `errors`, not dropped.
- **Alert agent** applies fixed hazard rules (`settings.ALERT_RULES`) for public, sensitive
  groups and outdoor workers, keeping the most severe rule per metric; nothing is invented.
- **Report agent** asks Groq (`gpt-oss-120b` -> `gpt-oss-20b`) to phrase a news-style summary
  from the real numbers, and falls back to a deterministic template built from the same
  numbers when the LLM is unavailable - so a report is always produced and always factual.
- **Drift agent** computes per-metric PSI (`monitoring/drift.py`) between the last week and
  older history, reporting `insufficient_data` instead of a false "no drift".
- Ran the graph end to end offline: real champion forecasts for both cities, AQI alerts
  fired, reports written from the template (no key set). Eight new agent tests; the whole
  suite is 61 green and `ruff check .` is clean.

### 2026-12-19 - Day 4 (CI was red; first-run bootstrap deadlock)
Two blockers the earlier commits had introduced, now fixed:
- **CI had been red since lint became blocking.** `ruff check .` failed on the EDA
  notebook's import order, so the test step was skipped and pytest had not run in CI. Fixed
  the notebook's imports; `ruff check .` over the whole repo is now clean.
- **First-run publish deadlock.** The safe-publish guard skipped the cloud push whenever the
  champion bundle could not be restored - but a fresh project has no bundle yet, so every run
  would skip and exit non-zero forever. `model_store.load` now returns a status: a *missing*
  bundle (first run) and an *offline* run both publish normally; only a genuine restore
  *error* (a bundle exists but would not download) blocks the publish.
- **Merge-label edge cases.** A stored-only row (outside the write's window) now keeps its
  own `invalid`/`imputed`/`missing` label instead of having it wiped to null, and the label
  loop no longer trips a boolean/int type error when a metric column is absent.

### 2026-12-19 - Day 4 (model-selection and baseline correctness, round 3)
Fixed the remaining correctness issues on the training side:
- **Champion no longer freezes.** When the winning family is the champion's own, it is now
  re-shipped (refit on the newer data) instead of being rejected because its RMSE ties the
  champion's; a different family still has to strictly beat the champion. A champion whose
  artifact is missing is re-established rather than kept as a phantom.
- **No partial cloud bundle.** If the cloud was expected but the champions could not be
  restored and none were held locally, the run keeps the local artifacts, skips the cloud
  publish (so it cannot overwrite the complete bundle with only this run's targets), and
  exits non-zero so the restore failure is visible.
- **Fair climatology for wind direction.** The hour-of-day climatology now uses the circular
  mean of the angles for a circular metric, not the arithmetic mean. The wind-direction
  climatology RMSE dropped from ~117/103 to ~77/87, and both wind-direction rows now
  correctly show "beats climatology: no" - the honest count is 13/16, not 15/16.
- **Source label follows the value.** On a merge, a stored value that survives keeps its own
  source label instead of taking an incoming `missing`, locally and (for the write's own
  keys) on the cloud upsert, so an outage can neither erase a value nor mislabel it.
- A run that finds no usable data no longer overwrites the last good metrics table.

### 2026-12-19 - Day 4 (collection was not persisting to the cloud)
Reading the live GitHub Actions logs (not just the code) surfaced the real problem: the
hourly job reported success but **both cloud inserts failed every run** and the data only
reached the runner's ephemeral local buffer.
- **Root cause 1 - missing writer.** The slim pipeline installed bare `hopsworks`, so the
  non-Spark client had no delta-rs writer and every insert raised *"Delta Lake (deltalake)
  ... required ... install 'hops-deltalake'"*. Fixed by installing the `hopsworks[python]`
  extra (it pulls `hops-deltalake`) in both the pipeline and training requirements.
- **Root cause 2 - schema drift.** The v1 raw group's schema no longer matched the frame
  (*"Features are not compatible with Feature Group schema"*). The move to feature-group
  **version 2** (fresh groups that infer the new per-metric schema) resets this.
- **Why it looked green.** The old code swallowed the insert error and the fail-loud check
  only caught a login failure. The round-2 `cloud_write_failed` signal now fails the run on
  an insert failure too, so a future outage shows red instead of a false success.
- **Buffer accumulation.** The hourly job now restores the previous run's buffer artifact at
  start (best-effort), so the local fallback grows across runs instead of starting empty.
- Forecasts were never affected: training regenerates from the Open-Meteo backfill, so it
  always trained on real, current data; what was missing was durable live collection.

### 2026-12-19 - Day 4 (foundation hardening, round 2)
Closed real gaps in the round-1 design:
- **Champion gate actually works in CI.** `model_store.load()` now runs at the start of
  training, restoring the champions (and index) so the gate compares against the real
  current champions on a fresh runner - before, nothing restored them and every run
  promoted anything beating persistence.
- **Fair champion comparison.** The champion is compared by its registered config retrained
  on the same dev split and scored on the same test rows as the challenger - never the
  shipped all-data model scored in-sample on itself.
- **Climatology is part of the promotion gate.** A model must beat both persistence and the
  hour-of-day climatology to be promoted; weak models fall back to the baseline.
- **Per-city data guard.** Training regenerates from backfill unless each city has ~a year
  of history, instead of training on a few weeks of combined rows.
- **Merge on upsert.** A missing (NaN) incoming value never overwrites a value already
  stored, so a source outage cannot erase good data.
- **Outage safety.** `align_hourly` guards the empty frame, and the hourly job isolates each
  city, so one source failure no longer aborts the whole run.
- **Cloud write is verified.** Feature groups are version 2 (the new per-metric schema), and
  the hourly job fails loudly if a cloud insert fails - not only on a login failure.
- **Circular R2** uses the circular mean of angles (the mean of 350 and 10 is 0, not 180).
- Stable sort in the backfill bridge; `explain.py` reads from the store; CI lint (`ruff`) is
  now blocking; removed the costly daily re-publish of the full training set.
- Corrected earlier PROGRESS overstatements (champion restore; `anomaly_flag` origin).

### 2026-12-19 - Day 4 (honest evaluation + methodology)
Re-ran training after the methodology fixes. The headline number changed, as it should.
- **Validation split + refit.** The model family is now chosen on a separate validation
  split and reported on the untouched test window; the shipped model is refit on all data
  (it no longer misses the newest ~20%).
- **Fair champion gate.** Challenger and current champion are scored on the same test
  window before promotion (the hold-out slides as history grows, so across-run RMSEs were
  not comparable). Stale `.joblib` files are deleted on promotion.
- **Circular wind error.** Wind direction is scored with wrap-aware angular error (359 vs 1
  is 2, not 358). This corrected a misleading result: with honest error, wind direction no
  longer "beats" persistence.
- **No labels from imputed values.** Targets whose future value was imputed/invalid/missing
  are dropped rather than learned as ground truth. A 24h purge gap is left at the split
  boundary.
- **Honest reporting.** Added an hour-of-day climatology reference; `model_metrics.md` and
  `.csv` are now written by the pipeline (no hand-maintained numbers) and mark low-skill
  targets (R2 < 0.3). **Result: best model beats persistence on 14/16 (not 16/16) and
  climatology on 15/16; 6/16 are low-skill (precipitation, most wind, one precip-prob).**
  These are reported as weak rather than presented as wins.

### 2026-12-19 - Day 4 (hygiene)
- Reconciled the AQICN inconsistency: AQI uses Open-Meteo only (no silent backup; empty +
  flagged on failure); AQICN documented as optional/unwired due to stale readings; removed
  the unused `AQICN_TOKEN` from the hourly workflow.
- Fixed a SHAP bug where an imputer dropping an all-NaN column would mismatch feature names.
- Workflow least-privilege permissions, concurrency and timeouts (added with the CI work).
- README/PLAN brought in line with what the code actually does.

### 2026-12-19 - Day 4 (collect -> learn loop + runnable CI training)
- **Training now sources data from the feature store.** It reads the raw-observations
  group (Hopsworks -> local buffer -> regenerate-from-backfill as the last resort) and
  rebuilds features and targets each run, so hourly-ingested data actually reaches the
  models instead of training forever on the static backfill.
- **Freshness gate.** The newest timestamp is checked; data older than the archive lag
  plus a margin is flagged and surfaced, so stale data is never trained on silently.
- **Continuous backfill.** Backfill now bridges the archive's ~5-day lag with recent
  forecast-source hours (via the new backup routing, recorded as that source), so history
  is gap-free up to the present and the loop has no hole.
- **CI training is runnable.** The daily workflow reads from Hopsworks (not a gitignored
  local file); champions are saved locally, mirrored to the Hopsworks model registry
  (best-effort) and uploaded as a build artifact. Registry JSON is never committed to `main`.
  (Restoring the champions at the start of each run was added later - see the round-2 entry.)
- **Durable-failure signal.** The hourly job now exits non-zero when Hopsworks is
  configured but unreachable (the runner's local buffer is ephemeral), and uploads the
  buffer as a safety artifact.
- **Correctness.** The baseline and every model are now scored on the same hold-out rows,
  so a missing current value no longer crashes evaluation and the comparison is fair.
- Workflow hygiene: least-privilege `permissions`, `concurrency`, `timeout-minutes`, and a
  slim `requirements-training.txt` for the daily job. Full suite green (38 tests).

### 2026-12-19 - Day 4 (live ingestion hardening)
- The hourly job now fetches a warm-up tail before the published window and publishes
  only rows whose lag/rolling features are fully formed. Previously the oldest ~24 rows
  of each 48-row window had empty `lag24`/`roll24` and overwrote complete rows already in
  the store (upsert keeps the last write), silently degrading history.
- Raw observations still cover the whole window; only the live-features group is trimmed
  to warmed-up rows. Test pins the invariant (no NaN lag24/roll24 past the warm-up).

### 2026-12-19 - Day 4 (foundation hardening: provenance & reliability)
Hardened the data layer before the agents build on it, so no stale or silently-swapped
value can propagate.
- **Real per-metric provenance.** Every value now records its own origin in
  `<metric>_source` (the API it came from, a named backup, or `imputed`/`invalid`/
  `missing`). Dropped the hard-coded single `source = "primary"`; raw rows carry per-metric
  provenance from the fetch layer, and `anomaly_flag` is derived during imputation.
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

### 2026-12-19 - Day 0 (setup)
- Repository scaffolded: full package layout, workflows, tests, dashboard entry.
- Configured two cities (Islamabad, Lahore) and the metric -> source mapping with
  provenance and anomaly handling.
- Added the action plan and this progress log.

### 2026-12-19 - Day 1 (data layer)
- Open-Meteo clients for the archive, historical forecast and air-quality endpoints.
- `fetch_city_history` assembles one hourly record per timestamp with metric columns.
- Verified a live pull for both cities: all eight metrics returned, no nulls, `us_aqi`
  present, UV index and precipitation probability from the forecast source.
- Offline tests cover the metric -> field -> source wiring.

### 2026-12-19 - Day 2 (backfill)
- Backfill pipeline writes ~3 years of hourly history per city to local Parquet
  (synced to the feature store later, once the free project is ready).
- Pulled both cities: 26,328 rows each (2023-12-14 to 2026-12-14). Values realistic
  (Lahore AQI peaks ~540 in winter smog; Islamabad milder).
- Known gap: `precipitation_probability` is empty for ~12% of early rows (the
  historical forecast source lacks it that far back). Handled in imputation and noted
  in the report.
- Next: EDA on each metric, then feature engineering.

### 2026-12-19 - Day 2 (EDA)
- Reusable analysis module (`analysis/eda.py`): summary stats, missing report, hourly
  and monthly profiles, correlations - shared by the notebook and the dashboard.
- EDA notebook (`notebooks/01_eda.ipynb`).
- Findings: Lahore is more polluted (mean AQI 154 vs 113; winter peaks ~540). Clear AQI
  seasonality (high Nov-Jan, low Mar-Apr). Temperature correlates with UV (0.55) and
  inversely with humidity (-0.34). AQI shows weak correlation with every weather metric,
  so it is likely the hardest of the six to forecast.
- Next: feature engineering (lags, rolling, sin/cos, targets) with no leakage.

### 2026-12-19 - Day 3 (feature engineering)
- `fusion.align_hourly`: reindex to a gap-free hourly UTC timeline.
- `imputation.impute`: forward-fill short gaps (past-only), flag long gaps and
  out-of-range values with `anomaly_flag`.
- `engineering`: calendar, sin/cos (hour, month, wind direction), lags (1/3/24h),
  rolling mean/std (6/24h), rate of change; 24h-ahead targets.
- `build.build_training_set`: raw -> processed features per city.
- Ran on backfill: 84 features + 8 targets per city. Leakage check passes (newest 24
  rows have no target). 7 feature tests pass (lag, rolling, target shift, sin/cos range,
  alignment, range-flagging).
- Next: feature store (Hopsworks groups + local cache) and models.

### 2026-12-19 - Day 3 (models + evaluation)
- `dataset`: time-based split (oldest train / newest test, never shuffled), feature
  selection, (X, y) builder.
- `baseline`: naive 24h persistence - the bar every model must beat.
- `classical`: Ridge and Random Forest as pipelines (median imputer + scaler fitted on
  train only, so no leakage).
- `evaluate`: RMSE, MAE, R2.
- `training_pipeline`: per city and metric, scores the baseline and both models, saves the
  best winner, writes `reports/model_metrics.csv` and `reports/model_metrics.md`.
- Result: **best model beats the naive baseline on 16/16 city-metric targets.** Temperature
  and UV index forecast strongly (R2 ~0.92-0.96); precipitation and wind direction are hard
  but still improve on persistence. 5 model tests pass.
- Next: feature store (Hopsworks) and model registry (champion/challenger), then explainability.

### 2026-12-19 - Day 3 (explainability)
- `models/explain`: SHAP feature importance per model (tree explainer for the forest,
  linear explainer for ridge), ranked by mean absolute SHAP on recent data.
- Wrote `reports/feature_importance.csv` and a top-features-per-target `.md` summary.
- Findings read sensibly: temperature is driven by its own recent value and 24h lag plus
  UV; AQI by its own lag and seasonality (`month_cos`); UV by its own lags - which
  confirms the engineered features carry the signal. 2 explainability tests pass.
- Accounts ready and verified: Groq (LLM) and Hopsworks (project `agentweather_abdullah`).
- Next: feature store + model registry (Hopsworks), then the agent layer.

### 2026-12-19 - Day 3 (feature store + registry)
- Reliability policy baked in: one primary + one verified fallback per component; on total
  failure, leave empty and flag - never fill wrong data (see PLAN "Reliability").
- `store/local_store`: local Parquet store, always written - the buffer and fallback.
- `store/hopsworks_client`: fail-safe login (returns None instead of raising).
- `store/feature_store`: writes local always and inserts into Hopsworks when reachable;
  reads prefer Hopsworks, fall back to local.
- `store_pipeline`: published `raw_observations` and `training_features` for both cities.
  Verified live: feature groups created on Hopsworks (project 62613) and buffered locally.
- `models/registry`: champion/challenger with a baseline gate - a challenger is promoted
  only if it beats both the champion and the naive baseline; wired into training.
- 5 store tests pass (upsert, missing read, promotion gate, champion keep, local fallback).
- Next: the agent layer (LangGraph forecast/alert/report/drift + Groq LLM wrapper).

### 2026-12-19 - Day 3 (hourly ingestion)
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
  is now self-running on the hourly schedule** - real history will accumulate on its own.
- Next: the agent layer, then the dashboard and final report.

## Hourly pipeline in one workflow
- `hourly.yml` ingests, then runs the agents, in one job; the two older workflows are now
  manual-only so nothing runs twice. The repository is public, so Actions minutes are free.
- A first v3 run failed on a type mismatch: an older restored buffer lacked the new columns,
  the merge turned `day_of_week` and `day_of_year` into floats, and the cloud group recorded
  them as double. The local merge now keeps integer columns, inserts are cast to the cloud
  group's declared types, and the buffer artifact is named by feature group version.
- Verified on Actions: a dispatched run ingested both groups and ran the agents cleanly.
- GitHub's cron fires about every five to six hours, not hourly, so an external scheduler
  that dispatches the workflow is the way to get a true hourly cadence.

## Dashboard deployment prep
- The hourly workflow now writes the dashboard snapshot (with 7 days of forecast history for
  the trend view) and publishes it to the `snapshot` branch as one replaced commit each
  hour, so main stays free of hourly data. The app reads it by URL.
- `requirements.txt` is the slim dashboard set with version ranges; the pipeline and test
  packages moved to `requirements-dev.txt`, which CI installs.
- Replaced the deprecated `use_container_width` with `width="stretch"`.
- Checked on Python 3.11 with only the slim requirements installed: the dashboard test
  files pass and the app renders with a history snapshot.

## Closing gaps against the brief
- The weather report agent now follows the brief: one report a day, or a new one when an alert
  appears that the current report does not cover. Runs in between reuse the last report, which
  the previous snapshot carries along with when it was written. A report that fell back to the
  template is retried on the next run.
- "Alert the team" now opens, refreshes and closes a single GitHub issue, besides the
  workflow warning.
- The daily training run publishes `model_metrics` and `feature_importance` to the
  `model-reports` branch and the dashboard reads them there, so the explainability tab
  follows the current champions. The committed files stay as the fallback.
- The manual ingestion workflow uses the same versioned buffer name as the hourly one.

## Dashboard accuracy and activity views
- The trend tab now scores past forecasts against what was observed at the hour they were
  made for: a forecast-vs-observed line per metric and a table of the number of forecasts
  scored, mean absolute error and bias per metric (wind direction errors wrap the compass).
  The first forecasts become scorable a day after the hourly runs started.
- New Agent activity tab: LLM calls per day (usable and failed), median latency, template
  fallbacks and a per-agent table, summarised from the call and failure logs over 14 days.
- Alerts are grouped into General public, Sensitive groups and Outdoor workers tabs, with the
  strongest first and each card tinted by severity.
- The snapshot carries the observed values and the activity summary. Each section is built
  on its own, so one failing read leaves the others and the forecasts intact.

## Dashboard polish
- The page layout is set inside `main()`: a call at import time only reached the first visitor
  of a server process, so later visitors got the narrow default layout.
- Forecast cards carry one plain line (the AQI band, or "Same as the latest reading"); the model
  name moved to the hover text and a single note explains the amber low-confidence edge.
- The comparison table has readable metric names with units and an AQI row tinted by band.
- Ten tabs became five (Compare and map, Trend and accuracy, Report and alerts, Data and
  models, Monitoring), with EDA, model skill, explainability, drift, agent activity and health
  as inner tabs.
- The empty accuracy view says how many forecasts are waiting and when the first is scored.

## Hugging Face copy of the feature store and models (trial)
- Built a replica on a private Hugging Face dataset repository: one Parquet file per feature
  group and the champion bundle, pushed in a single commit after the local write, with the same
  merge as the local buffer so a repeat push changes nothing. Champions restore from it when
  Hopsworks is unavailable. It is warn-only, token only from `HF_TOKEN`, and runs by hand
  (`hf_sync.yml`) until it has held for a couple of days. Design and rollout are in
  `docs/hf_secondary.md`.

## Hugging Face copy wired into the hourly run
- The hourly run copies the buffer and the champion bundle to the hub after the agents, in a
  step that cannot fail the job, and stamps the copy's status into the dashboard snapshot (the
  Health tab shows the last copy, or a warning after failed runs). The agent and training
  steps carry the token so the champion restore can fall back to the hub; training also copies
  the whole `training_features` group. The trial workflow lost its branch trigger and runs by
  hand or daily.

## Hopsworks out of the hourly path
- Hopsworks inserts took 5 minutes each on a slow day and pushed two hourly runs past their
  time limit. In batch mode (`HOPSWORKS_WRITE_MODE=batch`, set only by the hourly workflow) a
  write stays in the local buffer, which also goes to the Hugging Face copy, and a separate
  workflow (`hopsworks_sync.yml`, every three hours) upserts the buffered rows into Hopsworks in
  one batch, keyed on city and timestamp. It sends the rows newer than what Hopsworks holds,
  less 48 hours of overlap, so a repeat changes nothing and a correction to a recent hour still
  arrives. A freeze or outage is caught up on the next batch.
- Reads cannot trust Hopsworks to be current in that mode: the forecast reads `live_features`
  from the local buffer alone (a test proves the cloud is not even asked), and every other group
  is Hopsworks' history merged with the local rows, the local ones winning.
- The dashboard's Health tab shows how long ago the last batch ran.

## Scheduled workflows started by the hourly run
- GitHub's own cron ran hours late (the daily backup 9 hours late, the Hopsworks batch sync and the
  daily Hugging Face check not at all). The hourly run, which an external scheduler starts on
  time, now starts the Hopsworks batch sync (every 3 hours), the data backup and the daily
  training (every 24 hours) when their last run is older than that. A run of any outcome counts,
  so a failing workflow is retried at its own pace. Their own schedules stay as a second trigger.
- The hourly Hugging Face copy no longer pushes the champion bundle (`--no-models`). Training
  pushes it after each run, so the two no longer replace each other with different versions.
