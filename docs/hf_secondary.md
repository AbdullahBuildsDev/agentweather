# Hugging Face Hub copy (secondary feature store and model registry)

A replica of the feature store and the champion models on a private Hugging Face dataset
repository, so the project keeps its data and champions if Hopsworks is frozen or lost. It is
a copy made after the normal local write, not a second write path.

## Layout (repository `abdullahmalikk/agentweather-store`, type dataset)
| Path | Holds |
|------|-------|
| `feature_store/<group>_v3/data.parquet` | one file per feature group (raw_observations, live_features, forecasts, agent_call_log, drift_log, failure_log, training_features), keyed on city and timestamp |
| `models/registry.json`, `models/*.joblib` | the champion bundle, the same files as the Hopsworks registry bundle |
| `models/bundle.sha256` | hash of the bundle, so an unchanged bundle is not copied again |

## How it works
- `python -m agentweather.pipelines.hf_sync push` merges the local buffer into the files on the
  hub with the same `LocalStore` merge the buffer uses (newer values win, an empty value never
  overwrites a stored one), so pushing the same rows again is a no-op and makes no commit.
- One commit per run holds every changed group and the bundle. The commit names the revision it
  read as its parent, so a concurrent push makes it fail and it starts again from the new state.
- `--seed DIR` starts a group the hub does not hold yet from older Parquet files (the `data`
  branch backup); it is never applied to a group already on the hub.
- Champions restore from the hub only when Hopsworks is unavailable (`model_store.load` returns
  `restored_fallback`), and only when `HF_TOKEN` is set.
- The token is read only from the `HF_TOKEN` environment variable (a GitHub Actions secret) and
  scrubbed from every message. Without it, a push is skipped with a warning.
- A failed push is a warning and exits 0. Failures are counted in `hf_status.json` beside the
  buffer; after `CLOUD_FAIL_ESCALATE_AFTER` runs in a row (or with `HF_STRICT=1`) the run fails.

## Rollout
1. Trial: `hf_sync.yml` (manual) pushes, pushes again expecting no change, reads the hub back and
   restores the champions as if Hopsworks were down.
2. Live: `hourly.yml` copies the buffer and the champions after the agents run (a non-blocking
   step; `HF_TOKEN` is in that step and in the agent step, whose champion restore can fall back
   to the hub). The training workflow has the token for the same fallback and copies the whole
   `training_features` group, read from Hopsworks, with the new bundle. `hf_sync.yml` stays as a
   check to run by hand and a daily safety sync.
3. After the January reset: the sync back to Hopsworks (below).

## Design note: syncing Hopsworks from the hub (not built yet)
After the reset, Hopsworks is written only every few hours instead of every hour, and the hub is
the hourly source:
- For each group, read the newest timestamp Hopsworks holds (its watermark) and the hub's rows
  after it, and insert them in one batch. The insert is an upsert on city and timestamp, so a
  repeat or an overlap is harmless and a freeze or outage is caught up on the next run.
- Run it as its own workflow every few hours, with statistics off, and make a failure a
  warning like the other cloud writes.
- The Health tab can show the sync lag (hours between the hub's newest row and Hopsworks').
