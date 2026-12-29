"""Project settings: cities, metrics, data-source mapping and thresholds.

AgentWeather runs for more than one city. Each city is processed independently:
the same pipeline runs per city, rows are keyed by ``city`` in the feature store,
and every city gets its own models.

Data sources are fixed, never swapped silently: each metric is pinned to one primary
source with an explicit backup order used in both backfill and the hourly job, and the
origin of every value is recorded. The archive and historical-forecast endpoints return
identical values for the variables they share (checked), so the backup guards against an
outage or an empty value, not against a different measurement; the air-quality model is a
separate product with no backup. This mapping is documented in the project report.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class City:
    key: str
    name: str
    latitude: float
    longitude: float
    timezone: str = "UTC"


CITIES: dict[str, City] = {
    "islamabad": City("islamabad", "Islamabad", 33.6844, 73.0479),
    "lahore": City("lahore", "Lahore", 31.5204, 74.3587),
}

FORECAST_HORIZON_HOURS = 24

# A live forecast whose newest row is older than this is flagged stale: ingestion is hourly,
# so a few hours of slack covers a throttled run without masking a real ingestion stall.
LIVE_STALE_HOURS = 6

# Metrics predicted for every city.
TARGET_METRICS = [
    "aqi",
    "temperature",
    "precipitation",
    "precipitation_probability",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_direction",
]

# --- Data sources -------------------------------------------------------------
# Named Open-Meteo products. Stored per row so the origin of every value is known.
SRC_ARCHIVE = "openmeteo_archive"            # Historical Weather (ERA5)
SRC_FORECAST = "openmeteo_forecast"          # Historical Forecast API
SRC_AIR_QUALITY = "openmeteo_air_quality"    # Historical Air Quality

# Quality labels recorded in a value's per-metric source column when it is not a
# direct observation. They keep imputed, invalid and missing values distinguishable
# from observed ones, so nothing stale or empty can pass as a clean reading.
SRC_IMPUTED = "imputed"       # forward-filled from a past value (short gap)
SRC_INVALID = "invalid"       # failed range validation; left empty, never filled
SRC_MISSING = "missing"       # no source returned a value; left empty
SRC_OBSERVED = "observed"     # present value with no recorded origin (legacy frames)

FILLED_SOURCES = {SRC_IMPUTED, SRC_INVALID, SRC_MISSING}


@dataclass(frozen=True)
class SourcePlan:
    primary: str
    backup: list[str] = field(default_factory=list)


# One primary source per metric plus a fixed backup order. A backup is used only
# when the primary is unavailable, and the row is flagged when that happens.
METRIC_SOURCES: dict[str, SourcePlan] = {
    "temperature": SourcePlan(SRC_ARCHIVE, [SRC_FORECAST]),
    "precipitation": SourcePlan(SRC_ARCHIVE, [SRC_FORECAST]),
    "humidity": SourcePlan(SRC_ARCHIVE, [SRC_FORECAST]),
    "wind_speed": SourcePlan(SRC_ARCHIVE, [SRC_FORECAST]),
    "wind_direction": SourcePlan(SRC_ARCHIVE, [SRC_FORECAST]),
    "uv_index": SourcePlan(SRC_FORECAST),
    "precipitation_probability": SourcePlan(SRC_FORECAST),
    "aqi": SourcePlan(SRC_AIR_QUALITY),
}

# Exact API field name for each metric (us_aqi for AQI).
API_FIELDS: dict[str, str] = {
    "temperature": "temperature_2m",
    "precipitation": "precipitation",
    "precipitation_probability": "precipitation_probability",
    "humidity": "relative_humidity_2m",
    "uv_index": "uv_index",
    "wind_speed": "wind_speed_10m",
    "wind_direction": "wind_direction_10m",
    "aqi": "us_aqi",
}

# --- LLM (report agent) -------------------------------------------------------
# Groq-hosted open models: a capable primary and a lighter fallback. On any LLM failure
# the report agent falls back to a deterministic template; numbers are never invented.
LLM_PRIMARY_MODEL = "openai/gpt-oss-120b"
LLM_FALLBACK_MODEL = "openai/gpt-oss-20b"
LLM_TIMEOUT_SECONDS = 30

# --- Drift thresholds ---------------------------------------------------------
PSI_THRESHOLD = 0.2
# Model drift: recent forecast error above this multiple of the champion's registered
# hold-out error counts as drift. Needs a minimum number of forecast/observation pairs.
MODEL_DRIFT_FACTOR = 1.5
MODEL_DRIFT_MIN_PAIRS = 24
MODEL_DRIFT_WINDOW_DAYS = 7
# Drift response: one run's drift asks for an extra training run when any champion's error
# drifted, or when at least this many metrics of one city drifted in distribution.
RETRAIN_MIN_DRIFTED_METRICS = 3
RETRAIN_COOLDOWN_HOURS = 24      # do not ask again while an earlier request is this recent

# A target whose best model scores below this R2 on the hold-out is reported as
# low-skill: it may beat persistence on error yet explain little, so its forecasts are
# weak and must be surfaced as such rather than presented as confident.
LOW_SKILL_R2 = 0.3

# Metrics whose values are angles in degrees; evaluated with wrap-aware (circular) error.
CIRCULAR_METRICS = ["wind_direction"]

# Display unit per metric, shared by the report and the dashboard so the two never diverge.
METRIC_UNITS = {
    "temperature": "°C",
    "precipitation": " mm",
    "precipitation_probability": "%",
    "humidity": "%",
    "uv_index": "",
    "wind_speed": " km/h",
    "wind_direction": "°",
    "aqi": " US AQI",
}

# --- Alert rules --------------------------------------------------------------
# Fixed hazard thresholds the alert agent applies to a forecast value. Each rule names the
# metric, the value that triggers it (inclusive; "above" or "below"), a severity, the one
# audience it is written for, and a plain-language message. A hazard can have a rule per
# audience (public, sensitive groups, outdoor workers), so the same forecast can produce one
# alert for each group it affects. Rules are data, never invented at run time, and an alert is
# emitted only when a real forecast value crosses a threshold.
#
# Wind direction has no rule of its own: a bearing is not a hazard by itself. It is attached
# to the wind-speed alerts instead, so a strong-wind alert says where the wind comes from.
@dataclass(frozen=True)
class AlertRule:
    metric: str
    threshold: float
    severity: str          # "advisory" | "warning" | "severe"
    audience: str          # "public" | "sensitive" | "outdoor_workers"
    message: str
    direction: str = "above"   # "above": value >= threshold; "below": value <= threshold


SEVERITY_RANK = {"advisory": 1, "warning": 2, "severe": 3}

ALERT_RULES: list[AlertRule] = [
    # Air quality (US AQI)
    AlertRule("aqi", 101, "advisory", "sensitive",
              "Air quality is unhealthy for sensitive groups; limit prolonged exertion."),
    AlertRule("aqi", 151, "warning", "public",
              "Air quality is unhealthy; everyone should reduce outdoor exertion."),
    AlertRule("aqi", 151, "warning", "sensitive",
              "Air quality is unhealthy; sensitive groups should stay indoors where possible."),
    AlertRule("aqi", 151, "advisory", "outdoor_workers",
              "Unhealthy air; outdoor workers should limit heavy exertion and wear a mask."),
    AlertRule("aqi", 201, "severe", "public",
              "Air quality is very unhealthy; avoid outdoor activity."),
    AlertRule("aqi", 201, "severe", "sensitive",
              "Air quality is very unhealthy; sensitive groups should stay indoors."),
    AlertRule("aqi", 201, "severe", "outdoor_workers",
              "Very unhealthy air; suspend strenuous outdoor work."),
    # Heat
    AlertRule("temperature", 36, "advisory", "outdoor_workers",
              "High heat; outdoor workers should take shade and water breaks."),
    AlertRule("temperature", 36, "advisory", "sensitive",
              "High heat; the elderly, children and people with heart or lung conditions "
              "should stay cool."),
    AlertRule("temperature", 40, "warning", "public",
              "Extreme heat; avoid sun exposure during peak hours."),
    AlertRule("temperature", 40, "warning", "outdoor_workers",
              "Extreme heat; move outdoor work to the cooler hours of the day."),
    # Cold
    AlertRule("temperature", 3, "advisory", "outdoor_workers",
              "Cold conditions; outdoor workers should dress in layers and limit exposure.",
              direction="below"),
    AlertRule("temperature", 3, "advisory", "sensitive",
              "Cold conditions; the elderly and young children should stay warm.",
              direction="below"),
    AlertRule("temperature", 0, "warning", "public",
              "Freezing temperatures; protect people, pipes and plants from frost.",
              direction="below"),
    # Ultraviolet
    AlertRule("uv_index", 8, "advisory", "public",
              "Very high UV; use sun protection."),
    AlertRule("uv_index", 8, "advisory", "outdoor_workers",
              "Very high UV; outdoor workers should cover up and use sunscreen."),
    AlertRule("uv_index", 11, "warning", "public",
              "Extreme UV; minimise midday sun exposure."),
    AlertRule("uv_index", 11, "warning", "outdoor_workers",
              "Extreme UV; avoid working in direct sun around midday."),
    # Wind (speed; the bearing is attached to the alert)
    AlertRule("wind_speed", 40, "advisory", "public",
              "Strong winds; secure loose objects."),
    AlertRule("wind_speed", 40, "advisory", "outdoor_workers",
              "Strong winds; take care with work at height and with loose materials."),
    AlertRule("wind_speed", 60, "warning", "public",
              "Damaging winds possible; stay away from trees, signs and power lines."),
    # Rain
    AlertRule("precipitation", 10, "advisory", "public",
              "Heavy rain expected; possible local flooding."),
    AlertRule("precipitation", 10, "advisory", "outdoor_workers",
              "Heavy rain expected; outdoor work may be unsafe."),
    AlertRule("precipitation", 20, "warning", "public",
              "Very heavy rain expected; flooding is likely in low-lying areas."),
    AlertRule("precipitation_probability", 85, "advisory", "public",
              "Rain is very likely; plan for wet conditions."),
    # Humidity
    AlertRule("humidity", 90, "advisory", "sensitive",
              "Very humid air; heat and breathing difficulties are harder to cope with."),
    AlertRule("humidity", 20, "advisory", "sensitive",
              "Very dry air; drink water and protect eyes, skin and airways.",
              direction="below"),
]

# --- Feature groups -----------------------------------------------------------
# Bump the version when the stored schema changes. v2 added per-metric <metric>_source
# provenance columns; v3 adds the day-of-week / day-of-year features and a raw anomaly_flag,
# so v3 rows must not be inserted into the older groups (re-seed with the bootstrap job).
FEATURE_GROUP_VERSION = 3
FG_RAW = "raw_observations"
FG_TRAINING = "training_features"
FG_LIVE = "live_features"
FG_FORECASTS = "forecasts"
# Run logs kept in the store: LLM calls, drift events and failures (see monitoring.logging).
FG_AGENT_CALLS = "agent_call_log"
FG_DRIFT_LOG = "drift_log"
FG_FAILURE_LOG = "failure_log"
LOG_TEXT_LIMIT = 4000        # longest prompt / response text kept per log row

# --- Local storage (buffer before the feature store) --------------------------
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

# A backfill is refused when a metric is emptier than this share of its rows. The historical
# forecast source genuinely lacks precipitation probability for the earliest months (~12%).
BOOTSTRAP_MAX_MISSING = 0.05
BOOTSTRAP_KNOWN_GAPS = {"precipitation_probability": 0.25}

# History to pull for backfill, and the archive's publishing lag.
BACKFILL_YEARS = 3
ARCHIVE_LAG_DAYS = 5

# --- Modeling -----------------------------------------------------------------
# Fraction of the most recent rows held out for evaluation (time-based, not random).
TEST_FRACTION = 0.2
RANDOM_STATE = 42
MODELS_DIR = Path("models/artifacts")
REPORTS_DIR = Path("reports")
REGISTRY_PATH = MODELS_DIR / "registry.json"
# The hourly workflow publishes the latest ledger as JSON to this branch; the deployed
# dashboard reads it, so it needs no store credentials. SNAPSHOT_URL overrides it.
SNAPSHOT_URL = ("https://raw.githubusercontent.com/AbdullahBuildsDev/agentweather/"
                "snapshot/forecast_snapshot.json")
SNAPSHOT_HISTORY_DAYS = 7
# The daily training run publishes its metrics and SHAP files to this branch, so the deployed
# dashboard always shows the current champions. REPORTS_URL overrides the base address.
REPORTS_URL = "https://raw.githubusercontent.com/AbdullahBuildsDev/agentweather/model-reports/"
# A written report is reused until it is this old, or until an alert it did not cover appears.
REPORT_REFRESH_HOURS = 24

# --- Feature store ------------------------------------------------------------
# Local Parquet buffer: written on every run, and the fallback when Hopsworks is
# unavailable or its free-tier quota is hit.
FEATURE_STORE_DIR = DATA_DIR / "feature_store"
HOPSWORKS_DEFAULT_HOST = "eu-west.cloud.hopsworks.ai"
# Hopsworks starts a statistics job after every insert, and that job is what uses the compute
# budget. Nothing here reads those statistics, so feature groups are created without them.
STATISTICS_CONFIG = {"enabled": False, "histograms": False, "correlations": False}
# A cloud insert is tried this many times, waiting these many seconds before each retry, to
# ride out the brief storage errors (a Delta log file not found) Hopsworks sometimes returns.
CLOUD_INSERT_ATTEMPTS = 3
CLOUD_RETRY_WAIT_SECONDS = (5, 20)
# A failed cloud write does not fail the hourly run (the local buffer and the published snapshot
# keep the forecasts correct). After this many runs in a row with a failed write it does, so a
# lasting outage cannot go unnoticed.
CLOUD_FAIL_ESCALATE_AFTER = 6
# The daily data backup fills hourly gaps in the raw history from Open-Meteo, at most this many
# hours per run (a longer outage is filled over several runs).
BACKUP_MAX_FILL_HOURS = 24 * 14
# Hugging Face Hub copy of the feature store and champion models (a replica, not a second write
# path). The token is read only from the HF_TOKEN environment variable; HF_REPO_ID overrides the
# repository. Without a token nothing is pushed.
HF_REPO_ID = "abdullahmalikk/agentweather-store"
HF_REPO_TYPE = "dataset"
HF_FEATURE_DIR = "feature_store"      # feature_store/<group>_v<N>/data.parquet
HF_MODELS_DIR = "models"              # models/registry.json, models/*.joblib, models/bundle.sha256
HF_PUSH_ATTEMPTS = 3
# GitHub's own cron is best effort and can run hours late or not at all. The hourly run (itself
# started by an external scheduler) starts any of these workflows that has not run for this
# many hours, so each one still runs on time. A run of any outcome counts, so a workflow that
# keeps failing is retried at this pace and not every hour.
DUE_WORKFLOWS = (
    ("hopsworks_sync.yml", 3),
    ("backup.yml", 24),
    ("training_pipeline.yml", 24),
)
HF_RETRY_WAIT_SECONDS = (5, 20)
