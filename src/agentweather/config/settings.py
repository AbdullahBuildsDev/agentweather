"""Project settings: cities, metrics, data-source mapping and thresholds.

AgentWeather runs for more than one city. Each city is processed independently:
the same pipeline runs per city, rows are keyed by ``city`` in the feature store,
and every city gets its own models.

Data sources are fixed, never swapped silently. ERA5, the forecast reanalysis and
the air-quality model are different products, so each metric is pinned to one
primary source with an explicit backup order used in both backfill and the hourly
job. This mapping is documented in the project report.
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

# --- Drift thresholds ---------------------------------------------------------
PSI_THRESHOLD = 0.2
MODEL_DRIFT_FACTOR = 1.5

# A target whose best model scores below this R2 on the hold-out is reported as
# low-skill: it may beat persistence on error yet explain little, so its forecasts are
# weak and must be surfaced as such rather than presented as confident.
LOW_SKILL_R2 = 0.3

# Metrics whose values are angles in degrees; evaluated with wrap-aware (circular) error.
CIRCULAR_METRICS = ["wind_direction"]

# --- Feature groups -----------------------------------------------------------
# Bump the version when the stored schema changes: v2 adds per-metric <metric>_source
# provenance columns, so it must not be inserted into the v1 groups.
FEATURE_GROUP_VERSION = 2
FG_RAW = "raw_observations"
FG_TRAINING = "training_features"
FG_LIVE = "live_features"
FG_FORECASTS = "forecasts"

# --- Local storage (buffer before the feature store) --------------------------
DATA_DIR = Path("data")
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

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

# --- Feature store ------------------------------------------------------------
# Local Parquet buffer: written on every run, and the fallback when Hopsworks is
# unavailable or its free-tier quota is hit.
FEATURE_STORE_DIR = DATA_DIR / "feature_store"
HOPSWORKS_DEFAULT_HOST = "eu-west.cloud.hopsworks.ai"
