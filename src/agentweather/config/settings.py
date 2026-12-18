"""Project settings: cities, forecast horizon, drift thresholds, store names.

AgentWeather runs for MORE THAN ONE city. Each city is processed independently:
the same pipeline runs per city, rows are keyed by ``city`` in the feature store,
and each city gets its own models. Add a city here and the rest of the pipeline
picks it up.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class City:
    key: str          # short id used as the store key, e.g. "islamabad"
    name: str         # display name, e.g. "Islamabad"
    latitude: float
    longitude: float
    timezone: str = "UTC"


# --- Cities we forecast -------------------------------------------------------
CITIES: dict[str, City] = {
    "islamabad": City("islamabad", "Islamabad", 33.6844, 73.0479),
    "lahore": City("lahore", "Lahore", 31.5204, 74.3587),
}

# --- Forecasting --------------------------------------------------------------
FORECAST_HORIZON_HOURS = 24

# The six target metrics (what we predict for each city).
TARGET_METRICS = [
    "aqi",
    "temperature",
    "precipitation",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_direction",
]

# --- Drift thresholds ---------------------------------------------------------
PSI_THRESHOLD = 0.2          # data drift (population stability index)
MODEL_DRIFT_FACTOR = 1.5     # model drift: retrain if rolling error > factor * validation error

# --- Feature store / registry names ------------------------------------------
FG_RAW = "raw_observations"
FG_TRAINING = "training_features"
FG_LIVE = "live_features"
FG_FORECASTS = "forecasts"
