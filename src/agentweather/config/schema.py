"""Row schema for the feature store.

Every observation row carries its identity, the metric values, the source each
value came from, and a quality flag. Keeping provenance and anomaly state on the
row lets the drift log reconstruct outages and keeps backfill and live data
consistent.
"""

from agentweather.config.settings import TARGET_METRICS

# Identity.
ID_COLUMNS = ["city", "timestamp"]

# Provenance and data quality.
#   <metric>_source -> the exact origin of that metric's value on the row (the API it
#                      came from, a named backup, or a quality label: imputed/invalid/
#                      missing). One per metric, so a silent source switch is impossible.
#   anomaly_flag    -> True when any value on the row is imputed, invalid or missing.
SOURCE_COLUMNS = [f"{metric}_source" for metric in TARGET_METRICS]
META_COLUMNS = ["anomaly_flag", *SOURCE_COLUMNS]


def source_column(metric: str) -> str:
    """Per-metric provenance column name."""
    return f"{metric}_source"


# Raw metric columns (what the APIs return, before feature engineering).
VALUE_COLUMNS = list(TARGET_METRICS)

RAW_COLUMNS = ID_COLUMNS + VALUE_COLUMNS + META_COLUMNS

# Circular fields encoded as sin/cos during feature engineering.
CIRCULAR_FIELDS = ["wind_direction", "hour", "day_of_week", "day_of_year", "month"]
