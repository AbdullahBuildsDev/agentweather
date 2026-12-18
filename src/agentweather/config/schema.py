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
#   source        -> which API the row's values came from
#   anomaly_flag  -> True when a value failed validation or came from a long outage
META_COLUMNS = ["source", "anomaly_flag"]

# Raw metric columns (what the APIs return, before feature engineering).
VALUE_COLUMNS = list(TARGET_METRICS)

RAW_COLUMNS = ID_COLUMNS + VALUE_COLUMNS + META_COLUMNS

# Circular fields encoded as sin/cos during feature engineering.
CIRCULAR_FIELDS = ["wind_direction", "hour", "month"]
