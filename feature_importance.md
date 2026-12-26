# Feature importance (SHAP)

Top 5 drivers of each 24h forecast, by mean absolute SHAP value on recent data.

- **islamabad / aqi**: aqi, uv_index_roll24_std, uv_index_roll24_mean, aqi_lag1, uv_index_roll6_mean
- **islamabad / humidity**: humidity, temperature_lag24, temperature_roll6_mean, humidity_lag1, uv_index_roll24_mean
- **islamabad / precipitation_probability**: uv_index_roll24_mean, temperature_roll6_mean, temperature_roll24_mean, precipitation_probability_roll6_mean, uv_index_roll24_std
- **islamabad / temperature**: temperature, doy_cos, humidity, temperature_lag24, humidity_lag1
- **islamabad / uv_index**: uv_index, uv_index_lag24, uv_index_lag1, wind_direction_roll24_std, uv_index_roll6_std
- **islamabad / wind_speed**: uv_index_roll24_mean, uv_index_roll24_std, temperature_lag3, month_sin, precipitation_probability
- **lahore / aqi**: uv_index_roll24_mean, uv_index_roll24_std, aqi, aqi_lag1, aqi_roll24_mean
- **lahore / humidity**: uv_index_roll24_mean, humidity, uv_index_roll24_std, temperature_roll6_mean, humidity_lag1
- **lahore / precipitation**: precipitation_probability_roll6_mean, temperature_roll6_mean, month, month_cos, precipitation_probability_lag3
- **lahore / precipitation_probability**: temperature_roll6_mean, uv_index_roll24_mean, doy_cos, temperature_lag3, temperature_lag1
- **lahore / temperature**: temperature, wind_direction, wind_direction_lag1, humidity_lag1, doy_cos
- **lahore / uv_index**: uv_index, uv_index_lag24, hour_sin, temperature_roll6_std, humidity_roll6_std
- **lahore / wind_speed**: aqi_roll6_mean, temperature_lag3, temperature_roll6_mean, doy_cos, month_sin
