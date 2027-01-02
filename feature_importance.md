# Feature importance (SHAP)

Top 5 drivers of each 24h forecast, by mean absolute SHAP value on recent data.

- **islamabad / aqi**: uv_index_roll24_std, uv_index_roll24_mean, aqi, aqi_lag1, uv_index_roll6_mean
- **islamabad / humidity**: temperature_lag24, humidity, temperature_roll6_mean, uv_index_roll24_mean, humidity_lag1
- **islamabad / precipitation_probability**: uv_index_roll24_mean, temperature_roll6_mean, temperature_roll24_mean, precipitation_probability_roll6_mean, uv_index_roll24_std
- **islamabad / temperature**: temperature, doy_cos, temperature_lag24, humidity, humidity_lag1
- **islamabad / uv_index**: uv_index, uv_index_lag24, uv_index_lag1, wind_direction_roll24_std, uv_index_roll6_std
- **islamabad / wind_speed**: uv_index_roll24_mean, uv_index_roll24_std, temperature_lag3, uv_index_roll6_mean, precipitation_probability
- **lahore / aqi**: uv_index_roll24_mean, uv_index_roll24_std, aqi, aqi_lag1, aqi_roll24_mean
- **lahore / humidity**: uv_index_roll24_mean, humidity, uv_index_roll24_std, temperature_roll6_mean, humidity_lag1
- **lahore / precipitation**: precipitation_probability_roll6_mean, temperature_roll6_mean, precipitation_probability_lag3, month, month_cos
- **lahore / precipitation_probability**: temperature_roll6_mean, uv_index_roll24_mean, doy_cos, temperature_lag3, precipitation_probability_roll6_mean
- **lahore / temperature**: temperature, wind_direction, wind_direction_lag1, doy_cos, humidity_lag1
- **lahore / uv_index**: uv_index, uv_index_lag24, hour_sin, temperature_roll6_std, uv_index_roll6_mean
- **lahore / wind_speed**: temperature_lag3, aqi_roll6_mean, temperature_roll6_mean, doy_cos, uv_index_roll24_mean
