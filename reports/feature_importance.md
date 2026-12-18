# Feature importance (SHAP)

Top 5 drivers of each 24h forecast, by mean absolute SHAP value on recent data.

- **islamabad / aqi**: uv_index_roll24_mean, uv_index_roll24_std, aqi, aqi_lag1, uv_index_roll6_mean
- **islamabad / humidity**: humidity_lag1, temperature_lag24, humidity, temperature, temperature_roll6_mean
- **islamabad / precipitation**: precipitation_probability_roll6_mean, precipitation_probability_lag3, month_cos, uv_index_lag24, uv_index_roll24_mean
- **islamabad / precipitation_probability**: temperature_roll6_mean, uv_index_roll24_mean, temperature_roll24_mean, uv_index_roll6_mean, precipitation_probability_roll6_mean
- **islamabad / temperature**: temperature, temperature_lag24, uv_index_roll24_mean, uv_index_lag1, uv_index_roll24_std
- **islamabad / uv_index**: uv_index, uv_index_lag24, aqi_roll24_mean, uv_index_roll6_std, uv_index_lag1
- **islamabad / wind_direction**: temperature_roll6_mean, humidity_roll6_mean, temperature_lag3, precipitation_probability_roll6_mean, humidity_lag3
- **islamabad / wind_speed**: uv_index_roll24_mean, uv_index_roll24_std, temperature_lag3, temperature_lag1, uv_index_roll6_mean
- **lahore / aqi**: aqi, aqi_rate, month_cos, precipitation_probability_roll24_std, temperature_roll24_mean
- **lahore / humidity**: uv_index_roll24_mean, humidity, uv_index_roll24_std, humidity_lag1, temperature_roll6_mean
- **lahore / precipitation**: precipitation_probability_roll6_mean, temperature_roll6_mean, uv_index_roll6_mean, precipitation_probability_lag3, temperature_roll24_mean
- **lahore / precipitation_probability**: temperature_roll6_mean, uv_index_roll24_mean, month_cos, temperature_lag3, temperature
- **lahore / temperature**: temperature, temperature_lag24, uv_index_roll24_std, uv_index_roll6_mean, uv_index_roll24_mean
- **lahore / uv_index**: uv_index_lag24, uv_index, uv_index_lag1, uv_index_roll6_mean, uv_index_roll24_mean
- **lahore / wind_direction**: wind_direction, temperature_roll24_mean, wind_dir_sin, uv_index_lag1, month_cos
- **lahore / wind_speed**: temperature_roll6_mean, humidity_roll6_mean, aqi_roll6_mean, humidity, temperature_roll24_mean
