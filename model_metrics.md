# Model results

Best model per city and metric on a time-based hold-out (most recent 20% of history), selected on a separate validation split and reported on the untouched test window. Two references are shown: naive 24h persistence and an hour-of-day climatology. Wind direction uses wrap-aware angular error. Targets with R2 below 0.3 are marked low-skill: they may beat persistence on error yet explain little, so their forecasts are weak and surfaced as such.

This file is written by the training pipeline; do not edit it by hand.

| City | Metric | Best model | RMSE | MAE | R2 | Persistence RMSE | Climatology RMSE | Beats persist. | Beats clim. | Skill |
|---|---|---|---|---|---|---|---|---|---|---|
| islamabad | aqi | ridge | 18.021 | 14.237 | 0.630 | 19.829 | 30.078 | yes | yes | ok |
| islamabad | temperature | ridge | 1.739 | 1.295 | 0.947 | 1.921 | 7.504 | yes | yes | ok |
| islamabad | precipitation | ridge | 0.554 | 0.235 | 0.006 | 0.763 | 0.552 | yes | no | low |
| islamabad | precipitation_probability | ridge | 24.007 | 17.143 | 0.341 | 29.967 | 28.830 | yes | yes | ok |
| islamabad | humidity | ridge | 9.059 | 6.844 | 0.758 | 10.656 | 16.929 | yes | yes | ok |
| islamabad | uv_index | random_forest | 0.518 | 0.194 | 0.959 | 0.612 | 1.174 | yes | yes | ok |
| islamabad | wind_speed | ridge | 3.030 | 2.409 | 0.135 | 3.903 | 3.371 | yes | yes | low |
| islamabad | wind_direction | random_forest | 90.355 | 75.177 | -0.197 | 67.187 | 76.888 | no | no | low |
| lahore | aqi | ridge | 31.789 | 21.383 | 0.470 | 36.851 | 45.504 | yes | yes | ok |
| lahore | temperature | ridge | 1.894 | 1.362 | 0.936 | 2.003 | 7.588 | yes | yes | ok |
| lahore | precipitation | ridge | 0.678 | 0.198 | 0.037 | 0.924 | 0.689 | yes | yes | low |
| lahore | precipitation_probability | ridge | 19.064 | 12.553 | 0.282 | 23.263 | 22.289 | yes | yes | low |
| lahore | humidity | ridge | 8.503 | 6.114 | 0.789 | 9.263 | 15.055 | yes | yes | ok |
| lahore | uv_index | random_forest | 0.519 | 0.199 | 0.958 | 0.571 | 1.063 | yes | yes | ok |
| lahore | wind_speed | ridge | 2.834 | 2.165 | 0.154 | 3.601 | 3.318 | yes | yes | low |
| lahore | wind_direction | ridge | 89.074 | 74.521 | 0.074 | 77.566 | 86.606 | no | no | low |

- Beats naive persistence on error: **14/16**.
- Beats the hour-of-day climatology on error: **13/16**.
- Low-skill targets (R2 < 0.3): **7/16** - forecasts here are weak and flagged in the dashboard and report.
