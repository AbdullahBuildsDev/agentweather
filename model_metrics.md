# Model results

Best model per city and metric on a time-based hold-out (most recent 20% of history), selected on a separate validation split and reported on the untouched test window. Two references are shown: naive 24h persistence and an hour-of-day climatology. Wind direction uses wrap-aware angular error. Targets with R2 below 0.3 are marked low-skill: they may beat persistence on error yet explain little, so their forecasts are weak and surfaced as such.

This file is written by the training pipeline; do not edit it by hand.

| City | Metric | Best model | RMSE | MAE | R2 | Persistence RMSE | Climatology RMSE | Beats persist. | Beats clim. | Skill |
|---|---|---|---|---|---|---|---|---|---|---|
| islamabad | aqi | ridge | 17.878 | 14.120 | 0.641 | 19.396 | 29.656 | yes | yes | ok |
| islamabad | temperature | ridge | 1.748 | 1.293 | 0.941 | 1.947 | 7.398 | yes | yes | ok |
| islamabad | precipitation | ridge | 0.554 | 0.237 | 0.003 | 0.756 | 0.552 | yes | no | low |
| islamabad | precipitation_probability | ridge | 24.126 | 17.309 | 0.327 | 30.130 | 28.682 | yes | yes | ok |
| islamabad | humidity | ridge | 9.165 | 6.921 | 0.765 | 10.756 | 17.065 | yes | yes | ok |
| islamabad | uv_index | random_forest | 0.516 | 0.193 | 0.960 | 0.606 | 1.173 | yes | yes | ok |
| islamabad | wind_speed | ridge | 3.059 | 2.421 | 0.137 | 3.962 | 3.413 | yes | yes | low |
| islamabad | wind_direction | random_forest | 91.356 | 75.892 | -0.219 | 68.362 | 77.222 | no | no | low |
| lahore | aqi | ridge | 31.339 | 21.079 | 0.497 | 35.998 | 45.037 | yes | yes | ok |
| lahore | temperature | ridge | 1.883 | 1.358 | 0.931 | 2.002 | 7.580 | yes | yes | ok |
| lahore | precipitation | ridge | 0.680 | 0.200 | 0.037 | 0.924 | 0.691 | yes | yes | low |
| lahore | precipitation_probability | ridge | 18.951 | 12.526 | 0.278 | 22.695 | 22.091 | yes | yes | low |
| lahore | humidity | ridge | 8.425 | 6.065 | 0.814 | 9.182 | 16.001 | yes | yes | ok |
| lahore | uv_index | random_forest | 0.519 | 0.200 | 0.959 | 0.571 | 1.063 | yes | yes | ok |
| lahore | wind_speed | ridge | 2.899 | 2.210 | 0.165 | 3.688 | 3.361 | yes | yes | low |
| lahore | wind_direction | ridge | 90.646 | 75.900 | 0.021 | 77.920 | 86.206 | no | no | low |

- Beats naive persistence on error: **14/16**.
- Beats the hour-of-day climatology on error: **13/16**.
- Low-skill targets (R2 < 0.3): **7/16** - forecasts here are weak and flagged in the dashboard and report.
