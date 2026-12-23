# Model results

Best model per city and metric on a time-based hold-out (most recent 20% of history), selected on a separate validation split and reported on the untouched test window. Two references are shown: naive 24h persistence and an hour-of-day climatology. Wind direction uses wrap-aware angular error. Targets with R2 below 0.3 are marked low-skill: they may beat persistence on error yet explain little, so their forecasts are weak and surfaced as such.

This file is written by the training pipeline; do not edit it by hand.

| City | Metric | Best model | RMSE | MAE | R2 | Persistence RMSE | Climatology RMSE | Beats persist. | Beats clim. | Skill |
|---|---|---|---|---|---|---|---|---|---|---|
| islamabad | aqi | ridge | 17.637 | 13.883 | 0.658 | 19.124 | 29.286 | yes | yes | ok |
| islamabad | temperature | ridge | 1.774 | 1.320 | 0.935 | 1.966 | 7.461 | yes | yes | ok |
| islamabad | precipitation | ridge | 0.546 | 0.237 | 0.001 | 0.749 | 0.543 | yes | no | low |
| islamabad | precipitation_probability | ridge | 23.470 | 17.085 | 0.348 | 29.253 | 28.207 | yes | yes | ok |
| islamabad | humidity | ridge | 9.272 | 7.037 | 0.773 | 10.738 | 17.288 | yes | yes | ok |
| islamabad | uv_index | random_forest | 0.510 | 0.191 | 0.963 | 0.602 | 1.169 | yes | yes | ok |
| islamabad | wind_speed | ridge | 3.077 | 2.443 | 0.148 | 4.004 | 3.436 | yes | yes | low |
| islamabad | wind_direction | random_forest | 93.212 | 78.184 | -0.256 | 68.358 | 77.364 | no | no | low |
| lahore | aqi | ridge | 28.910 | 19.931 | 0.516 | 32.663 | 41.495 | yes | yes | ok |
| lahore | temperature | ridge | 1.898 | 1.381 | 0.925 | 2.022 | 7.723 | yes | yes | ok |
| lahore | precipitation | ridge | 0.663 | 0.194 | 0.043 | 0.903 | 0.675 | yes | yes | low |
| lahore | precipitation_probability | ridge | 18.359 | 12.323 | 0.296 | 22.139 | 21.643 | yes | yes | low |
| lahore | humidity | ridge | 8.476 | 6.120 | 0.823 | 9.174 | 16.436 | yes | yes | ok |
| lahore | uv_index | random_forest | 0.519 | 0.200 | 0.961 | 0.567 | 1.066 | yes | yes | ok |
| lahore | wind_speed | ridge | 2.919 | 2.225 | 0.169 | 3.706 | 3.358 | yes | yes | low |
| lahore | wind_direction | ridge | 90.332 | 75.603 | 0.051 | 77.272 | 86.721 | no | no | low |

- Beats naive persistence on error: **14/16**.
- Beats the hour-of-day climatology on error: **13/16**.
- Low-skill targets (R2 < 0.3): **7/16** - forecasts here are weak and flagged in the dashboard and report.
