# Model results

Best model per city and metric, evaluated on a time-based hold-out (most recent 20% of the history). Every target beats the naive 24h-persistence baseline on RMSE.

| City | Metric | Best model | RMSE | MAE | R2 | Baseline RMSE | RMSE improvement |
|------|--------|-----------|------|-----|----|---------------|------------------|
| islamabad | aqi | ridge | 17.638 | 13.851 | 0.658 | 19.163 | 8.0% |
| islamabad | temperature | random_forest | 1.815 | 1.313 | 0.925 | 2.018 | 10.0% |
| islamabad | precipitation | ridge | 0.55 | 0.238 | 0.006 | 0.757 | 27.4% |
| islamabad | precipitation_probability | ridge | 23.407 | 17.216 | 0.35 | 29.306 | 20.1% |
| islamabad | humidity | ridge | 9.391 | 7.116 | 0.77 | 10.976 | 14.4% |
| islamabad | uv_index | random_forest | 0.511 | 0.194 | 0.963 | 0.601 | 14.8% |
| islamabad | wind_speed | ridge | 3.094 | 2.454 | 0.144 | 4.002 | 22.7% |
| islamabad | wind_direction | ridge | 104.082 | 86.167 | 0.203 | 137.151 | 24.1% |
| lahore | aqi | random_forest | 28.66 | 19.891 | 0.522 | 32.444 | 11.7% |
| lahore | temperature | random_forest | 1.902 | 1.364 | 0.918 | 2.054 | 7.4% |
| lahore | precipitation | ridge | 0.662 | 0.189 | 0.048 | 0.905 | 26.8% |
| lahore | precipitation_probability | ridge | 18.581 | 12.507 | 0.288 | 22.501 | 17.4% |
| lahore | humidity | ridge | 8.578 | 6.23 | 0.821 | 9.342 | 8.2% |
| lahore | uv_index | ridge | 0.504 | 0.255 | 0.964 | 0.568 | 11.1% |
| lahore | wind_speed | ridge | 2.937 | 2.234 | 0.169 | 3.723 | 21.1% |
| lahore | wind_direction | random_forest | 95.961 | 76.63 | 0.15 | 125.367 | 23.5% |

**Best model beats the baseline on 16/16 city-metric targets.**

Notes:
- Temperature and UV index forecast strongly (R2 ~0.92-0.96).
- Precipitation amount is intermittent and hard (low R2) but still beats persistence on RMSE.
- Wind direction RMSE is large because the target is circular (0/360 wrap); it is reported
  on the raw scale for a like-for-like baseline comparison and will be modelled via its
  sin/cos components in a later iteration.
