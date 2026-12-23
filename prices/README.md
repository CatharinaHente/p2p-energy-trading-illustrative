# prices

Day-ahead spot, hourly, EUR/MWh, energy-charts.info. Downloaded by `pricing.py` if a file is missing.

| file | hours | mean | min | max | hours < 0 |
|---|---|---|---|---|---|
| `2016_DE-AT-LU.csv` | 8784 | 28.98 | −130.09 | 104.96 | 97 |
| `2020_DE-LU.csv` | 8784 | 30.47 | −83.94 | 200.04 | 298 |
| `2024_DE-LU.csv` | 8784 | 78.51 | −135.45 | 936.28 | 457 |

- Tariffs: see root `README.md`
- 2016 profile day → nearest same weekday in the price year (±3 days)
