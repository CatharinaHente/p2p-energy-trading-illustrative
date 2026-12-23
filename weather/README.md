# weather

DWD hourly air temperature 2016, interpolated to 15 min, 35136 rows. Used only for heat-pump heat demand.

| file | station | mean / min / max, °C | used |
|---|---|---|---|
| `dwd_02014_2016.csv` | Hannover | 10.32 / −12.0 / 34.0 | current |
| `dwd_03086_2016.csv` | Lübeck-Blankensee | 9.67 / −11.3 / 32.4 | current |
| `dwd_02564_2016.csv` | Kiel-Holtenau | 9.9 / −8.3 / 30.2 | first campaign only |
| `dwd_02928_2016.csv` | Leipzig-Holzhausen | 10.35 / −11.2 / 34.9 | first campaign only |

- Time stamps are UTC; `scenarios.py` converts to local time
- 03086: 10 missing hours (19 June 22:00 - 20 June 07:00), interpolated; no analysis day
