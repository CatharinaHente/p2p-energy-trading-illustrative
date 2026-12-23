# P2P electricity trading: v-GNE vs fair GNEs

- Status, decisions, open points: `analysis/STATUS.md`
- Question: who gains from local trading at the social optimum (= v-GNE), and what does a fairer GNE cost?

## Two campaigns (do not mix)

| | current | first (Nov/Dec 2026) |
|---|---|---|
| folder | `structures_v2/` | `structures/` (read only, results on the Mac) |
| markets | **pool** (baseline), cyclic, knn | cyclic, knn |
| rules | SW, SW_IR, NBS, MM, LMM, KS, MM_cost, SW_a3, MM_a3 | SW, NBS, MM; part SW_IR, KS, TW |
| solver | Clarabel, no licence | Gurobi |
| weather | Hannover 02014, Luebeck 03086 | Kiel, Leipzig (mislabelled) |
| prices | BDEW totals, EEG January tariffs | markup 0.218/0.231/0.245 |
| days | same dates in all networks | shifted +0/+1/+2/+3 days |
| code | `run_day.py`, `batch_runs.py` | commit `c8bc964` |

## Study grid (current)

| factor | values |
|---|---|
| network | ieee33, lv3, lv5, lv6 |
| N | 4, 8, 16 (32 possible, later) |
| market | pool: one net position q_i, sum q_i = 0; cyclic; knn with k = N/4 (N >= 8) |
| price year | 2016, 2020, 2024 |
| days | 7th, 14th, 21st of each month 2016 |
| **structure-days** | 96 structures x 36 = **3456** |

- Model: 48 h horizon (day + 24 h lookahead), 30 min steps, active + reactive power, one model for all rules
- `structures_v2_24h_1h/`: same grid with 24 h, 1 h steps and per-trade `p_cost` (sensitivity)
- Name: `<network>_<N>_<pool|cyclic|knnK>[_p2020|_p2024]`

## Run

```bash
python strategic_GNE_selection/batch_runs.py --plan all36 --dry-run  # what is missing
python strategic_GNE_selection/batch_runs.py --plan all36 --workers 3 # resumes; safe to stop
python analysis/market_results.py                                    # tables + CSV
python -m pytest strategic_GNE_selection -q                          # 23 tests, ~25 s
```

## Files

| file | role | state |
|---|---|---|
| `config.py` | scenario switch; env vars `P2P_*` override | used |
| `scenarios.py` | SimBench + DWD profiles → data dict | used |
| `pricing.py`, `trading.py`, `network.py` | tariffs, trading graph, LinDistFlow | used |
| `prosumer.py` | one prosumer, 48 h model with reactive power | first campaign |
| `algo_central.py`, `algo_ADMM.py` | social optimum, consensus ADMM; no pool | first campaign |
| `metrics.py` | no-trade baseline, TW/NBS/MM/JI/Var | first campaign |
| `batch_main.py`, `batch_sweep.py` | one structure, full grid; no pool | first campaign |
| `requirements.txt` | packages of the current env | |

| folder | content |
|---|---|
| `strategic_GNE_selection/` | fair GNE computation |
| `analysis/` | metrics, notebooks, figures, status |
| `populations/` | prosumers per network |
| `prices/`, `weather/` | cached inputs |
| `structures_v2/` | current results (git-ignored) |
| `structures/` | first campaign: sweep logs, results only on the Mac |
| `logs/` | fair-GNE run logs and job lists |
| `docs/` | 3 HTML pages, partly outdated; DyNECT page = material for the thesis section |

## Setup

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt   # Mac: .venv/bin/python
```

- Current campaign: no Gurobi licence, no DyNECT, no internet needed
- `gurobipy` is only imported; a licence is needed only for the first-campaign scripts
- Results to the Mac: copy `structures_v2/`

## Model

Cost of prosumer i over the horizon, EUR:

$$
J_i=\Delta t\sum_t\Big[\lambda^{buy}_t b_t-\lambda^{sell}_t s_t-\pi_t\sum_j q_{ij,t}
+c_{bat}(c_t+d_t)+c_{ev}(c^{ev}_t+d^{ev}_t)+\mu\sum_j|q_{ij,t}|
+p\,(c_t^2+d_t^2+(c^{ev}_t)^2+(d^{ev}_t)^2+\sum_j q_{ij,t}^2)+q_c\,(\text{Q terms})\Big]
-\lambda^{term}(e^{ev}_T-e^{ev}_0)
$$

- q_ij > 0: i sells to j; reciprocity q_ij + q_ji = 0
- Balance: PV + buy + discharge + EV discharge = demand + sell + charge + EV charge + HP + Σ_j q_ij
- `cost`: full horizon, optimised. `cost_eval`: first 24 h + value of stored BESS/EV energy, reported

| parameter | value |
|---|---|
| battery and EV wear cost | 0.005 EUR/kWh |
| trade fee μ | 0.001 EUR/kWh |
| `p_cost` | 1e-3 EUR/kW²h, regularisation on storage power and on the **net** traded power, same in pool and bilateral; stored separately per result |
| `q_cost` | 1e-4 EUR/kvar²h, regularisation of q_pv, q_batt, q_ev |
| BESS SOC | 10-95 %, start = end = 30 % |
| EV SOC floor | 30 % winter, 20 % otherwise; start 90 %; V2G on |
| EV capacity factor | 0.8 winter, 1.0 otherwise |
| EV driving | 35 km/day, 0.17 (winter) / 0.15 kWh/km |
| efficiencies BESS, EV | 0.95 each way |
| indoor temperature | 19-23 °C, start 20 °C |
| λ^term | median buy price / 0.95 |
| grid limit, trade limit | 10×, 5× max demand |
| voltage limits | 0.90-1.10 p.u. (some buses lower max) |
| line, BESS, EV rating | 8-sided polygon, inner (cos π/8 = 0.924) |

- `ev_dod_max` in `scenarios.py`: not used
- ADMM: first campaign only

| tariff, ct/kWh | 2016 | 2020 | 2024 | source |
|---|---|---|---|---|
| mean household price | 29.75 | 32.26 | 40.09 | BDEW Strompreisanalyse 10/2026, p. 12-13 |
| fixed part | 26.28 | 28.62 | 30.68 | total - (1 + VAT) x mean spot |
| feed-in (<= 10 kWp, January) | 12.31 | 9.87 | 8.20 | BNetzA; 2020: energieatlas.bayern.de |

- buy = (1 + VAT) x max(spot, 0) + fixed; market price = (buy + sell) / 2

ADMM: ρ = 10 (adaptive ×2 / ÷2 every 10 iterations), tolerance 1e-5, batch without feeder.

## Results

See `analysis/STATUS.md`.
