# Status

2026-12-22. Status of the first campaign: git history of this file; its code: commit `c8bc964`.

## Decided

| topic | decision | numbers |
|---|---|---|
| baseline market | pool: 1 net position per prosumer, sum = 0 | cyclic, knn = sensitivity |
| GNE grid search | not repeated; rules are solved directly with certificate | old results kept |
| rules | SW (= v-GNE), SW_IR, NBS, MM, LMM, KS on every day; plus MM_cost (Hall Table 1), SW_a3, MM_a3 (prosumer 1 counted 3 times) | 9 points per day, N = 4: 8 |
| reactive power | in the model again (first fair-GNE campaign had none) | equations of `prosumer.py`, `network.py` |
| `p_cost`, `q_cost` | kept, 1e-3 EUR/kW²h and 1e-4 EUR/kvar²h | shares stored per prosumer |
| `p_cost` on trades | on the net position in every market → pool = all-to-all | difference ≤ 7e-6 EUR (N = 8) |
| horizon, steps | 24 h + 24 h lookahead, 30 min | as `batch_main.py` |
| evaluation, main | full 48 h: PoF, PoE, participation, equity, protection | `market_results.csv` |
| evaluation, extra | first 24 h: daily economic outcome | `market_results_24h.csv` |
| network model | LinDistFlow with reactive power | |
| earlier simulations | all kept | `structures/` (Mac), `structures_v2_24h_1h/` |
| weather | Hannover 02014, Lübeck 03086 | |
| prices | BDEW household totals 29.75 / 32.26 / 40.09 ct; feed-in 12.31 / 9.87 / 8.20 ct | |
| N | ≤ 16 for now | |
| days | same dates in all networks | first campaign: shifted by 0-3 days |
| solver | Clarabel (Goulart & Chen, arXiv:2405.12762), open source | interior point, cone programs |

## Campaign `structures_v2`

- 96 structures × 36 days = 3456 structure-days; 48 h, 30 min; the 14th of each month first (1152), then the 7th and 21st
- `structures_v2_24h_1h`: same grid, 24 h, 1 h, `p_cost` per trade (sensitivity: horizon + resolution)
- Resume / check: `python strategic_GNE_selection/batch_runs.py --plan all36 [--dry-run]`
- Tables: `python analysis/market_results.py` (48 h), `--horizon 24` (daily)

## References of the model

| part | reference | same / different |
|---|---|---|
| pool | Sousa et al. (2019), arXiv:1810.09859, eq. 2a-2f, after Moret & Pinson (2018) | same: Σ q_n = 0, cost γ on q_n. Different: every prosumer keeps its own retail tariff (there: community manager imports/exports); `p_cost`·q² added |
| bilateral trade, reciprocity | Sousa eq. 1c; Belgioioso et al. (2022), arXiv:2107.13444, eq. 7-8; Behrunani et al. (2023), arXiv:2302.04771, eq. 10a | same; fee on \|p\| as Belgioioso eq. 7 |
| quadratic trade cost | Behrunani et al. (2023), eq. 11: γ‖p_tr‖², read there as a network tariff | same form as the original `p_cost` per trade; now on the net position, so **not** eq. 11 any more: call it regularisation |
| line limit P² + Q² ≤ S² | Belgioioso eq. 16a | here 8-sided polygon, LinDistFlow |
| strongly convex own costs | Hall, Nax & Bolognani (2026), arXiv:2611.09060, Assumption 1 | assumption only, no regularisation term found (end of 7.3, Section 8 not read) |
| P2P price = midpoint | "mid-market rate", e.g. arXiv:1903.03922 | **open**: old note "Behrunani et al. 2021" was wrong (their price is optimised) |

- Moret & Pinson original not accessible from here → read it before citing

## Data checks (2026-12-22)

| data | result |
|---|---|
| spot prices | cache = energy-charts.info today: 8784 h, mean 28.98 / 30.47 / 78.51 EUR/MWh |
| retail price | mean of buy = BDEW total to 0.01 ct in all 3 years |
| SimBench profiles | 35136 rows, 0 missing, all used columns present, max 1.0 |
| **SimBench clock** | **error found and fixed**: time stamps have daylight saving, the code took row = day × 96 → 27 March to 30 October load and PV came 1 h too late against the prices, heat-pump temperature (UTC) 1-2 h off. Affects the first campaign too |
| feeders | LinDistFlow vs pandapower AC at base load: lowest voltage +0.0014 to +0.0025 p.u., line loading 2.5-3.1 points lower (no losses) |

Known limits: PV yield 575-697 kWh/kWp (typical for Germany: ~900-1000); household tariff also for offices/restaurants; feed-in rate ≤ 10 kWp also for the 30 kWp roof; base load constant at its peak all day; transformer not modelled (lv3: 94 % loaded at base load).

## Checks of the model

| check | result |
|---|---|
| new model vs original Gurobi model, with Q, 3 cases (free / line / voltage limit) | equal to 1e-6 EUR |
| stored first-campaign values | reproduced: SW, SW_IR ≤ 3e-8, NBS ≤ 3e-5, MM ≤ 1.5e-5 |
| pool = all-to-all without `p_cost` | equal |
| pool = all-to-all with `p_cost`, all 5 rules | equal (test ≤ 2e-4 EUR; real data, SW ≤ 7e-6 EUR) |
| 24 h vs 48 h, SW_IR, 14 Jan, N = 8 | min gain 0.000 over 48 h, −0.133 EUR over the first 24 h |

## For the text / Giuseppe

- No trade is a GNE. So the most equal outcome is σ = 0 and the best participation is 100 %, both without any trade. PoE = (F* − F)/F* is undefined for equity (F* = 0) → needs an efficiency floor or another equity measure
- PoE for protection works: reference = LMM (lowest N/4), certified optimum over all GNEs
- If no feeder limit is active, pool and cyclic outcomes are identical in all networks: PoE does not depend on topology or placement; only knn changes (its graph uses feeder distance)

## Open

| # | what |
|---|---|
| 1 | PoE definition (Giuseppe) → only `analysis/market_results.py` changes, no rerun |
| 2 | feeder never active? then a placement study needs a stressed case (more PV/EV or lower line limit) |
| 3 | line limit: LV = smallest cable of the feeder; ieee33 = 5 MVA set by hand, 92 % used by the base load alone |
| 4 | figures/notebooks in `analysis/` read the first campaign only; new ones needed |
| 5 | demo folder: one small working example |
| 6 | N = 32 |
| 8 | DyNECT/NashOpt section: `docs/dynect_reductions.html`, notebooks at commit `c8bc964` |
| 9 | reference for the midpoint price |

## Deleted 2026-12-22 (all in commit `c8bc964`)

`.ipynb/`, `ieee33.ipynb`, `main.py`, `plots.py`, `fairness_optima.py`, `validated_versions.txt`, `own_criterion_check.*`, `run_sw_ir.py`, old GNE suite + 2 notebooks + tests, `p2p/vgne.py`, `p2p/fairness.py`, 3 finished log files

## Added 2026-12-23

| topic | state |
|---|---|
| other loads on the feeder | constant rated values (LV3/5/6: 331/409/441 kW); SimBench time series: max 144/186/186 kW, net min -90/-42/-6 kW incl. PV of other households |
| effect on results | none found: N = 16, pool 2016/2024 + cyclic 2024, 31 cases, all saved rules: max loading 0.36 (LV) with real series, v 0.982-1.009, 0 violations; IEEE33 also with 0 kW other load. Not checked: kNN, N = 4/8, KS ideal points |
| TODO | time-varying loads in `network.py` / `p2p/setup.py` after the campaign; recheck all schedules; re-solve only days with a violated limit; IEEE33 has no time series |
| prosumer sets | `run_sets.py`: set01-20 (8 of 33, pool), ord01-10 (ring order), 12 days x 3 prices = 1080 days, results `structures_v2_sets/` |
| NBS undefined | 2016-01-21, price 2020, N = 4 and 8: no gain from trade possible |

## Added 2026-12-25

| topic | state |
|---|---|
| open work | `TODO_2026-12-25.md` (repo root) |
| solver failures | 3 of 3456 days, all kNN, price 2024, `NumericalError`: N = 16 lv5 2016-05-07 (ideal gain, whole day missing), N = 16 ieee33 2016-10-07 (MM_a3), N = 8 ieee33 2016-06-07 (MM_cost) |
| fix | `conic.py`, `_solve`: retry only after a failure; same constraints, same 1e-9 target, other scaling / regularisation of the linear algebra |
| solver status `AlmostSolved` | frequent for MM, LMM, KS, MM_a3, MM_cost (38-58 % of points): cone solver stopped before 1e-9. Points are then polished with exact best responses and certified independently |
| accuracy of stored points, 3455 days | max constraint violation 5e-9, max best-response gain 6e-9 EUR, certified gap <= 9.2e-6 EUR (without the undefined NBS day), ideal gains <= 5.1e-5 EUR |

## Added 2026-12-28: prosumer groups and ring orders

N = 8, ieee33, 12 days x 3 prices, 48 h; `python analysis/set_results.py` -> `set_results.csv`, `set_summary.csv`. Median PoF per label, then range over labels:

| | 20 groups, pool: min / median / max | reference pool | 10 ring orders: min / median / max | reference ring |
|---|---|---|---|---|
| S(v-GNE), mean, EUR | 1.68 / 8.90 / 16.22 | 10.34 | 10.22 / 10.25 / 10.30 | 10.27 |
| share with u >= 0, v-GNE | 0.59 / 0.73 / 0.86 | 0.75 | 0.69 / 0.71 / 0.75 | 0.71 |
| PoF SW_IR | 0.4 / 0.8 / 5.2 % | 0.9 % | 1.0 / 1.1 / 1.2 % | 1.1 % |
| PoF KS | 1.0 / 1.9 / 5.7 % | 2.0 % | 2.4 / 2.7 / 2.8 % | 2.7 % |
| PoF MM | 1.1 / 3.1 / 5.7 % | 3.0 % | 4.0 / 4.4 / 5.0 % | 4.7 % |
| PoF NBS | 1.1 / 2.9 / 5.7 % | 3.3 % | 4.0 / 4.2 / 4.6 % | 4.5 % |
| PoF LMM | 1.1 / 3.3 / 5.8 % | 3.8 % | 4.7 / 5.4 / 6.7 % | 6.3 % |

- order SW_IR < KS < {MM, NBS, LMM} in all 30 labels; SW_IR lowest by construction; MM, NBS, LMM change places
- checks: 0 points not certified, max loading 0.939, no feeder limit active
