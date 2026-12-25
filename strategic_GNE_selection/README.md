# strategic_GNE_selection: market outcomes and fair GNEs

## Method

- Costs decoupled (J_i depends only on x_i), constraints shared; costs strictly convex in traded, storage (`p_cost`) and reactive power (`q_cost`)
- Lemma 1: Pareto-efficient point of the joint feasible set K → GNE; so optimise the fairness rule directly over K
- u_i = J_i(no trade) − J_i

| rule | maximises | cone program |
|---|---|---|
| `SW` | Σ u_i (= v-GNE) | QP |
| `SW_IR` | Σ u_i with u_i ≥ 0 | SOCP |
| `NBS` | Σ log u_i | damped Newton, SOCP steps; fallback exponential cone, smooth dual |
| `MM` | min u_i | SOCP |
| `LMM` | mean of the lowest N/4 (N = 4: = MM) | SOCP |
| `KS` | min u_i / u_i*, u_i* = best gain of i with all u ≥ 0 | N + 1 SOCP |
| `MM_cost` | − max J_i (raw cost, Hall et al. Table 1); ignores no trade, gains can be < 0 | SOCP |
| `SW_a3`, `MM_a3` | SW, MM with u_1 counted 3 times (comparability test; NBS does not change) | QP, SOCP |

- MM, LMM: + 1e-3 · Σ u_i as tie-break → efficient point
- Checks per point: best response of every prosumer (GNE if gain ≤ 1e-5 EUR + 1e-7·|J|); certified gap from one extra QP, independent of the solver
- Against stored Gurobi values (old data, active-only version, 8 days, N = 4/8/16): SW, SW_IR ≤ 3e-8, NBS ≤ 3e-5, MM ≤ 1.5e-5; repeated with reactive power and feeder on 4 days: same limits
- No trade is itself a GNE (test) → best possible equity (σ = 0) and participation (100 %) are reached without any trade

## Feeder

- pool, cyclic: same game in all networks except for the feeder limits → solved once without feeder, then checked in each network
- Limits hold → same optimum, multipliers 0 (`feeder_mode: relaxation`)
- A limit is violated → solved again with feeder, multipliers stored (`feeder_in_game`)

## Files

| file | role |
|---|---|
| `conic.py` | rules, best response, certificate, multipliers |
| `run_day.py` | days of one (N, market, price) |
| `batch_runs.py` | plans `pool`, `main`, `all36`; skips finished days; logs in `_logs/batch_runs/` |
| `test_market.py`, `p2p/test_setup.py` | 23 tests |
| `p2p/setup.py` | scenario → matrices, cost split, feeder check |
| `fgne.py` | game in sparse form (used by `conic.py`) + Gurobi solvers (not used now) |
| `run_fgne.py`, `batch_fgne.py`, `grid_search.py`, `var_search.py`, `explore_weights.py`, `plot_fgne.py`, `fgne.ipynb` | first campaign, Gurobi, bilateral only; KS, TW curve, GNE sampling |
| `RESEARCH_DESIGN.md` | old memo, theory part valid |

## Output `structures_v2/<s>/results/<date>/`

- `market.json`: J, gains, weights, cost split (grid, market, wear, fee, regularisation, storage value), certified gap, best-response check, feeder loading/voltage/multipliers, prices, no-trade costs
- `schedules.npz`: full schedules of every point

## Reactive power (same equations as `prosumer.py` / `network.py`)

- PV |q| ≤ P·tan(acos 0.90); BESS and EV: 8-sided P-Q polygon; load pf 0.95; heat pump pf 0.97
- Feeder: 8-sided P-Q line limit, voltage drop with r·P + x·Q
- q costs money (`q_cost`) and earns nothing → the devices' q is 0 unless a feeder limit is active; the reactive *load* always counts in the feeder
- Against the original Gurobi model (2 prosumers, 3 h, 3 buses; no limit / line limit / voltage limit active): costs equal to 1e-6 EUR

## Pool vs bilateral

- `p_cost` on the net position: pool p·q_i², bilateral p·(Σ_j p_ij)² (`trade_cost_on = 'net'`)
- → pool = all-to-all, per prosumer and for all 5 rules (tests; real data N = 8, 48 h: SW ≤ 7e-6 EUR)
- → ring, knn differ from the pool only through missing links (14 June, N = 8: S 9.475 vs 9.564 EUR; fee 0.295 vs 0.213)
- Original form p·Σ_j p_ij² (`'trade'`) made all-to-all look 3 % better than the pool
- Price of the change: with several partners the split between partners is not unique; costs and net positions are

## Horizon

- 48 h optimised, 30 min steps; BESS back to start at 48 h, EV energy valued at `ev_terminal_price` (as `prosumer.py`)
- `gains`: 48 h = what the players minimise; GNE check, rules and certificates hold here
- `gains_24h`: first 24 h + value of energy left in BESS/EV; `SW_IR`, `MM` can be slightly negative here
- Heat pump: indoor temperature at midnight equal with and without trade (N = 8, 14 Jan, 14 Jun) → no heat term needed

`run_sets.py`: N = 8, 20 random prosumer sets (pool) + 10 ring orders, 1080 days; `--list`, `--dry-run`, `--workers 3`. Waits for `batch_runs.py --plan all36`; `--now` skips the wait.
