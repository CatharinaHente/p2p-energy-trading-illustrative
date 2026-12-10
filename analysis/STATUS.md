# Status (2026-12-03)

## Working and verified

| item | evidence |
|---|---|
| Batch sweep complete | 84 structures (4 networks × N 4/8/16/32 × cyclic/knn × 2016/2020/2024) × 36 days = 3024 days with `centralized`, `no_trade`, `fairness`; no `infeasible` markers left |
| Batch result = v-GNE | Lemma 1 (decoupled costs, shared constraints): the social optimum is a GNE; it is the normalized equilibrium with equal weights (Hall Prop. 3) |
| Centralized = distributed | ADMM vs centralized max \|ΔJ_i\| = 4.3e-4 EUR over the 182 days where ADMM ran |
| Network feasibility | no voltage violations; line congestion on 3 of 3024 days (lv5_32, 2024 prices: 06-09 knn, 12-16 cyclic and knn) |
| f-GNE pipeline | every selected point (SW, MM, MMloss, NBS, frontier, sampled GNEs) passes the exact best-response check (gap 0); NBS optimality certified (gap ≤ 1e-11) |
| Lean f-GNE batch | `batch_fgne.py --plan monthly_all` **stopped 2026-12-04 at 892/1008 days** (1 h, SW/MMloss/NBS); resumable, finished days are skipped |
| Tests | `strategic_GNE_selection/test_strategic_GNE_selection.py`: 13 passed |
| Analysis notebooks | `analysis/00–05` execute without errors on the current data |

## Partial (works, but limited coverage)

1. **GNE selection only partly computed.** Full pipeline (Hall MM, a₁ scaling, frontier,
   samples): one day, ieee33 cyclic N 4–32 (2016-06-14), and lv3_4_cyclic (2016-06-15).
   Monthly lean panel (12 days × 84 structures) is in progress, ETA ~12–15 h. The other
   24 days per structure are an optional extension (`--plan everything`, ~70 h more at 1 h).
1b. **Weight-sweep exploration (pilot, 2026-12-04).** `explore_weights.py` + `analysis/explore_plot.py`,
   ieee33_4_cyclic, 12 monthly days, 553 weight vectors per day (grid, lines SW → NBS/MMloss
   weights and opposite, clouds σ = 0.3 in log weight), ~45 s/day. No swept point beats MMloss
   (worst-off gain) or NBS (Nash product) on any day. Points where nobody loses: 0.4–25 % of
   the sweep; on 7 of 12 days they lie within ~10 % of equal weights (|log w| ≤ 0.09), so the
   global grid and the σ = 0.3 clouds miss them. Next round (N = 4, 8) needs a fine local sweep
   (σ ≈ 0.02–0.05). Extreme weight ratios ≥ 3e7 fail the GNE check (costs below solver
   tolerance; 18 points, dropped in the plots): cap the ratio at ~1e4. Feb 14 has
   S_SW = 0.006 EUR, so ratios to S_SW (PoF) are meaningless there; guard by an absolute floor.
   Selection by evaluation metric over the pool (`analysis/explore_select.py`): TW/S → SW,
   min_gain → MMloss, geo_gain → NBS (swept ties at 1e-14). JI_J, Var_J (on costs) and d_mean
   pick extreme GNEs with losses up to 8 EUR (full pool): not usable as selection rules. L,
   n_losers, loss_ratio give the "max S with nobody losing" point, median PoF 1.1 % vs NBS 3.8 %,
   MMloss 5.5 %; exact version: min ΣJ s.t. J_i ≤ J̄_i (monotone → GNE by Lemma 1).
   **SW_IR implemented** (`fgne.solve_sw_ir`: dual over μ ≥ 0 with weighted QPs + exact face LP;
   Gurobi's QCP barrier stopped at status 13, so not used). `run_sw_ir.py` standalone, 12 days
   ieee33_4: all GNE, dual gap ≤ 1e-10, ~1 s/day, SW already IR on 3 days. Median PoF 0.5 %
   (max 4.9 %) vs NBS 3.7 %, MMloss 5.9 %; losers are lifted to exactly 0 gain, Jain on gains
   drops (0.47 vs SW 0.59). Jain on gains, selected from the IR sweep pool, ≈ MMloss (equal gains
   at N = 4); TW = SW. **To do before the batch restart:** add SW_IR to `run_fgne.py --lean`
   and run `run_sw_ir.py` over the 892 finished lean days (no rerun of those).
2. **ADMM coverage.** Distributed runs exist for 4 structures fully (ieee33 4/8/16 cyclic,
   lv3_4 cyclic), ieee33_32_cyclic 22/36, and a handful of single days. It is a validation of
   the centralized result, not used in the comparisons.
3. **Resolution of the GNE runs.** Lean panel at 1 h. On the trial day, 1 h gave 10–15 %
   higher gains than 30 min at every N; PoF/PoO are ratios, so less affected, but absolute EUR
   differ from the batch.

## Problems and caveats (ordered by importance)

1. **Quadratic cost term: modelled cost or regularisation?** Both the batch and the f-GNE
   game contain `p_cost = 1e-3 EUR/kW²h` on battery, EV and trades (p2p/setup.py builds it
   into the game and into `evaluated_costs`); only the extra 1e-9 solver regularisation is zero
   in the f-GNE runs, and `q_cost` (reactive power) exists only in the batch (≈ 0 EUR). Per
   prosumer-day the p_cost term is up to ~0.05–0.2 EUR, the order of the median |gain|.
   Batch and f-GNE are therefore the same game and directly comparable. Decision needed for the
   thesis text: present p_cost as a modelled cost (quadratic wear / trade friction, needs a
   citation) — then nothing changes — or as regularisation, then re-evaluate economic costs
   for both (SO side post hoc from schedules, no-trade side needs a re-solve).
2. **Horizon mismatch batch vs GNE runs.** Batch: 48 h optimisation (24 h lookahead),
   evaluated on the first 24 h, 30 min. GNE runs: 24 h, no lookahead, 1 h. On 139 N = 4 days
   the loser pattern agrees (94 % same prosumer-days losing, loser share 21.0 vs 20.9 %), the
   EUR amounts differ (batch: S −10 %, L +25 %). Compare fair points
   only with the SW of the same GNE run (05_gne does this; cell 4g quantifies the difference
   to the batch).
3. **Negative total gain on 46 batch days** (min S = −1.41 EUR/day). The social optimum cannot
   lose against no trade on its own objective, so this comes from evaluation: 24 h evaluation of
   a 48 h plan (terminal valuation of battery/EV energy), the p_cost term of item 1, and the
   no-trade fallback that relaxes the EV departure SOC when the standalone problem is
   infeasible (`metrics.no_trade_costs`). Worth isolating which one dominates.
4. **MM certificates loose at N ≥ 16.** MMloss gaps 0.02–0.08 EUR against values of
   0.12–0.18 EUR; Hall's raw MM up to 0.36 EUR at N = 32 (dual bundle stops at 17 iterations or
   hits the 200 cap). The points are verified GNEs, but optimality of the selection is not
   tightly certified. *Fix:* bundle stopping on the actual primal–dual gap, more iterations.
   **Lean panel (2026-12-04, 874 runs): MMloss fails outright on 31 runs.** On these runs the NBS
   min gain is above the MMloss min gain, which cannot happen at the MMloss optimum. 13 % of the
   N = 32 runs, mostly knn8, ~2 % at N = 8/16, none at N = 4. On 15 runs MMloss is not even IR
   (worst: lv6_32_knn8 2016-06-17, MMloss min −25.5 EUR vs NBS +0.17, certified gap 25.9 EUR).
   All 31 runs came from `source = 'dual weights+SLP'`, i.e. the barrier start was not used and
   the SLP did not get far from the dual's weighted point. The `mm_certified_gap` field already
   flags them. *Fix (no rerun decided):* in `solve_mm`, also start the SLP from NBS / SW and keep
   the best; post hoc, the analysis can take max(MMloss, NBS, SW) on the min-gain criterion
   (all three are verified GNEs) or drop runs with gap > 1e-2 EUR.
5. **Numerical failure in the weighted QP** (Gurobi status 3 on ieee33_4_cyclic_p2020,
   2016-04-14, during the MM dual). Fixed with a retry (scaled weights, NumericFocus,
   barrier); watch `grep FAILED` in the batch log.
6. **d_i (proportional savings) unreliable.** 2776 prosumer-days have |J_nt| < 0.5 EUR and
   18 % have negative J_nt (net exporters), so d_i explodes or flips sign (the d_Var outlier).
   Use EUR gains; report d_i only with a guard. Jain's index on costs has the same sign issue.
7. **PoO definition.** `fairness_optima.poo` gives PoO ≤ 0 for MM (ratio of negative values)
   and is undefined when x_SO has a loser. `analysis/panel.py` uses
   PoO = 1 − max(F(x_SW), 0)/F(x_F) (= 1 when SW leaves a loser) plus the unclipped
   fair_gain in EUR. `fairness_optima.py` (central x^fair incl. NonConvex JI) is superseded by
   the f-GNE pipeline (Lemma 1: a Pareto-efficient fair optimum over K is a GNE).
8. **Factor confounding.**
   - knn uses k = N/4 (2/4/8), cyclic has degree 2: the graph effect at N = 32 is mostly
     connectivity, not topology. At N = 8 knn and cyclic coincide on 6 % of days.
   - Price years change only spot prices, markups and feed-in tariffs; weather, load and
     PV stay 2016 (weekday-aligned).
   - Networks use shifted days (+0/+1/+2/+3), so network comparisons are not on identical
     weather days; within a network all factors are paired.
9. **IEEE33 is an MV feeder** (12.66 kV) with median max loading 88 % of rating vs 46–70 % on
   the LV feeders; present it as a benchmark, not an LV community. (Note for the networks page
   still pending.)
10. **Weather stations mislabelled — rerun deferred (decide in the cleanup round).**
    scenarios.py uses DWD 02564 as "Hanover" and 02928 as "Lübeck"; per the DWD station list
    these are Kiel-Holtenau and Leipzig-Holzhausen, paired crosswise (Kiel stands in for
    Hannover, ~215 km; Leipzig for Lübeck, ~300 km). Intended: Hannover 02014,
    Lübeck-Blankensee 03086. Introduced in commit 1693842 (2026-10-18); copied unchecked into
    the networks website references. Measured impact (2016, used vs intended): hourly
    correlation 0.95–0.96, heating driver Σmax(0, 20 − T) over the analysis days +3.0 %
    (Hannover) / −3.3 % (Lübeck), single days up to ~4 K of a ~10 K mean. Temperature only
    enters HP thermal demand. Options: (a) keep results, name Kiel-Holtenau and
    Leipzig-Holzhausen in the thesis, fix labels in scenarios.py and the website reference;
    (b) switch IDs and rerun batch + f-GNE batch, ideally together with the other reruns.
11. **Retail price components.** `pricing.py` markups (0.218/0.231/0.245 EUR/kWh) do not match
    the components listed in its docstring; check against BDEW 2016/2020/2024 (open).
12. **References.** metrics.py cites "Hall et al. (2025) Table II" for NBS, should be Hall,
    Nax & Bolognani (2026), Table 1. Behrunani reference to be replaced (networks page).
13. **Stale code.** `.ipynb/fairness.ipynb`, `.ipynb/seasonal.ipynb` import functions that no
    longer exist (`fair_optimal_SW`, `sw`, `var_savings`); `ieee33.ipynb` is superseded by
    `analysis/`. The old `fair_gne/1h/{reduction,selection}` folders of the trial day belong
    to the previous pipeline.
14. **Websites out of date.** GNE review page does not yet contain the new MM method (dual
    bound + SLP + polish), the lean batch or results.
15. **Nothing committed since 4746fd7.** `structures/` (5.8 GB) is untracked; code changes in
    config, pricing, scenarios, batch_sweep, fgne, run/plot/batch_fgne and analysis/ are not
    committed.
