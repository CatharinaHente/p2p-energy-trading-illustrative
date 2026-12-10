"""Write (and optionally execute) the analysis notebooks from one source.

    python build_notebooks.py              # write notebooks only
    python build_notebooks.py --execute    # write + run (kernel: --kernel, default python3)

00_overview_vGNE.ipynb       broad comparison at the v-GNE (batch): N, network, graph, price, season
00_overview_fGNE.ipynb       the same figures at selected fair GNEs (POINTS), one row per point
01_network_<net>.ipynb       one per network, same template (NETWORK option at the top)
05_gne.ipynb                 f-GNE selection, PoF / PoO (run_fgne / batch_fgne output)
Edit the cells here, not in the notebooks, so the four network notebooks stay identical.
"""
import argparse
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent

SETUP = '''import sys
from pathlib import Path
HERE = Path.cwd() if (Path.cwd() / 'panel.py').exists() else Path.cwd() / 'analysis'
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from IPython.display import display
import panel as P

P.style()
pd.set_option('display.precision', 3)
pd.set_option('display.width', 160)
day, pros = P.load_panel()          # P.load_panel(refresh=True) after new batch runs'''


def md(s):
    return nbf.v4.new_markdown_cell(s.strip('\n'))


def code(s):
    return nbf.v4.new_code_cell(s.strip('\n'))


# ══════════════════════════════════════════════════════════════════════════════
# 00 overview
# ══════════════════════════════════════════════════════════════════════════════

DEFS = r"""
| symbol | definition (per day, evaluated 24 h, EUR) |
|---|---|
| gain$_i$ | $J_i(\bar x) - J_i(x)$, no-trade cost minus cost at the selected point $x$ |
| $S$ | $\sum_i$ gain$_i$, total gain (absolute TW) |
| $B$, $L$ | $\sum_i \max(\text{gain}_i,0)$, $\sum_i \max(-\text{gain}_i,0)$: winners' gains, losers' losses; $S=B-L$ |
| $L/B$ | share of the winners' gains needed to compensate all losers |
| TW | $S / \sum_i J_i(\bar x)$ (metrics.tw) |
| loser share | fraction of prosumers with gain $< -10^{-6}$ |
"""

INTRO = {
    'vGNE': r"""
# Overview, v-GNE: who gains from P2P trading

All 84 run structures × 36 days, at the batch result: the centralized social optimum, which is
the variational GNE (Lemma 1). Benchmark: individual no-trade operation $\bar x$. Every figure
cell is independent; pick what you present. The same figures for the fair GNEs are in
`00_overview_fGNE.ipynb`.
""",
    'fGNE': r"""
# Overview, f-GNE: the same figures at the fair GNEs

Selected GNEs from `batch_fgne.py` (lean: middle day of every month × 84 structures, 1 h,
24 h horizon, same costs as the batch incl. the quadratic p_cost), all verified GNEs. Pick the points in `POINTS`; every figure
draws one row per point on the identical set of days, y-axes shared per column.

| point | selection over $\mathcal K$ (Hall, Nax & Bolognani 2026, Table 1) |
|---|---|
| `SW` | v-GNE of the same run, $\min\sum_i J_i$ (reference) |
| `NBS` | Nash bargaining, $\max \sum_i \log(J_i(\bar x) - J_i)$ |
| `MMloss` | maximin on gains, $\max\min_i (J_i(\bar x) - J_i)$ |
| `v-GNE (batch)` | batch result on the same days (48 h horizon with 24 h lookahead, 30 min) |

Compare points with `SW` of the same runs, not with the batch (different horizon and
resolution, see `STATUS.md`). Trade volume and line loading are not stored by the lean runs.
""",
}

OPTIONS = {
    'vGNE': """
NETWORKS = P.NETWORKS            # e.g. ['ieee33', 'lv5']
POPS     = P.POPULATIONS         # [4, 8, 16, 32]
BASE     = dict(graph='cyclic', price=2016)   # held fixed while another factor varies
STAT     = 'mean'                # 'mean' keeps S = B - L exact; 'median' is robust
PER_PROSUMER = False             # economic gap in EUR/day (False) or EUR/prosumer/day (True)
SAVE     = False                 # True: export PNGs to analysis/figures/vGNE/

day, pros = P.load_panel()       # P.load_panel(refresh=True) after new batch runs
ALL  = {'v-GNE': (P.select(day, network=NETWORKS, N=POPS), P.select(pros, network=NETWORKS, N=POPS))}
""",
    'fGNE': """
POINTS   = ['SW', 'NBS', 'MMloss']   # any subset/order of 'SW', 'NBS', 'MMloss', 'v-GNE (batch)'
NETWORKS = P.NETWORKS
POPS     = P.POPULATIONS
BASE     = dict(graph='cyclic', price=2016)
STAT     = 'mean'
PER_PROSUMER = False
SAVE     = False                 # True: export PNGs to analysis/figures/fGNE/

panels = P.fgne_panel(POINTS)    # re-run as batch_fgne.py progresses
ALL = {k: (P.select(d, network=NETWORKS, N=POPS), P.select(q, network=NETWORKS, N=POPS))
       for k, (d, q) in panels.items()}
d0 = next(iter(ALL.values()))[0]
print(f"{len(d0)} structure-days (of 1008) with all points: {list(ALL)}")
display(d0.pivot_table(index=['network', 'N'], columns=['graph', 'price'], values='date',
                       aggfunc='count').fillna(0).astype(int))
""",
}

GAP_MD = """
## 2 · Economic gap (winners' gains vs losers' losses)
Green: gains of those who win; red (down): losses of those who lose; diamond: net $S$.
The number under each red bar is $L/B$, the share of the gains needed to compensate the losers.
"""

INVENTORY = """
D, Q = ALL['v-GNE']
display(D.pivot_table(index=['network', 'N'], columns=['graph', 'price'], values='date', aggfunc='count'))
display(pd.Series({
    'days (structure × date)': len(D),
    'centralized == ADMM: max |ΔJ_i| [EUR] (where ADMM ran)': D['admm_max_dev'].max(),
    'days with ADMM result': int(D['admm_max_dev'].notna().sum()),
    'days with line congestion': int(D['congestion'].sum()),
    'days with voltage violation': int(D['voltage_violation'].sum()),
    'median max line loading': D['max_loading'].median(),
    'days with nobody losing': f"{D['IR'].mean():.1%}",
    'days with negative total gain S': int((D['S'] < 0).sum()),
    'prosumer-days with |J_nt| < 0.5 EUR (d_i unreliable)': int((Q['J_nt'].abs() < .5).sum()),
}, name='value').to_frame())
"""


FGNE_HOW = r"""
## What the f-GNEs are, compared with the v-GNE, and how they are computed

**One game, many equilibria.** Every prosumer $i$ minimises its own cost $J_i(x_i)$ (energy bill,
quadratic p_cost, no-trade benchmark $\bar x$ as reference). The prosumers interact only through
**shared constraints** in the joint feasible set $\mathcal K$: a bilateral trade must match on both
sides ($q_{ij} = -q_{ji}$ on every edge of the trading graph), plus the grid constraints of the
game. Shared constraints make the game a *generalized* Nash game, and it has a **continuum** of
GNEs: once a trade schedule is set, no prosumer can change it on its own, so almost any
compatible trade schedule (with each player's best response to it) is an equilibrium. Many of
these are worse than no trade for some prosumers (§3 of `05_gne`).

**v-GNE = social optimum (`SW`, and the batch).** The variational GNE gives all players the same
multiplier on the shared constraints. With decoupled costs it is the minimiser of
$\sum_i J_i$ over $\mathcal K$ (Lemma 1, Hall Prop. 3), so it is efficient but ignores *who*
gets the gain: individual prosumers can end up below $\bar x$.

**f-GNE = the GNE that is best for a fairness criterion $f$** (Hall, Nax & Bolognani 2026, problem
(10)): $x^{f} \in \arg\min_{x \in S^{GNE}} f(J(x))$. Optimising directly over the GNE set $S^{GNE}$ is
hard. Lemma 1 avoids that: if $f$ is non-decreasing in every $J_i$, a Pareto-efficient minimiser
of $f$ over the whole of $\mathcal K$ is already a GNE. So each f-GNE is a convex problem over $\mathcal K$:

| point | problem over $\mathcal K$ | solver (`fgne.py`) | certificate |
|---|---|---|---|
| `SW` (v-GNE) | $\min \sum_i J_i$ | one QP (`weighted`, weights 1) | exact |
| `MMloss` | $\min \max_i (J_i - \bar J_i)$, i.e. raise the worst-off gain | Lagrangian dual (bundle) gives a lower bound; SLP with trust region gives an exactly feasible primal (`solve_mm`) | gap = value − dual bound |
| `NBS` | $\max \sum_i \log(\bar J_i - J_i)$ | convex dual in the weights, L-BFGS over weighted QPs, Frank-Wolfe on the optimal face if needed (`solve_nbs`) | duality gap |

All three are **reweightings of the same game**: each lands at $\arg\min_{\mathcal K} \sum_i w_i J_i$
for some weights $w$ (`SW`: $w = 1$; `MMloss`/`NBS`: the dual weights $\lambda$ found by the solver),
i.e. at another *normalized* equilibrium on the Pareto frontier. The v-GNE weighs everyone
equally in EUR. The fair points put more weight on the prosumers who gain little or lose.

**After solving**, every point is (i) *polished* by exact best responses (Pareto improvements only,
so $f$ cannot get worse and feasibility is restored) and (ii) *verified* against Hall Def. 1: for every
prosumer the exact best response to the others may not improve its cost by more than 1e-5 EUR
(`verify`, `br_gap`). The no-trade benchmark $\bar J$ is solved in the same model with all trades
fixed to 0.

**How to read the comparison.** All points come from the same run (same day, 1 h, 24 h horizon), so
`SW` vs `NBS`/`MMloss` changes only the selection rule. By construction $S(\text{SW}) \ge S(\text{fair})$:
PoF $= 1 - S(\text{fair})/S(\text{SW})$ is the total gain given up for fairness, and the fair points
have min gain $\ge$ that of `SW` (MMloss) or all gains $> 0$ (NBS, when such a point exists).
"""


def overview_nb(kind):
    cells = [
        md(INTRO[kind] + DEFS),
        *([md(FGNE_HOW)] if kind == 'fGNE' else []),
        code(SETUP.replace("day, pros = P.load_panel()          # P.load_panel(refresh=True) after new batch runs",
                           "import figs as F")),
        md('## Options'),
        code(OPTIONS[kind] + f"""
BASE_SETS = {{k: (P.select(d, **BASE), P.select(q, **BASE)) for k, (d, q) in ALL.items()}}
def save(fig, name): P.save(fig, name, SAVE, '{kind}')
"""),
    ]
    if kind == 'vGNE':
        cells += [md('## 0 · Data inventory and sanity checks'), code(INVENTORY)]
    cells += [
        md('## 1 · Headline table\nBase case (cyclic graph, 2016 prices); means over days.'),
        code('F.headline(BASE_SETS)'),
        md(GAP_MD),
        code("""
# 2a  by community size, one column per network (base case)
fig = F.gap_grid(BASE_SETS, 'N', 'network', POPS, NETWORKS, STAT, PER_PROSUMER,
                 'Economic gap by community size')
save(fig, '2a_gap_by_N')
"""),
        code("""
# 2b  original line style (ieee33.ipynb), all networks pooled
fig = F.gap_lines(BASE_SETS, 'N', POPS, STAT, PER_PROSUMER); save(fig, '2b_gap_lines')
"""),
        code("""
# 2c  by season, one column per N (base case)
fig = F.gap_grid(BASE_SETS, 'season', 'N', P.SEASONS, POPS, STAT, PER_PROSUMER,
                 'Economic gap by season', panel_fmt='N = {}')
save(fig, '2c_gap_by_season')
"""),
        code("""
# 2d  by price year (cyclic graph), one column per N
S_ = {k: (P.select(d, graph='cyclic'), q) for k, (d, q) in ALL.items()}
fig = F.gap_grid(S_, 'price', 'N', P.PRICE_YEARS, POPS, STAT, PER_PROSUMER,
                 'Economic gap by price year (2016: DE-AT-LU; 2020, 2024: DE-LU)', panel_fmt='N = {}')
save(fig, '2d_gap_by_price')
"""),
        code("""
# 2e  by trading graph (2016 prices; knn exists for N >= 8, k = N/4)
NK = [n for n in POPS if n >= 8]
S_ = {k: (P.select(d, price=2016, N=NK), q) for k, (d, q) in ALL.items()}
fig = F.gap_grid(S_, 'graph', 'N', P.GRAPHS, NK, STAT, PER_PROSUMER,
                 'Economic gap by trading graph', panel_fmt='N = {}')
save(fig, '2e_gap_by_graph')
"""),
        md('## 3 · Efficiency and individual rationality across community size'),
        code("fig = F.trend_grid(BASE_SETS, x_order=POPS); save(fig, '3_efficiency_IR_vs_N')"),
        md('## 4 · Seasonality (base case)'),
        code("fig = F.seasonality(BASE_SETS, POPS); save(fig, '4_seasonality')"),
        md('## 5 · Paired factor effects\nSame network, N, other factors and day; only the factor changes.'),
        code("fig = F.paired_grid(ALL, 'graph', 'cyclic', ['knn']); save(fig, '5a_paired_graph')"),
        code("fig = F.paired_grid(ALL, 'price', 2016, [2020, 2024]); save(fig, '5b_paired_price')"),
        code('F.effect_table(ALL)'),
        md('## 6 · Who loses? Prosumer types (base case, all networks)'),
        code("""
fig, tab = F.who_loses(BASE_SETS, POPS); save(fig, '6_who_loses')
display(tab.style.format('{:.0%}'))
"""),
        code("""
NET, NN = 'ieee33', 8            # any network / N
fig = F.individual(BASE_SETS, NET, NN); save(fig, f'6b_individual_{NET}_{NN}')
"""),
        md('## 7 · Fairness indicators (compact)'),
        code("""
fig, tab = F.fairness_lines(BASE_SETS); save(fig, '7_fairness_indicators')
display(tab)
"""),
        md('## 8 · Heatmap: which days produce losers'),
        code("""
VALUE = 'loser_frac'             # or 'L', 'min_gain', 'S_per_pros', 'loss_ratio'
fig = F.heatmap(BASE_SETS, VALUE); save(fig, f'8_heatmap_{VALUE}')
"""),
    ]
    if kind == 'vGNE':
        cells += [md('## 9 · Trading volume and network use (base case)'),
                  code("fig = F.trade_network(BASE_SETS['v-GNE'][0]); save(fig, '9_trade_network')")]
    return cells


# ══════════════════════════════════════════════════════════════════════════════
# 01 per-network template
# ══════════════════════════════════════════════════════════════════════════════


def network_nb(net):
    return [
        md(f'''
# Network analysis: {net}
Same template for every network (generated by `build_notebooks.py`); change `NETWORK` to
reuse. Base case = cyclic graph, 2016 prices.
'''),
        code(SETUP),
        code(f'''
NETWORK = '{net}'
POPS = P.POPULATIONS
STAT = 'mean'
PER_PROSUMER = False
SAVE = False                     # True: export PNGs to analysis/figures/
D = P.select(day, network=NETWORK)
Q = P.select(pros, network=NETWORK)
base = P.select(D, graph='cyclic', price=2016)
def save(fig, name): P.save(fig, name, SAVE, NETWORK)
print(P.NETWORK_LABEL[NETWORK], '|', len(D), 'days over', D.structure.nunique(), 'structures')
'''),
        md('## Headline table (all structures of this network, means over 36 days)'),
        code('''
cols = ['S', 'S_per_pros', 'TW', 'B', 'L', 'loss_ratio', 'loser_frac', 'min_gain', 'IR',
        'trade_kwh', 'max_loading']
display(D.groupby(['N', 'graph', 'price'])[cols].mean().round(3))
'''),
        md('## Economic gap: N × trading graph × price year'),
        code('''
combos = [(g, p) for g in P.GRAPHS for p in P.PRICE_YEARS]
fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
for ax, (g, p) in zip(axes.flat, combos):
    s = D[(D.graph == g) & (D.price == p)]
    P.gap_bars(ax, s, 'N', sorted(s.N.unique()), STAT, PER_PROSUMER)
    ax.set_title(f'{g}, {p} prices', fontsize=10); ax.set_xlabel('prosumers N')
axes[0, 0].legend(fontsize=8)
fig.tight_layout(); save(fig, 'gap_grid'); plt.show()
'''),
        code('''
fig, axes = plt.subplots(1, len(POPS), figsize=(3.3 * len(POPS), 3.6))
for ax, n in zip(axes, POPS):
    P.gap_bars(ax, base[base.N == n], 'season', P.SEASONS, STAT, PER_PROSUMER)
    ax.set_title(f'N = {n}'); ax.tick_params(axis='x', labelsize=8)
axes[0].legend(fontsize=8)
fig.suptitle('Economic gap by season (base case)', x=.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, 'gap_season'); plt.show()
'''),
        md('## Individual prosumers'),
        code('''
N_DETAIL = POPS                       # e.g. [8]
Qb = P.select(Q, graph='cyclic', price=2016)
for NN in N_DETAIL:
    sub = Qb[Qb.N == NN]
    lab = sub.groupby('i')['name'].first()
    stats = sub.assign(lose=sub.gain < -P.TOL).groupby('i').agg(
        mean=('gain', 'mean'), lose=('lose', 'mean'), Jnt=('J_nt', 'mean'), J=('J', 'mean'))
    order_i = stats['mean'].sort_values().index
    fig, axes = plt.subplots(1, 3, figsize=(14, .3 * NN + 1.8), sharey=True,
                             gridspec_kw=dict(width_ratios=[1, 1.4, .8]))
    y = np.arange(len(order_i))
    axes[0].hlines(y, stats.loc[order_i, 'Jnt'], stats.loc[order_i, 'J'], color=P.C['grey'])
    axes[0].scatter(stats.loc[order_i, 'Jnt'], y, facecolor='white', edgecolor=P.C['ink2'],
                    label='no trade', zorder=3)
    axes[0].scatter(stats.loc[order_i, 'J'], y, color=P.C['blue'], s=20, label='P2P', zorder=3)
    axes[0].set_title('Mean daily cost'); axes[0].set_xlabel('EUR/day'); axes[0].legend(fontsize=8)
    for pos, i in enumerate(order_i):
        g = sub.loc[sub.i == i, 'gain']
        c = P.COLOR['gain'] if g.mean() >= 0 else P.COLOR['loss']
        axes[1].boxplot(g, positions=[pos], vert=False, widths=.55, patch_artist=True,
                        showfliers=False, boxprops=dict(facecolor=c, alpha=.3, edgecolor=c),
                        medianprops=dict(color=c))
        axes[1].scatter(g.mean(), pos, marker='D', s=16, color=c, zorder=4)
    axes[1].axvline(0, color=P.C['ink'], ls='--', lw=.8)
    axes[1].set_title('Gain distribution (36 days)'); axes[1].set_xlabel('EUR/day')
    axes[2].barh(y, 100 * stats.loc[order_i, 'lose'], color=P.COLOR['loss'], alpha=.8)
    axes[2].set_xlim(0, 100); axes[2].set_title('Days losing [%]')
    axes[0].set_yticks(y, [f'P{i + 1} {lab[i]}' for i in order_i], fontsize=8)
    fig.suptitle(f'{NETWORK}, N = {NN}, base case', x=.01, ha='left', fontweight='bold')
    fig.tight_layout(); save(fig, f'individual_N{NN}'); plt.show()
'''),
        md('## Grid use'),
        code('''
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
for g in P.GRAPHS:
    s = D[(D.graph == g) & (D.price == 2016)]
    P.iqr_line(axes[0], s, 'N', 'max_loading', P.COLOR['graph'][g], g, 100, sorted(s.N.unique()))
    P.iqr_line(axes[1], s, 'N', 'trade_kwh', P.COLOR['graph'][g], g, 1, sorted(s.N.unique()))
axes[0].set_title('Max line loading [% of rating]'); axes[1].set_title('Traded energy [kWh/day]')
for ax in axes: ax.set_xlabel('prosumers N')
axes[0].legend(fontsize=8)
fig.tight_layout(); save(fig, 'grid_use'); plt.show()
print('congested days:', int(D.congestion.sum()), '| voltage violations:', int(D.voltage_violation.sum()))
'''),
        md('## f-GNE results on this network (if computed)'),
        code('''
F = P.load_fgne()
F = F[(F.network == NETWORK) & (F.a1 == 1)] if len(F) else F
if len(F):
    display(F.groupby(['N', 'res', 'mode', 'point'])[['S', 'min_gain', 'n_losers', 'PoF', 'PoO']]
             .median().round(3))
else:
    print('no f-GNE results yet: strategic_GNE_selection/batch_fgne.py')
'''),
    ]


# ══════════════════════════════════════════════════════════════════════════════
# 05 GNE
# ══════════════════════════════════════════════════════════════════════════════

GNE = [
    md('''
# Fair GNE selection: price of fairness and price of optimality

Points (all verified GNEs; Hall, Nax & Bolognani 2026, Table 1, with Lemma 1):

| point | selection over $\\mathcal K$ | comparability |
|---|---|---|
| SW = v-GNE | $\\min \\sum_i J_i$ | CUC |
| MM (Hall) | $\\min \\max_i a_i J_i$ (raw costs) | CFC |
| MMloss | $\\max \\min_i$ gain$_i$ (losses vs $\\bar x$) | CFC on gains |
| NBS | $\\max \\sum_i \\log$ gain$_i$ | CNC (scale invariant) |

$\\mathrm{PoF}(x) = 1 - S(x)/S(x^{SW})$ (Bertsimas et al. 2011, on gains).
$\\mathrm{PoO}_F = 1 - \\max(F(x^{SW}),0)/F(x^F)$ with $F$ the point's own criterion
(NBS: geometric-mean gain, 0 if anyone loses; MMloss: min gain); PoO = 1 means $x^{SW}$
leaves someone below no trade. For Hall's MM, PoO is the relative reduction of the highest cost.
`fair_gain` $= F(x^F) - F(x^{SW})$ in EUR is the unclipped version (legacy, kept for comparison).

**Evaluation framework** (`panel.prices`, `panel.fairness_measures`). Utilities
$u_i = J_i(\bar x) - J_i(x)$, unit $s = \mathrm{SYSTEM}/N$ with $\mathrm{SYSTEM} = \sum_i u_i(x^v)$
(the v-GNE). One efficiency measure, three fairness dimensions:

| | measure | price |
|---|---|---|
| efficiency | $\sum_i u_i$ | $\mathrm{POF} = (\mathrm{SYSTEM} - \mathrm{FAIR})/\mathrm{SYSTEM}$ (Bertsimas et al. 2011, Sec. 2.2) |
| participation | $F_{IR}(u) = \frac1N \sum_i \mathbf 1\{u_i \ge 0\}$ | $\mathrm{PoO}_{IR} = F_{IR}(u^f) - F_{IR}(u^v)$ |
| equity | $\sigma(u)$ (population std) | $\mathrm{PoO}_{EQ} = (\sigma(u^v) - \sigma(u^f))/s$ |
| protection | $Q_{25}(u)$ = mean of the lowest $N/4$ | $\mathrm{PoO}_{25} = (Q_{25}(u^f) - Q_{25}(u^v))/s$ |

Positive PoO = fairness given up by choosing the v-GNE. Reported only when SYSTEM > 0.05 EUR.
`NT` (no trading, all $u_i = 0$) is added to every run as a sanity comparison: it is perfectly
equal and individually rational, but has POF = 1 and protects the bottom quarter only up to 0.

Sources: `run_fgne.py` (full, trial day) → `fgne/`; `batch_fgne.py` (lean: SW, MMloss, NBS)
→ `fgne_lean/`. Both use a 24 h horizon without lookahead (batch: 48 h, evaluated 24 h).
'''),
    code(SETUP),
    code('''
F = P.load_fgne()
SAVE = False                     # True: export PNGs to analysis/figures/
def save(fig, name): P.save(fig, name, SAVE, 'gne')
print(len(F), 'points from', F.path.nunique(), 'runs')
display(F.groupby(['structure', 'date', 'res', 'mode']).size().rename('points').to_frame())
'''),
    md('## 1 · Trial day: all points, both resolutions'),
    code('''
TRIAL = F[(F['mode'] == 'full') & (F.network == 'ieee33') & (F.graph == 'cyclic')]
tab = TRIAL[TRIAL.a1 == 1].pivot_table(index=['N', 'res'], columns='point',
                                       values=['S', 'min_gain', 'PoF', 'PoO'])
display(tab.round(3))
cert = TRIAL[TRIAL.a1 == 1].pivot_table(index=['N', 'res'], columns='point',
                                        values=['br_gap', 'mm_gap', 'nbs_gap'], aggfunc='max')
print('certificates: best-response gap (GNE check) and optimality gaps of the selection [EUR]')
display(cert.style.format('{:.1e}'))
'''),
    code('''
# PoF and worst-off gain vs N (trial day, a1 = 1)
RES = '0p5h'
T1 = TRIAL[(TRIAL.a1 == 1) & (TRIAL.res == RES)]
ptc = {'SW': P.C['red'], 'MMloss': P.C['green'], 'NBS': P.C['violet'], 'MM': P.C['grey']}
fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
for pt in ['SW', 'NBS', 'MMloss']:
    s = T1[T1.point == pt].sort_values('N')
    x = np.arange(len(s))
    axes[0].plot(x, s.S, 'o-', color=ptc[pt], label=pt)
    axes[1].plot(x, s.min_gain, 'o-', color=ptc[pt])
    if pt != 'SW':
        axes[2].plot(x, 100 * s.PoF, 'o-', color=ptc[pt], label=pt)
for ax, t in zip(axes, ['Total gain S [EUR/day]', 'Worst-off gain [EUR/day]', 'Price of fairness [%]']):
    ax.set_title(t); ax.set_xticks(x, s.N); ax.set_xlabel('prosumers N')
axes[1].axhline(0, color=P.C['ink2'], lw=.8)
axes[0].legend(fontsize=8)
fig.suptitle(f'ieee33 cyclic, {T1.date.iloc[0]}, {RES}', x=.01, ha='left', fontweight='bold')
fig.tight_layout(); save(fig, 'trial_pof_vs_N'); plt.show()
'''),
    code('''
# what each selection gives each prosumer (one N)
NN = 16
s = TRIAL[(TRIAL.a1 == 1) & (TRIAL.res == RES) & (TRIAL.N == NN)].set_index('point')
order = np.argsort(s.loc['SW', 'gains'])
fig, ax = plt.subplots(figsize=(10, 3.8))
for k, pt in enumerate(['SW', 'NBS', 'MMloss']):
    ax.bar(np.arange(NN) + (k - 1) * .27, s.loc[pt, 'gains'][order], .27, color=ptc[pt], label=pt)
ax.axhline(0, color=P.C['ink2'], lw=.8)
ax.set_xticks(range(NN), [f'P{i + 1}' for i in order], fontsize=8)
ax.set_ylabel('gain vs no trade [EUR/day]'); ax.legend(fontsize=8)
ax.set_title(f'Individual gains by selected GNE (N = {NN}, sorted by SW gain)')
fig.tight_layout(); save(fig, f'trial_individual_N{NN}'); plt.show()
'''),
    md('''
## 2 · Hall's raw-cost minimax and the comparability experiment
Hall's MM minimises the highest raw cost; with heterogeneous prosumers (an office with
~48 EUR/day next to households) it protects the largest consumer at everyone else's expense.
Scaling P1's cost by $a_1 = 3$: SW (= v-GNE) and MM move, NBS does not (CNC invariance, Prop. 1).
'''),
    code('''
s = TRIAL[TRIAL.res == RES]
tab = s.pivot_table(index=['N', 'point'], columns='a1', values=['S', 'min_gain'])
display(tab.round(3))
inv = []
for (n, pt), g in s.groupby(['N', 'point']):
    if g.a1.nunique() == 2:
        a, b = g.sort_values('a1').gains.tolist()
        inv.append(dict(N=n, point=pt, max_abs_change_in_gains=float(np.abs(a - b).max())))
display(pd.DataFrame(inv).pivot(index='N', columns='point', values='max_abs_change_in_gains')
        .style.format('{:.2e}'))
'''),
    code('''
# Hall Fig. 3 analogue for one trial case (needs the full run: frontier + samples)
from plot_fgne import plot
path = TRIAL[(TRIAL.N == 4) & (TRIAL.res == RES)].path.iloc[0]
fig = plot(path, keep_open=True); plt.show()   # plot_fgne also writes fig3_scaling.png/pdf next to result.json
'''),
    md('''
## 3 · Size of the GNE set
Sampled GNEs (resource-directed hit-and-run over trade schedules) on the trial day. Because
no prosumer can leave a trade unilaterally, many GNEs are far worse than not trading at all.
'''),
    code('''
g = TRIAL[(TRIAL.a1 == 1) & (TRIAL.point == 'SW')][['N', 'res', 'S', 'samples_min_S',
                                                     'samples_max_S', 'samples_GNE']]
display(g.sort_values(['res', 'N']).round(2))
'''),
    md('''
## 4 · Monthly panel (batch_fgne.py, plan `monthly_all`)
Middle analysis day of every month × all 84 structures, 1 h resolution, points SW (= v-GNE),
MMloss and NBS. Cells run on whatever has finished; rerun them as the batch progresses.
'''),
    code('''
L = F[(F['mode'] == 'lean') & (F.a1 == 1)].copy()
if L.empty:
    raise SystemExit('no lean results yet: cd strategic_GNE_selection && '
                     'python batch_fgne.py --plan monthly_all')
runs = L.drop_duplicates('path')
print(f"{len(runs)} days done of 1008; all points verified GNEs: {bool(L[L.point != 'NT'].is_GNE.all())}; "
      f"max best-response gap {L.br_gap.max():.1e} EUR")
display(runs.pivot_table(index=['network', 'N'], columns=['graph', 'price'], values='date',
                         aggfunc='count').fillna(0).astype(int))
'''),
    code('''
# headline: what fairness costs (PoF) and what it buys (losers lifted to >= 0), base case
LB = P.select(L, graph='cyclic', price=2016)
t = LB.pivot_table(index=['network', 'N'], columns='point',
                   values=['S', 'min_gain', 'PoF', 'L'], aggfunc='median')
display(t.round(3))
'''),
    code('''
# 4a  economic gap at each selected GNE: SW leaves losers, NBS / MMloss remove them at cost PoF
POINTS = ['SW', 'NBS', 'MMloss']
NS = sorted(LB.N.unique())
fig, axes = plt.subplots(1, len(NS), figsize=(3.3 * len(NS), 3.6), sharey=False)
for ax, n in zip(np.atleast_1d(axes), NS):
    P.gap_bars(ax, LB[LB.N == n], 'point', POINTS, 'mean')
    ax.set_title(f'N = {n}')
np.atleast_1d(axes)[0].legend(fontsize=8, loc='upper left')
fig.suptitle('Economic gap by selected GNE (base case, monthly days, all networks)', x=.01,
             ha='left', fontweight='bold')
fig.tight_layout(); save(fig, 'monthly_gap_by_point'); plt.show()
'''),
    code('''
# 4b  price of fairness vs N per network (base case)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
for ax, pt in zip(axes, ['NBS', 'MMloss']):
    for net in P.NETWORKS:
        s = LB[(LB.point == pt) & (LB.network == net)]
        if len(s):
            P.iqr_line(ax, s, 'N', 'PoF', P.COLOR['network'][net], net, 100, NS)
    ax.set_title(f'Price of fairness, {pt} [% of S_SW]'); ax.set_xlabel('prosumers N')
    ax.axhline(0, color=P.C['ink2'], lw=.8)
axes[0].legend(fontsize=8)
fig.tight_layout(); save(fig, 'monthly_pof_vs_N'); plt.show()
'''),
    code('''
# 4c  efficiency given up vs losses removed: PoF * S_SW against the SW losses L_SW [EUR/day]
fig, ax = plt.subplots(figsize=(6, 4.6))
for pt, mk in [('NBS', 'o'), ('MMloss', '^')]:
    s = L[L.point == pt]
    ax.scatter(s.L_sw, s.S_sw - s.S, s=12, alpha=.5, marker=mk, color=ptc[pt], label=pt)
m = float(L.L_sw.max()) if len(L) else 1
ax.plot([0, m], [0, m], color=P.C['ink2'], lw=.8, ls='--', label='efficiency lost = losses removed')
ax.set_xlabel('losses of losers at SW, L_SW [EUR/day]')
ax.set_ylabel('efficiency given up, S_SW − S [EUR/day]')
ax.set_title('Is fairness cheaper than compensation?'); ax.legend(fontsize=8)
fig.tight_layout(); save(fig, 'monthly_cost_vs_losses'); plt.show()
'''),
    code('''
# 4d  PoF by season, trading graph and price year (pooled networks; paired factors not enforced)
fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
for pt in ['NBS', 'MMloss']:
    s = L[L.point == pt]
    P.iqr_line(axes[0], P.select(s, graph='cyclic', price=2016), 'season', 'PoF', ptc[pt], pt, 100,
               [x for x in P.SEASONS if x in set(s.season)])
    P.iqr_line(axes[1], P.select(s, price=2016, N=[8, 16, 32]), 'graph', 'PoF', ptc[pt], pt, 100,
               [g for g in P.GRAPHS if g in set(s.graph)])
    P.iqr_line(axes[2], P.select(s, graph='cyclic'), 'price', 'PoF', ptc[pt], pt, 100,
               [y for y in P.PRICE_YEARS if y in set(s.price)])
for ax, t in zip(axes, ['by season (base case)', 'by trading graph (N ≥ 8, 2016)',
                        'by price year (cyclic)']):
    ax.set_title(f'PoF [%] {t}', fontsize=10); ax.axhline(0, color=P.C['ink2'], lw=.8)
axes[0].legend(fontsize=8)
fig.tight_layout(); save(fig, 'monthly_pof_factors'); plt.show()
'''),
    code('''
# 4e  evaluation framework: POF and the three PoO against the v-GNE, NT = no-trading comparison
fw = L[L.point != 'SW'].groupby(['point', 'N'])[['POF', 'PoO_IR', 'PoO_EQ', 'PoO_25']].median()
display(fw.unstack('point').round(3))
lv = L.groupby('point')[['F_IR', 'sigma_u', 'Q25', 's']].median()
print('levels (median; sigma_u and Q25 in EUR, s = SYSTEM/N of the run)')
display(lv.round(3))
'''),
    code('''
# 4e'  legacy ratio PoO: how often SW (= v-GNE) already is fair
po = L[~L.point.isin(['SW', 'NT'])].groupby(['point', 'N']).agg(
    SW_has_loser=('PoO', lambda x: (x >= 1 - 1e-9).mean()),
    median_PoO=('PoO', 'median'), median_fair_gain=('fair_gain', 'median'))
display(po.style.format({'SW_has_loser': '{:.0%}', 'median_PoO': '{:.2f}',
                         'median_fair_gain': '{:.3f}'}))
'''),
    code('''
# 4f  certificates: GNE check and selection optimality (MMloss gap grows with N, see STATUS.md)
display(L.groupby(['point', 'N']).agg(max_br_gap=('br_gap', 'max'), max_mm_gap=('mm_gap', 'max'),
                                      median_mm_gap=('mm_gap', 'median'),
                                      max_nbs_gap=('nbs_gap', 'max'), median_s=('seconds', 'median'))
         .style.format('{:.1e}', subset=['max_br_gap', 'max_mm_gap', 'median_mm_gap', 'max_nbs_gap'])
         .format('{:.0f}', subset=['median_s']))
'''),
    code('''
# 4g  consistency: lean SW (24 h horizon, 1 h) vs batch v-GNE (48 h horizon, 30 min), same days
sw = L[L.point == 'SW'][['structure', 'date', 'N', 'S']].assign(date=lambda x: pd.to_datetime(x.date))
cmp = sw.merge(day[['structure', 'date', 'S']], on=['structure', 'date'], suffixes=('_lean', '_batch'))
cmp['rel_diff'] = (cmp.S_lean - cmp.S_batch) / cmp.S_batch.abs()
display(cmp.groupby('N')[['S_lean', 'S_batch', 'rel_diff']].median().round(3))
'''),
]


def write(name, cells, execute, kernel):
    nb = nbf.v4.new_notebook()
    nb['cells'] = cells
    nb['metadata'] = {'kernelspec': {'name': 'python3', 'display_name': 'Python 3',
                                     'language': 'python'}}
    path = HERE / name
    if execute:
        from nbclient import NotebookClient
        client = NotebookClient(nb, timeout=None, kernel_name=kernel,
                                resources={'metadata': {'path': str(HERE)}})
        try:
            client.execute()
        finally:
            nb['metadata']['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3',
                                            'language': 'python'}
            nbf.write(nb, path)
    else:
        nbf.write(nb, path)
    print('wrote', path.name)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--execute', action='store_true')
    ap.add_argument('--kernel', default='python3')
    ap.add_argument('--only', nargs='*', default=None)
    a = ap.parse_args()
    books = {'00_overview_vGNE.ipynb': overview_nb('vGNE'),
             '00_overview_fGNE.ipynb': overview_nb('fGNE'), '05_gne.ipynb': GNE}
    for k, net in enumerate(['ieee33', 'lv3', 'lv5', 'lv6'], 1):
        books[f'0{k}_network_{net}.ipynb'] = network_nb(net)
    for name, cells in books.items():
        if a.only is None or any(o in name for o in a.only):
            write(name, cells, a.execute, a.kernel)
