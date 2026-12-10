"""Result metrics: POF and PoO of every selection rule against the v-GNE, across community size,
network, trading graph and price profile.

Sources per (structure, day):
    fgne_lean/result.json       v-GNE (SW), NBS, MM (MMloss)               all structures
    fgne_anchors / fgne_grid    KS, SW_IR, threshold curve TW_k            N = 4, 8 (grid_search.py)
plus the synthetic no-trade point NT (all gains 0).

Rules: NT, NBS, MM, KS, SW_IR (= TW at tau = 0), TW_half (tau = tau_MM / 2), TW_MM (tau = tau_MM),
tau_MM = worst-off gain under MM. Metrics from panel.prices / panel.fairness_measures:
    POF    = (SYSTEM - FAIR)/SYSTEM              SYSTEM = sum u(v-GNE)
    PoO_IR = F_IR(u^S) - F_IR(u^v)               share of prosumers lifted to >= no trade
    PoO_EQ = (sigma(u^v) - sigma(u^S)) / s       s = SYSTEM / N
    PoO_25 = (Q25(u^S) - Q25(u^v)) / s
Days with SYSTEM <= 0.05 EUR are dropped (ratios meaningless).

    python fair_metrics.py            -> tables (stdout), figures/fair_metrics_*.png, fair_metrics.pkl
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from panel import STRUCTURES, fairness_measures, parse_structure, prices

HERE = Path(__file__).resolve().parent
RULES = ['NT', 'NBS', 'MM', 'KS', 'SW_IR', 'TW_half', 'TW_MM']
LABEL = {'NT': 'no trade', 'NBS': 'NBS', 'MM': 'MM', 'KS': 'KS', 'SW_IR': 'SW w/o losers',
         'TW_half': 'TW, τ = ½τ_MM', 'TW_MM': 'TW, τ = τ_MM'}
METRICS = ['POF', 'PoO_IR', 'PoO_EQ', 'PoO_25']


def _anchor_file(base):
    for d in ('fgne_anchors', 'fgne_grid'):
        f = base / d / 'result.json'
        if f.exists():
            return f
    return None


def load(res='1h'):
    rows = []
    for f in sorted(STRUCTURES.glob(f'*/results/*/fair_gne/{res}/fgne_lean/result.json')):
        L = json.loads(f.read_text())
        meta = parse_structure(L['structure']) or {}
        pts = {p['name']: np.array(p['gains']) for p in L['points']}
        if 'SW' not in pts:
            continue
        uv = pts['SW']
        sel = {'v-GNE': uv, 'NT': np.zeros_like(uv), 'NBS': pts.get('NBS'), 'MM': pts.get('MMloss')}
        af = _anchor_file(f.parent.parent)
        if af is not None:
            A = json.loads(af.read_text())
            sel['KS'] = np.array(A['anchors']['KS']['gains'])
            sel['SW_IR'] = np.array(A['anchors']['SW_IR']['gains'])
            ok = [c for c in A['curve'] if 'gains' in c and not c.get('failed')
                  and abs(c.get('gap', 0)) < 1e-5]
            n = max((int(c['name'].split('_')[1]) for c in A['curve']), default=0)
            byk = {int(c['name'].split('_')[1]): np.array(c['gains']) for c in ok}
            sel['TW_half'] = byk.get(n // 2)
            sel['TW_MM'] = byk.get(n)
        for rule, u in sel.items():
            if u is None:
                continue
            rows.append(dict(**meta, date=L['date'], rule=rule, S=float(u.sum()), min_u=float(u.min()),
                             S_v=float(uv.sum()), **prices(uv, u), **fairness_measures(u)))
    D = pd.DataFrame(rows)
    D['price'] = D['price'].astype(int)
    return D[D['S_v'] > 0.05].reset_index(drop=True)


def paired(D, rules):
    """Only the (structure, day) pairs where every rule in `rules` exists: rules are compared on
    the same days."""
    E = D[D.rule.isin(list(rules) + ['v-GNE'])]
    n = E.groupby(['structure', 'date']).rule.transform('nunique')
    return E[n == len(set(rules) | {'v-GNE'})]


def table(D, by, rules=RULES):
    """Median POF / PoO_EQ / PoO_25, mean PoO_IR (a share: the median jumps between 1/N steps),
    over the days where all `rules` exist."""
    g = paired(D, rules)[lambda x: x.rule != 'v-GNE'].groupby(by + ['rule'])
    t = g[['POF', 'PoO_EQ', 'PoO_25']].median().join(g['PoO_IR'].mean()).join(g.size().rename('days'))
    return t[['POF', 'PoO_IR', 'PoO_EQ', 'PoO_25', 'days']]


def figure(D, factor, out, rules=RULES, base=None):
    """Small multiples: one panel per metric, x = levels of `factor`, one line per rule
    (median, band = interquartile range; PoO_IR: mean). `base` filters the other factors."""
    import matplotlib.pyplot as plt
    INK, MUTE, GRID = '#14213D', '#8A93A6', '#E3E1DA'
    COL = {'NT': ('#8A93A6', 'x'), 'NBS': ('#f47230', 's'), 'MM': ('#00b894', 'D'),
           'KS': ('#f2a600', '^'), 'SW_IR': ('#ee7fac', 'v'), 'TW_half': ('#257de0', 'o'),
           'TW_MM': ('#14213D', 'P')}
    E = paired(D if base is None else D.query(base), rules)
    levels = sorted(E[factor].unique())
    x = np.arange(len(levels))
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.9), sharex=True)
    for ax, m in zip(axs, METRICS):
        for j, r in enumerate(rules):
            R = E[E.rule == r]
            if R.empty:
                continue
            g = R.groupby(factor)[m]
            mid = (g.mean() if m == 'PoO_IR' else g.median()).reindex(levels)
            lo, hi = g.quantile(.25).reindex(levels), g.quantile(.75).reindex(levels)
            dx = (j - (len(rules) - 1) / 2) * 0.05
            c, mk = COL[r]
            ax.plot(x + dx, mid, c=c, marker=mk, ms=6, lw=1.6, mec='white', label=LABEL[r])
            if m != 'PoO_IR':
                ax.vlines(x + dx, lo, hi, color=c, lw=1, alpha=.5)
        ax.set_title({'POF': 'POF (efficiency given up)', 'PoO_IR': 'PoO_IR (participation, mean)',
                      'PoO_EQ': 'PoO_EQ (equity)', 'PoO_25': 'PoO_25 (protection)'}[m],
                     loc='left', fontsize=11, color=INK)
        ax.set_xticks(x, [str(v) for v in levels])
        ax.set_xlabel(factor)
        ax.grid(c=GRID, lw=.6)
        ax.axhline(0, c=MUTE, lw=.8)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axs[0].set_yscale('symlog', linthresh=0.05)
    axs[-1].legend(frameon=False, fontsize=9, loc='upper left', bbox_to_anchor=(1.02, 1))
    n_days = E[E.rule == 'v-GNE'].groupby(factor).size().reindex(levels).tolist()
    fig.suptitle(f'Against the v-GNE, by {factor}' + (f'  ({base})' if base else '') +
                 f'   days per level: {n_days}   lines: median, bars: IQR',
                 x=.01, ha='left', fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    pd.set_option('display.width', 220)
    D = load()
    D.to_pickle(HERE / 'fair_metrics.pkl')
    has = D[D.rule == 'KS'].groupby(['network', 'N', 'graph', 'price']).size()
    print('days with KS/TW anchors:', has.to_dict())
    for by in (['N'], ['network'], ['graph', 'N'], ['price']):
        for rules in (['NT', 'NBS', 'MM'], RULES):
            t = table(D, by, rules)
            if len(t):
                print(f'\n--- by {by}, rules {rules}'); print(t.round(3).unstack('rule').to_string())
    fig = HERE / 'figures'
    figure(D, 'N', fig / 'fair_metrics_N.png', rules=['NT', 'NBS', 'MM'])
    figure(D, 'network', fig / 'fair_metrics_network.png', rules=['NT', 'NBS', 'MM'])
    figure(D, 'price', fig / 'fair_metrics_price.png', rules=['NT', 'NBS', 'MM'])
    small = D[D.N.isin([4, 8])]
    if (small.rule == 'KS').any():
        figure(small, 'N', fig / 'fair_metrics_N_small_all_rules.png')
        figure(small, 'price', fig / 'fair_metrics_price_small_all_rules.png')
        figure(small, 'network', fig / 'fair_metrics_network_small_all_rules.png')
        figure(small[small.N == 8], 'graph', fig / 'fair_metrics_graph_N8_all_rules.png')
