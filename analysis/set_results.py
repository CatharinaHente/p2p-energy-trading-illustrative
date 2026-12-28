"""Sensitivity to community composition and ring order (run_sets.py) against the main campaign, N = 8, ieee33.

    python analysis/set_results.py      -> set_results.csv (per point), set_summary.csv (per label) + tables

set01-20 vs ieee33_8_pool, ord01-10 vs ieee33_8_cyclic; same 12 days (14th) x 3 prices, 48 h.
Definitions: market_results.py. Medians over the days of one label; then spread over the labels.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / 'strategic_GNE_selection'), str(ROOT)]
from market_results import load                                             # noqa: E402
from run_sets import ORDERS, OUT, SETS, drawn_population                    # noqa: E402

RULES = ['SW_IR', 'KS', 'MM', 'NBS', 'LMM']


def collect():
    parts = [load(ROOT / OUT / x).assign(label=x, group='set' if x in SETS else 'ord') for x in SETS + ORDERS]
    D = pd.concat(parts, ignore_index=True)
    M = pd.read_csv(HERE / 'market_results.csv')
    M = M[(M.network == 'ieee33') & (M.N == 8) & M.date.isin(D.date.unique())]
    ref = [M[M.market == m].assign(label='ref', group=g) for m, g in (('pool', 'set'), ('cyclic', 'ord'))]
    return pd.concat([D, *ref], ignore_index=True)


def summary(D):
    k = ['group', 'label']
    V = D[D.rule == 'SW'].groupby(k)
    T = pd.DataFrame({'days': V.size(), 'S': V.S.mean(), 'F_IR': V.F_IR.mean(), 'days_all_gain': V.min_u.apply(lambda u: (u >= -1e-6).mean()),
                      'PoE_Q25': V.PoE_Q25.median(), 'sigma_rel': V.sigma_rel.median()})
    P = D[D.rule.isin(RULES)].pivot_table(index=k, columns='rule', values='POF', aggfunc='median')[RULES]
    return T.join(P.add_prefix('POF_'))


if __name__ == '__main__':
    pd.set_option('display.width', 220, 'display.max_columns', 30)
    D = collect()
    D.to_csv(HERE / 'set_results.csv', index=False)
    T = summary(D)
    T.to_csv(HERE / 'set_summary.csv')
    N = D[D.label != 'ref']
    print(f"{N.groupby(['label', 'structure', 'date']).ngroups} days, {len(N)} points, {(~N.ok.astype(bool)).sum()} not certified, "
          f"max loading {N.max_loading.max():.3f}, feeder {N.feeder.unique()}, ref days {T.xs('ref', level=1).days.tolist()}")
    print(N[~N.ok.astype(bool)][['label', 'price', 'date', 'rule', 'S_v']].to_string(index=False))
    print(T.round(4).to_string())
    for g in ('set', 'ord'):
        X = T.loc[g].drop('ref'); r = T.loc[(g, 'ref')]
        print(f'\n{g}: spread over labels, reference and its rank (1 = lowest)')
        print(pd.DataFrame({'min': X.min(), 'q25': X.quantile(.25), 'median': X.median(), 'q75': X.quantile(.75), 'max': X.max(), 'ref': r,
                            'rank_ref': (X < r).sum() + 1}).drop('days').round(4).to_string())
        print('order of rules by median PoF:', X[[f'POF_{q}' for q in RULES]].apply(lambda z: ' < '.join(c[4:] for c in z.sort_values().index), axis=1).value_counts().to_dict())
    # ring against pool for the same 8 prosumers, day by day
    v = D[D.rule == 'SW']
    key = ['price', 'date']
    pool = v[(v.group == 'set') & (v.label == 'ref')].set_index(key).S
    ring = v[v.group == 'ord'].set_index(key)
    print('\nring S / pool S, sum over 36 days:', (ring.groupby('label').S.sum() / pool.sum()).round(4).to_dict())
    # what drives the spread between groups
    C = pd.DataFrame({x: dict(PV=sum(p['pv_capacity_kwp'] for p in P), BESS=sum(p['bess_kwh'] for p in P), HP=sum(p['has_hp'] for p in P),
                              EV=sum(bool(p['ev_profile']) for p in P)) for x in SETS for P in [drawn_population(x)]}).T
    print('\nSpearman, 20 groups:')
    A = C.join(T.loc['set'])
    print(A.rank().corr().loc[list(C), ['S', 'F_IR', 'PoE_Q25', 'sigma_rel', *(f'POF_{q}' for q in RULES)]].round(2).to_string())
    print('\nS mean and median PoF (MM) by price: groups min / median / max | ref')
    for g in ('set', 'ord'):
        for p in (2016, 2020, 2024):
            d = D[(D.group == g) & (D.price == p)]
            s, m = d[d.rule == 'SW'].groupby('label').S.mean(), d[d.rule == 'MM'].groupby('label').POF.median()
            print(g, p, *(f"{z.drop('ref').min():.3f} / {z.drop('ref').median():.3f} / {z.drop('ref').max():.3f} | {z['ref']:.3f}   " for z in (s, m)))
