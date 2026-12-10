"""Choose from the computed GNE spectrum vs the exact selection: do they coincide?

    python spectrum_select.py      -> table per (N, rule) + per-day csv (spectrum_select.csv)

For every day with a sampled pool (fgne_grid/result.json, grid_search.py: ring + explore samples,
all verified GNEs), each rule is applied to the pool only:
    SW      max sum u                      MM (MMloss)  max min_i u_i
    SW_IR   max sum u  s.t. u >= 0         NBS          max sum log u_i  (u > 0)
    KS      max min_i u_i / u*_i   (u* floored at 1e-3 EUR, as fgne.solve_ks)
and compared with the exact anchor of the same file (solved directly, not taken from the pool).
Reported: criterion gap (exact - pool, >= 0 if both are right), the distance between the two
gain vectors (max_i |u_i^pool - u_i^exact| in EUR and relative to the mean gain), and the
difference in PoF / PoO (panel.prices) that the choice causes.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from panel import STRUCTURES, prices

HERE = Path(__file__).resolve().parent
EXACT = {'SW': 'SW', 'SW_IR': 'SW_IR', 'MM': 'MMloss', 'NBS': 'NBS', 'KS': 'KS'}


def criterion(rule, U, ustar):
    """Score of each row of U under the rule (higher = better; -inf = not eligible)."""
    if rule == 'SW':
        return U.sum(1)
    if rule == 'SW_IR':
        return np.where(U.min(1) >= -1e-6, U.sum(1), -np.inf)
    if rule == 'MM':
        return U.min(1)
    if rule == 'NBS':
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(U.min(1) > 0, np.log(np.clip(U, 1e-300, None)).sum(1), -np.inf)
    if rule == 'KS':
        return (U / np.maximum(ustar, 1e-3)).min(1)
    raise ValueError(rule)


def run():
    rows = []
    for f in sorted(STRUCTURES.glob('*/results/*/fair_gne/1h/fgne_grid/result.json')):
        R = json.loads(f.read_text())
        U = np.array([p['gains'] for p in R['points'] if not p.get('failed') and p.get('is_GNE', True)])
        ustar = np.array(R['ustar'])
        uv = np.array(R['anchors']['SW']['gains'])
        s = uv.sum() / len(uv)
        for rule, key in EXACT.items():
            ue = np.array(R['anchors'][key]['gains'])
            sc = criterion(rule, U, ustar)
            ok = np.isfinite(sc)
            row = dict(structure=R['structure'], N=R['N'], date=R['date'], rule=rule, pool=len(U),
                       eligible=int(ok.sum()), mean_gain=s)
            ce = criterion(rule, ue[None], ustar)[0]
            row['crit_exact'] = ce
            if ok.any():
                up = U[np.argmax(sc)]
                row['crit_pool'] = sc.max()
                row['dist_EUR'] = np.abs(up - ue).max()
                row['dist_rel'] = row['dist_EUR'] / s if s > 0 else np.nan
                me, mp = prices(uv, ue), prices(uv, up)
                for m in ('POF', 'PoO_IR', 'PoO_EQ', 'PoO_25'):
                    row[f'{m}_exact'], row[f'{m}_pool'] = me[m], mp[m]
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    pd.set_option('display.width', 220)
    D = run()
    D.to_csv(HERE / 'spectrum_select.csv', index=False)
    D['gap'] = D.crit_exact - D.crit_pool
    D['pool_beats_exact'] = D.gap < -1e-6
    D['dPoF_pp'] = 100 * (D.POF_pool - D.POF_exact)
    D['dEQ'] = D.PoO_EQ_pool - D.PoO_EQ_exact
    D['d25'] = D.PoO_25_pool - D.PoO_25_exact
    D['coincide'] = D.dist_rel < 0.05            # every prosumer within 5 % of the mean gain
    ok = D[D.mean_gain > 0.05 / D.N]             # same day filter as fair_metrics (S_v > 0.05 EUR)
    print(f'days with a pool: {D.groupby(["structure", "date"]).ngroups} '
          f'({", ".join(sorted(D.structure.unique()))}); after S_v > 0.05 EUR: '
          f'{ok.groupby(["structure", "date"]).ngroups}')
    t = ok.groupby(['N', 'rule']).agg(
        days=('date', 'size'), eligible_med=('eligible', 'median'),
        coincide_pct=('coincide', lambda x: 100 * x.mean()),
        dist_rel_med=('dist_rel', 'median'), dist_rel_max=('dist_rel', 'max'),
        dist_EUR_med=('dist_EUR', 'median'),
        pool_beats_exact=('pool_beats_exact', 'sum'),
        PoF_exact=('POF_exact', lambda x: 100 * x.median()), PoF_pool=('POF_pool', lambda x: 100 * x.median()),
        dPoF_pp_med=('dPoF_pp', 'median'), dPoF_pp_maxabs=('dPoF_pp', lambda x: x.abs().max()),
        EQ_exact=('PoO_EQ_exact', 'median'), EQ_pool=('PoO_EQ_pool', 'median'),
        Q25_exact=('PoO_25_exact', 'median'), Q25_pool=('PoO_25_pool', 'median'))
    print(t.reindex(['SW', 'SW_IR', 'KS', 'NBS', 'MM'], level='rule').round(3).to_string())
    print('\nper day, relative distance (max_i |u_pool - u_exact| / mean gain):')
    print(ok.pivot_table(index=['N', 'date'], columns='rule', values='dist_rel')
          [['SW', 'SW_IR', 'KS', 'NBS', 'MM']].round(2).to_string())
