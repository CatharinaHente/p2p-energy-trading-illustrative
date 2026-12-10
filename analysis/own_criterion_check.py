"""Does every fairness rule really pick the best candidate under its OWN criterion?

    python own_criterion_check.py   -> own_criterion_check.csv (one row per day x rule) + summary

For every (structure, day) with results, all computed GNEs are candidates:
    lean SW / NBS / MMloss, anchors SW_IR / KS, every threshold-curve point TW_k, and, where a
    pool exists (fgne_grid), every sampled GNE.
Each rule's selected point is scored with the rule's own criterion and compared with the best
other candidate:
    SW      sum u                         MM     min_i u_i
    SW_IR   sum u, only if u >= 0         NBS    sum log u_i, only if u > 0
    KS      min_i u_i / max(u*_i, 1e-3)   TW_k   sum u, only if u_i >= tau_k for all i
A rule "loses" when another candidate scores higher by more than TOL (absolute, in the rule's
own unit: EUR for SW/SW_IR/MM/TW, log-EUR for NBS, ratio for KS). Feasibility tolerance 1e-6 EUR.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from panel import STRUCTURES

HERE = Path(__file__).resolve().parent
TOL = {'SW': 1e-6, 'SW_IR': 1e-6, 'MM': 1e-6, 'NBS': 1e-6, 'KS': 1e-6, 'TW': 1e-6}
FEAS = 1e-6


def score(rule, U, ustar=None, tau=None):
    U = np.atleast_2d(U)
    if rule == 'SW':
        return U.sum(1)
    if rule == 'SW_IR':
        return np.where(U.min(1) >= -FEAS, U.sum(1), -np.inf)
    if rule == 'MM':
        return U.min(1)
    if rule == 'NBS':
        with np.errstate(divide='ignore', invalid='ignore'):
            return np.where(U.min(1) > 0, np.log(np.clip(U, 1e-300, None)).sum(1), -np.inf)
    if rule == 'KS':
        return (U / np.maximum(ustar, 1e-3)).min(1)
    if rule == 'TW':
        return np.where(U.min(1) >= tau - FEAS, U.sum(1), -np.inf)
    raise ValueError(rule)


def candidates(base):
    """{name: gains} of every computed GNE for one day, plus u*, the curve taus and the pool."""
    C, ustar, taus, pool = {}, None, {}, None
    lf = base / 'fgne_lean' / 'result.json'
    if lf.exists():
        for p in json.loads(lf.read_text())['points']:
            if p.get('verification', {}).get('is_GNE', True) and 'gains' in p:
                C[{'MMloss': 'MM'}.get(p['name'], p['name'])] = np.array(p['gains'])
    af = next((base / x / 'result.json' for x in ('fgne_grid', 'fgne_anchors')
               if (base / x / 'result.json').exists()), None)
    if af:
        A = json.loads(af.read_text())
        ustar = np.array(A['ustar'])
        for k in ('SW_IR', 'KS'):
            if A['anchors'].get(k, {}).get('is_GNE'):
                C[k] = np.array(A['anchors'][k]['gains'])
        for c in A.get('curve', []):
            if 'gains' in c and not c.get('failed') and c.get('is_GNE', True):
                C[c['name']] = np.array(c['gains'])
                taus[c['name']] = c['tau']
        if af.parent.name == 'fgne_grid':
            pool = np.array([p['gains'] for p in A['points']
                             if not p.get('failed') and p.get('is_GNE', True)])
    return C, ustar, taus, pool


def check_day(base):
    C, ustar, taus, pool = candidates(base)
    if not C:
        return []
    names = list(C)
    U = np.array([C[k] for k in names])
    rows = []
    rules = [r for r in ('SW', 'SW_IR', 'MM', 'NBS', 'KS') if r in C] + \
            [k for k in C if k.startswith('TW_')]
    for r in rules:
        if r == 'KS' and ustar is None:
            continue
        crit = 'TW' if r.startswith('TW_') else r
        kw = dict(ustar=ustar, tau=taus.get(r))
        own = score(crit, C[r], **kw)[0]
        sc = score(crit, U, **kw)
        others = [(sc[i], names[i]) for i in range(len(names)) if names[i] != r]
        best_o, best_name = max(others) if others else (-np.inf, '')
        pool_best = score(crit, pool, **kw).max() if pool is not None and len(pool) else -np.inf
        margin = max(best_o, pool_best) - own
        rows.append(dict(rule=r, criterion=crit, own=own, best_other=best_o, best_other_name=best_name,
                         pool_best=pool_best, n_candidates=len(names) - 1,
                         n_pool=0 if pool is None else len(pool), margin=margin,
                         own_feasible=bool(np.isfinite(own)),
                         loses=bool(np.isfinite(margin) and margin > TOL[crit]) or not np.isfinite(own),
                         loser_name='pool' if pool_best > best_o and pool_best - own > TOL[crit] else best_name))
    return rows


def run():
    out = []
    for base in sorted(STRUCTURES.glob('*/results/*/fair_gne/1h')):
        if not (base / 'fgne_lean' / 'result.json').exists():
            continue
        s, d = base.parts[-5], base.parts[-3]
        for row in check_day(base):
            out.append(dict(structure=s, date=d, **row))
    return pd.DataFrame(out)


if __name__ == '__main__':
    pd.set_option('display.width', 200)
    D = run()
    D.to_csv(HERE / 'own_criterion_check.csv', index=False)
    D['N'] = D.structure.str.split('_').str[1].astype(int)
    D['rule_g'] = D.rule.where(~D.rule.str.startswith('TW_'), 'TW_k')
    t = D.groupby(['rule_g', 'N']).agg(days=('date', 'size'), loses=('loses', 'sum'),
                                       worst_margin=('margin', 'max'),
                                       with_pool=('n_pool', lambda x: int((x > 0).sum())))
    print(f'{D.groupby(["structure", "date"]).ngroups} days checked, {len(D)} rule selections\n')
    print(t.to_string())
    L = D[D.loses]
    print(f'\n{len(L)} selections lose against another candidate; by who wins:')
    print(L.groupby(['rule_g', 'loser_name']).size().to_string())
    print('\nworst 15:')
    print(L.sort_values('margin', ascending=False).head(15)[
        ['structure', 'date', 'rule', 'own', 'best_other', 'best_other_name', 'pool_best', 'margin']].to_string())
