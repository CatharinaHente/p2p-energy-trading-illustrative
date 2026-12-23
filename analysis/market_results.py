"""Tables from the current campaign (structures_v2/**/market.json, run_day.py).

    python analysis/market_results.py                 -> market_results.csv (48 h) + tables
    python analysis/market_results.py --horizon 24   -> market_results_24h.csv + tables

48 h (default): PoF, PoE, participation, equity, protection. This is the cost the rules optimise; only
here SW_IR has min u >= 0 and LMM is the best Q25 by construction.
24 h: daily economic outcome of the first day, incl. the value of energy left in BESS and EV.

One row per structure x day x rule. Absolute values are stored, so every ratio can be redefined here
without new runs. Gains u_i = J_i(no trade) - J_i, EUR per horizon; s = S(v-GNE) / N.
    F_IR    share with u_i >= 0          sigma  std of u        Q25  mean of the lowest N/4
    POF     1 - S / S(v-GNE)
    PoE_Q25 (Q25* - Q25(v-GNE)) / Q25*   Q25* = LMM (N = 4: MM), the best value over all GNEs
    KS_min  min u_i / ideal gain of i (KS maximises it)
    S_econ  S without the p_cost and q_cost terms (compare markets with this one)
Ratios only for days with S(v-GNE) > 0.05 EUR.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TOL = 1e-6


def load(root=ROOT / 'structures_v2', horizon=48):
    rows, sfx = [], '_24h' if horizon == 24 else ''
    gk = 'gains' + sfx
    for f in sorted(Path(root).glob('*/results/*/market.json')):
        R = json.loads(f.read_text(encoding='utf8'))
        n, k = R['N'], max(1, R['N'] // 4)
        P = {p['name']: p for p in R['points']}
        if gk not in P.get('SW', {}):
            continue
        Sv = sum(P['SW'][gk])
        ref = P.get('LMM', P.get('MM', {}))
        qstar = np.sort(ref[gk])[:k].mean() if gk in ref else np.nan
        for name, p in P.items():
            base = dict(structure=R['structure'], network=R['network'], N=n, market=R['market'], price=R['price'],
                        date=R['date'], month=int(R['date'][5:7]), rule=name, feeder=R['feeder_mode'])
            if gk not in p:
                rows.append(dict(base, ok=False)); continue
            u = np.sort(p[gk])
            reg = sum(sum(R['no_trade_parts' + sfx][k]) - sum(p['cost_parts' + sfx][k]) for k in ('regularisation', 'reactive'))
            q = u[:k].mean()
            big = Sv > 0.05
            fee = R['feeder'][name]
            rows.append(dict(
                base, S=u.sum(), S_econ=u.sum() - reg, S_v=Sv, min_u=u[0], F_IR=(u >= -TOL).mean(), sigma=u.std(),
                Q25=q, Q25_star=qstar, POF=1 - u.sum() / Sv if big else np.nan,
                sigma_rel=u.std() * n / Sv if big else np.nan, Q25_rel=q * n / Sv if big else np.nan,
                KS_min=(np.array(p[gk]) / np.maximum(R['ideal']['gains'], R['ideal']['floor'])).min()
                if 'ideal' in R and horizon == 48 else np.nan,
                PoE_Q25=(qstar - q) / qstar if big and qstar > 1e-3 else np.nan,
                max_loading=fee['max_loading'], v_min=fee['v_min'], v_max=fee['v_max'],
                n_multipliers=len(p['feeder_multipliers']), gap=p['certified_gap'], trade_share=p['max_trade_share'],
                ok=bool(p['verification']['is_GNE'] and p['certified_gap'] < 1e-4), seconds=p['seconds']))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    pd.set_option('display.width', 200)
    ap = argparse.ArgumentParser()
    ap.add_argument('--horizon', type=int, choices=[24, 48], default=48)
    ap.add_argument('--root', default=str(ROOT / 'structures_v2'))
    a = ap.parse_args()
    D = load(a.root, a.horizon)
    D.to_csv(HERE / f"market_results{'_24h' if a.horizon == 24 else ''}.csv", index=False)
    print(f"{D.groupby(['structure', 'date']).ngroups} structure-days, {len(D)} points, "
          f"{(~D.ok).sum()} not certified, max gap {D.gap.replace(np.inf, np.nan).max():.1e}")
    print(D[~D.ok][['structure', 'date', 'rule', 'gap']].to_string(index=False) if (~D.ok).any() else '')
    print('feeder:', D.drop_duplicates(['structure', 'date']).groupby(['network', 'feeder']).size().to_dict(),
          '| max trade / limit', round(D.trade_share.max(), 3))
    print('\nv-GNE (mean; PoE median)')
    V = D[D.rule == 'SW']
    print(V.groupby(['market', 'N']).agg(days=('S', 'size'), S=('S', 'mean'), S_econ=('S_econ', 'mean'), F_IR=('F_IR', 'mean'),
          sigma=('sigma', 'mean'), Q25=('Q25', 'mean'), PoE_Q25=('PoE_Q25', 'median'),
          max_loading=('max_loading', 'max')).round(3).to_string())
    print('\nPOF, median')
    print(D[D.rule != 'SW'].pivot_table(index=['market', 'N'], columns='rule', values='POF', aggfunc='median').round(4).to_string())
    print('\npool, v-GNE by price year and network (S mean, F_IR mean)')
    print(V[V.market == 'pool'].pivot_table(index=['N', 'price'], columns='network', values=['S', 'F_IR']).round(4).to_string())
