"""Select a GNE by each evaluation metric of panel.day_metrics, from the pool of verified GNEs of
one day: SW, MMloss, NBS (lean run) + the weight-sweep points (explore_weights.py).

The pool holds efficient (Pareto) GNEs only. For metrics that are monotone in the costs
(S, TW, min_gain, geo_gain, d_min, d_mean, L) the optimum over all GNEs is efficient, so the
pool contains a near-optimal choice; for the others (JI_J, Var_J, top_share, loss_ratio) the
selection is "best among efficient GNEs" (no levelling down).

    python explore_select.py ieee33_4_cyclic [--ir]
"""
import json
import sys

import numpy as np
import pandas as pd

import explore_plot as E
import panel as P

# metric -> +1 maximise, -1 minimise
SENSE = dict(TW=1, S=1, min_gain=1, geo_gain=1, d_min=1, d_mean=1, n_winners=1, JI_J=1,
             L=-1, n_losers=-1, Var_J=-1, top_share=-1, loss_ratio=-1)


def pool(R):
    Jbar = np.array(R['Jbar'])
    out = [('SW', np.array(R['SW']['gains']))]
    out += [(k, np.array(v['gains'])) for k, v in R['fair'].items()]
    out += [(p['family'].split('_')[0], np.array(p['gains'])) for p in R['points']]
    rows = []
    for src, g in out:
        m = P.day_metrics(Jbar - g, Jbar)
        m['loss_ratio'] = m['L'] / m['B'] if m['B'] > P.TOL else np.nan
        rows.append(dict(source=src, **m))
    return pd.DataFrame(rows)


def select(runs, ir_only=False):
    rows = []
    for R in runs:
        D = pool(R)
        if ir_only:
            D = D[D.IR]
        for met, s in SENSE.items():
            d = D.dropna(subset=[met])
            if not len(d):
                continue
            # best value, ties broken by total gain
            best = d.sort_values([met, 'S'], ascending=[s < 0, False]).iloc[0]
            sw = D[D.source == 'SW'].iloc[0] if (D.source == 'SW').any() else None
            rows.append(dict(date=R['date'], metric=met, source=best.source, value=best[met],
                             S=best.S, S_SW=float(np.sum(R['SW']['gains'])), min_gain=best.min_gain,
                             n_losers=best.n_losers, IR=best.IR, pool=len(D)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    st = sys.argv[1] if len(sys.argv) > 1 else 'ieee33_4_cyclic'
    ir = '--ir' in sys.argv
    T = select(E.load(st), ir_only=ir)
    T['PoF'] = 1 - T.S / T.S_SW
    with pd.option_context('display.width', 220, 'display.max_columns', 30):
        print(f'{st}: which GNE each metric selects ({"IR pool only" if ir else "full pool"})')
        print(pd.crosstab(T.metric, T.source).reindex(list(SENSE)).fillna(0).astype(int))
        print()
        print(T.groupby('metric').agg(PoF_median=('PoF', 'median'), min_gain_median=('min_gain', 'median'),
                                      losers_mean=('n_losers', 'mean'), IR_share=('IR', 'mean'))
              .reindex(list(SENSE)).round(3))
