"""Who gains from P2P trading at the v-GNE? Per-prosumer gain against no trade, one structure.

    /opt/anaconda3/envs/p2p/bin/python prosumer_gains.py [network] [N] [graph] [price]
    -> figures/res_prosumer_gains_<network>_N<N>.png      (default: ieee33 8 cyclic 2016)

Redo of the 'individual' figure in the notebooks (build_notebooks.py), labelled for slides.
Gain = no-trade cost - v-GNE cost of that prosumer on that day (EUR/day), 36 batch days.
A day counts as losing when the gain is below -1 ct (panel.TOL = 1e-6 EUR gives nearly the
same shares; see the stdout table).
"""
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

import panel as P
from result_figures import GRID, INK, MUTE, OUT

GAIN, LOSS, BOX = '#2e8b57', '#c0392b', '#9db4cf'
LOSE_AT = -0.01       # EUR/day


def main(network='ieee33', n=8, graph='cyclic', price=2016):
    _, pros = P.load_panel()
    q = P.select(pros, network=network, N=n, graph=graph, price=price)
    nd = q.date.nunique()
    st = q.groupby('i').agg(name=('name', 'first'), dev=('devices', 'first'), mean=('gain', 'mean'),
                            Jnt=('J_nt', 'mean'), lose=('gain', lambda g: (g < LOSE_AT).sum()),
                            lose_tol=('gain', lambda g: (g < -P.TOL).sum()))
    st = st.sort_values('mean')                     # best-off at the top
    y = np.arange(len(st))

    fig, a = plt.subplots(figsize=(11, 1.2 + .6 * n))
    lo = min(q.gain.min(), -.2) * 1.1
    hi = q.gain.max() * 1.05
    xm = hi * 1.1                                   # column for the losing shares
    a.axvspan(lo, 0, color=LOSS, alpha=.06, lw=0)
    a.text(lo * .97, len(st) - .4, 'worse off', color=LOSS, fontsize=10.5, va='top')
    a.text(.03 * hi, len(st) - .4, 'better off', color=GAIN, fontsize=10.5, va='top')
    a.axvline(0, c=INK, lw=1)
    for k, i in enumerate(st.index):
        g = q.loc[q.i == i, 'gain']
        q1, med, q3 = g.quantile([.25, .5, .75])
        a.plot([g.min(), g.max()], [k, k], c='#7a7a7a', lw=1.2, zorder=2)
        for e in (g.min(), g.max()):
            a.plot([e, e], [k - .13, k + .13], c='#7a7a7a', lw=1.2, zorder=2)
        a.add_patch(Rectangle((q1, k - .27), q3 - q1, .54, fc=BOX, ec='#5d7ea6', lw=1, zorder=3))
        a.plot([med, med], [k - .27, k + .27], c='#23415f', lw=2.2, zorder=4)
        m = st.loc[i, 'mean']
        a.plot(m, k, 'D', ms=8, c=GAIN if m >= 0 else LOSS, mec='white', mew=1, zorder=5)
        sh = 100 * st.loc[i, 'lose'] / nd
        a.text(xm, k, f'{sh:.0f} %', va='center', ha='right', fontsize=11.5, clip_on=False,
               color=LOSS if sh else GAIN, fontweight='bold')
    a.text(xm, 1.02, 'days worse off', ha='right', va='bottom', fontsize=10, color=MUTE, clip_on=False,
           transform=a.get_xaxis_transform())
    a.set_xlim(lo, hi)
    a.set_ylim(-.7, len(st) + .4)
    a.set_xlabel('Daily gain from trading vs no trade (€)')
    a.set_yticks(y, [f'P{i + 1}  {st.loc[i, "name"]}  ({st.loc[i, "dev"]})' for i in st.index], fontsize=11)
    a.tick_params(axis='y', length=0)
    a.grid(axis='y', visible=False)
    a.grid(axis='x', c=GRID)
    for sp in ('top', 'right'):
        a.spines[sp].set_visible(False)
    a.text(0, 1.02, '◆ mean    ┃ median    ├─┤ range    ▭ middle 50 %', transform=a.transAxes,
           fontsize=10, color=MUTE, va='bottom')
    net = {'ieee33': 'IEEE 33'}.get(network, network)
    a.text(0, 1.17, 'Who gains from P2P trading at the v-GNE?', transform=a.transAxes, fontsize=14,
           fontweight='bold', color=INK, va='bottom')
    a.text(0, 1.1, f'{net} · N = {n} · {graph}', transform=a.transAxes, fontsize=11, color=MUTE,
           va='bottom')
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    out = OUT / f'res_prosumer_gains_{network}_N{n}.png'
    fig.savefig(out, dpi=200, bbox_inches='tight', facecolor='white')
    print('saved', out)
    print(st.assign(mean=st['mean'].round(3), Jnt=st.Jnt.round(2)).iloc[::-1].to_string())


if __name__ == '__main__':
    a = sys.argv[1:]
    main(*(a[:1] or ['ieee33']), *([int(a[1])] if len(a) > 1 else []), *a[2:3],
         *([int(a[3])] if len(a) > 3 else []))
