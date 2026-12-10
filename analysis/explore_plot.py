"""Plots of the weight-sweep exploration (strategic_GNE_selection/explore_weights.py).

    python explore_plot.py ieee33_4_cyclic        # -> figures/explore_<structure>_*.png
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import panel as P

FAM_COLOR = {'grid': '#c8c8c8', 'cloud_NBS': P.C['aqua'], 'anti_NBS': P.C['orange'],
             'cloud_MMloss': P.C['blue'], 'anti_MMloss': P.C['yellow']}
PT = {'SW': ('*', 'k', 160), 'NBS': ('D', P.C['aqua'], 60), 'MMloss': ('s', P.C['blue'], 60)}


def load(structure, res='1h'):
    """Points that failed the GNE check are dropped (only at weight ratios >= 3e7, where the
    small-weight costs fall below the solver tolerance)."""
    files = sorted(P.STRUCTURES.glob(f'{structure}/results/*/fair_gne/{res}/fgne_explore/result.json'))
    runs = [json.loads(f.read_text()) for f in files]
    for R in runs:
        R['dropped'] = sum(p.get('is_GNE') is False for p in R['points'])
        R['points'] = [p for p in R['points'] if p.get('is_GNE') is not False]
    return runs


def scatter(runs, structure):
    n = len(runs)
    fig, axes = plt.subplots(int(np.ceil(n / 4)), 4, figsize=(15, 3.4 * np.ceil(n / 4)), squeeze=False)
    for ax, R in zip(axes.flat, runs):
        G = {}
        for p in R['points']:
            G.setdefault(p['family'], []).append(p['gains'])
        for fam in ('grid', 'anti_MMloss', 'anti_NBS', 'cloud_MMloss', 'cloud_NBS'):
            g = np.array(G[fam])
            ax.scatter(g.sum(1), g.min(1), s=6 if fam == 'grid' else 10, c=FAM_COLOR[fam],
                       alpha=.6 if fam == 'grid' else .8, lw=0, label=fam)
        for nm, ls in (('ray_NBS', '-'), ('ray_MMloss', '--')):
            g = np.array(G[nm])
            ax.plot(g.sum(1), g.min(1), ls, c='k', lw=.8, label=nm)
        for nm, (mk, c, s) in PT.items():
            g = np.array(R['SW' if nm == 'SW' else 'fair'][nm]['gains'] if nm != 'SW'
                         else R['SW']['gains'])
            ax.scatter(g.sum(), g.min(), marker=mk, c=c, s=s, edgecolor='k', lw=.6, zorder=5,
                       label=nm)
        sw = np.array(R['SW']['gains']).sum()
        ax.axhline(0, c=P.C['ink2'], lw=.7)
        ax.set_xlim(min(-0.2 * abs(sw), ax.get_xlim()[0]), sw * 1.08 + 0.05)
        ax.set_title(R['date'], fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel('total gain S [EUR/day]')
    for ax in axes[:, 0]:
        ax.set_ylabel('worst-off gain [EUR/day]')
    axes.flat[0].legend(fontsize=7, loc='lower left', ncol=2)
    fig.suptitle(f'{structure}: efficient GNEs from the weight sweep (each dot one weight vector)')
    fig.tight_layout()
    return fig


def rays(runs, structure):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True)
    cmap = plt.get_cmap('twilight', 13)
    for r, F in enumerate(('NBS', 'MMloss')):
        for k, R in enumerate(runs):
            pts = [p for p in R['points'] if p['family'] == f'ray_{F}']
            t = np.array([p['t'] for p in pts])
            g = np.array([p['gains'] for p in pts])
            sw = np.array(R['SW']['gains']).sum()
            c = cmap(int(R['date'][5:7]))
            axes[r, 0].plot(t, g.sum(1) / sw, c=c, lw=1, label=R['date'][:7])
            axes[r, 1].plot(t, g.min(1), c=c, lw=1)
            axes[r, 2].plot(t, (g < -1e-5).sum(1), c=c, lw=1)
        axes[r, 0].set_ylabel(f'ray towards {F}\nS / S(SW)')
        axes[r, 1].set_ylabel('worst-off gain [EUR/day]')
        axes[r, 2].set_ylabel('prosumers below no trade')
        for ax in axes[r]:
            ax.axvline(0, c='k', lw=.6); ax.axvline(1, c=P.C['aqua'], lw=.8, ls='--')
            ax.axvline(-1, c=P.C['orange'], lw=.8, ls='--')
        axes[r, 1].axhline(0, c=P.C['ink2'], lw=.7)
    for ax in axes[1]:
        ax.set_xlabel('t   (0 = SW, 1 = fair weights, -1 = opposite)')
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle(f'{structure}: along the line SW -> fair weights in log-weight space')
    fig.tight_layout()
    return fig


def summary(runs):
    rows = []
    for R in runs:
        sw = np.array(R['SW']['gains'])
        fair = {k: np.array(v['gains']) for k, v in R['fair'].items()}
        allg = np.array([p['gains'] for p in R['points']])
        S, m = allg.sum(1), allg.min(1)
        ir = m >= -1e-5
        # does any sampled point beat the fair points on their own criterion?
        nbs = lambda g: np.log(np.clip(g, 1e-300, None)).sum(1) if g.ndim == 2 else np.log(g).sum()
        rows.append(dict(
            date=R['date'], points=len(allg), GNE=f"{R['verified_GNE']}/{R['verified']}",
            share_IR=ir.mean(), S_SW=sw.sum(), min_SW=sw.min(),
            S_IR_range=f'{S[ir].min():.2f}..{S[ir].max():.2f}' if ir.any() else '-',
            best_min_sweep=m.max(), min_MMloss=fair['MMloss'].min(),
            beats_MMloss=bool(m.max() > fair['MMloss'].min() + 1e-4),
            beats_NBS=bool((nbs(allg[ir]) > nbs(fair['NBS']) + 1e-6).any()) if ir.any() else False,
            seconds=R['seconds']['total']))
    import pandas as pd
    return pd.DataFrame(rows)


if __name__ == '__main__':
    st = sys.argv[1] if len(sys.argv) > 1 else 'ieee33_4_cyclic'
    runs = load(st)
    print(len(runs), 'days')
    import pandas as pd
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(summary(runs).round(3).to_string(index=False))
    for name, fig in (('scatter', scatter(runs, st)), ('rays', rays(runs, st))):
        f = P.FIGS / f'explore_{st}_{name}.png'
        fig.savefig(f, dpi=130)
        print('saved', f)
