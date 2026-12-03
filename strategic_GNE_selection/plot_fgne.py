"""Hall et al. (2026) Fig. 3 analogue from run_fgne.py output.

    python plot_fgne.py <result.json> [<result.json> ...]

Two panels (a_1 = 1, a_1 = scaled). Axes: gain of P1 and summed gain of all other prosumers,
both relative to the no-trade benchmark x_bar, in original (unscaled) EUR, so the GNE set is the
same in both panels (Hall Prop. 1 / Remark 2). Grey curve: exact efficient frontier; light dots:
sampled interior GNEs (resource-directed).
"""
import json
import sys
from pathlib import Path

import matplotlib
if __name__ == '__main__':
    matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STYLE = {  # Hall Fig. 3 legend: v-GNE blue diamond, SW red square, MM green triangle, NBS purple circle
    'v-GNE': dict(marker='D', color='#2f5fa7', s=95, zorder=5),
    'SW': dict(marker='s', color='#c8553d', s=70, zorder=6),
    'MM': dict(marker='^', color='#5a9e3a', s=95, zorder=6),
    'MM (loss)': dict(marker='^', facecolor='none', edgecolor='#5a9e3a', linewidths=1.8, s=95, zorder=6),
    'NBS': dict(marker='o', color='#7a68a6', s=80, zorder=7),
}
SET = '#9a9ea3'


def plot(path, *, keep_open=False):
    """Draw and save the figure; with keep_open=True return the Figure (for notebooks)."""
    R = json.loads(Path(path).read_text())
    Jbar = np.array(R['Jbar'])
    fr = np.array(R['frontier'])
    gx = Jbar[0] - fr[:, 1]
    gy = Jbar[1:].sum() - fr[:, 2]
    o = np.argsort(gx)
    pts = {p['name']: np.array(p['gains']) for p in R['points']}
    samp = np.array([s['gains'] for s in R['samples']]) if R['samples'] else np.zeros((0, len(Jbar)))
    a1 = max(p['a1'] for p in R['points'])
    # zoom on the efficient region (frontier + f-GNEs + no trade); far-out samples are counted
    X = np.r_[gx, [g[0] for g in pts.values()], 0]
    Y = np.r_[gy, [g[1:].sum() for g in pts.values()], 0]
    mx, my = 0.08 * (np.ptp(X) or 1), 0.08 * (np.ptp(Y) or 1)
    xlim, ylim = (X.min() - mx, X.max() + mx), (Y.min() - my, Y.max() + my)
    if len(samp):
        sx, sy = samp[:, 0], samp[:, 1:].sum(1)
        inside = (sx >= xlim[0]) & (sx <= xlim[1]) & (sy >= ylim[0]) & (sy <= ylim[1])
        note = (f'{(~inside).sum()} of {len(samp)} sampled GNEs lie outside this view '
                f'(total gain down to {samp.sum(1).min():.0f} EUR)') if (~inside).any() else ''
    else:
        note = ''
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True)
    for ax, tag, title in ((axes[0], '', r'$a_1 = 1$'), (axes[1], f'_a{a1:g}', rf'$a_1 = {a1:g}$ (scaled)')):
        ax.plot(gx[o], gy[o], color=SET, lw=5, solid_capstyle='round', zorder=2, label='efficient GNEs')
        if len(samp):
            ax.scatter(samp[:, 0], samp[:, 1:].sum(1), s=14, color=SET, alpha=.55, zorder=3,
                       label='sampled GNEs')
        ax.scatter([0], [0], marker='x', color='#555', s=40, zorder=4, label=r'no trade $\bar{x}$')
        for name, key in (('v-GNE', 'SW'), ('SW', 'SW'), ('MM', 'MM'), ('MM (loss)', 'MMloss'), ('NBS', 'NBS')):
            g = pts.get(key + tag)
            if g is None:
                continue
            st = dict(STYLE[name])
            if name == 'v-GNE':
                st['s'] = 150
            ax.scatter([g[0]], [g[1:].sum()], label=name, **st)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        if note:
            ax.text(0.02, 0.03, note, transform=ax.transAxes, fontsize=8, color='#555')
        ax.set_title(title, fontsize=12)
        ax.set_xlabel('gain of P1 vs no trade [EUR]')
        ax.grid(True, color='#e6e6e6', lw=.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel('summed gain of P2…PN vs no trade [EUR]')
    h, l = axes[0].get_legend_handles_labels()
    seen = dict(zip(l, h))
    fig.legend(seen.values(), seen.keys(), loc='upper center', ncol=8, frameon=True, fontsize=9,
               bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{R['structure']}, {R['date']}, {R['res'].replace('0p5h', '30 min')}: "
                 'v-GNE = SW (Lemma 1); NBS invariant under scaling', y=0.93, fontsize=10, color='#555')
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    out = Path(path).parent / 'figures'
    out.mkdir(exist_ok=True)
    for ext in ('png', 'pdf'):
        fig.savefig(out / f'fig3_scaling.{ext}', dpi=200, bbox_inches='tight')
    if keep_open:
        return fig
    plt.close(fig)
    return out / 'fig3_scaling.png'


if __name__ == '__main__':
    for p in sys.argv[1:]:
        print(plot(p))
