"""Where the GNEs of one day land on the Pareto surface (fgne_grid results).

    python grid_plot.py --structure ieee33_8_cyclic --date 2016-06-14
    -> figures/grid_<structure>_<date>.png

(A) efficiency vs worst-off: total gain S against min_i u_i, every sampled GNE and the anchors.
(B) the surface prosumer by prosumer: u_i / u_i* (share of each prosumer's ideal individually
    rational gain), one line per point; anchors highlighted.
(C) coverage: for every prosumer, the range of u_i / u_i* reached by the samples, split into
    rings around the v-GNE and exploration samples.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INK, MUTE, GRID = '#14213D', '#8A93A6', '#E3E1DA'
ANCHOR = {   # default categorical slots 1-5 + distinct markers + direct labels (scatter: >3 series)
    'SW': ('#257de0', 'o', 'v-GNE (SW)'), 'NBS': ('#f47230', 's', 'NBS'),
    'MMloss': ('#00b894', 'D', 'MM'), 'KS': ('#f2a600', '^', 'KS'),
    'SW_IR': ('#ee7fac', 'v', 'SW w/o losers')}
plt.rcParams.update({'font.family': ['Helvetica Neue', 'DejaVu Sans'], 'font.size': 11,
                     'axes.edgecolor': MUTE, 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})


def load(structure, date, res='1h'):
    f = ROOT / 'structures' / structure / 'results' / date / 'fair_gne' / res / 'fgne_grid' / 'result.json'
    R = json.loads(f.read_text())
    pts = [p for p in R['points'] if not p.get('failed') and p.get('is_GNE', True)]
    U = np.array([p['gains'] for p in pts])
    fam = np.array(['ring' if p['family'] == 'ring' else 'explore' for p in pts])
    rad = np.array([p.get('radius') or np.nan for p in pts], float)
    anchors = {k: np.array(v['gains']) for k, v in R['anchors'].items()}
    curve = np.array([[sum(c['gains']), min(c['gains'])] for c in R.get('curve', []) if 'gains' in c])
    return R, U, fam, anchors, np.array(R['ustar']), rad, curve


def main(structure, date):
    R, U, fam, A, ustar, rad, curve = load(structure, date)
    N = U.shape[1]
    us = np.maximum(ustar, 1e-3)
    order = np.argsort(-ustar)
    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], width_ratios=[1, 1.25], hspace=.38, wspace=.25)

    # (A)
    ax = fig.add_subplot(gs[:, 0])
    from matplotlib.colors import LogNorm
    m = fam == 'explore'
    ax.scatter(U[m].sum(1), U[m].min(1), s=10, c='#C9CDD6', alpha=.7, lw=0, label='exploration', zorder=1)
    m = fam == 'ring'
    sc = ax.scatter(U[m].sum(1), U[m].min(1), s=12, c=rad[m], cmap=plt.cm.Blues,
                    norm=LogNorm(np.nanmin(rad[m]) / 3, np.nanmax(rad[m])), lw=0, alpha=.85,
                    label='rings around v-GNE', zorder=2)
    cb = fig.colorbar(sc, ax=ax, orientation='horizontal', fraction=.035, pad=.09, aspect=40)
    cb.set_label('ring radius (RMS log-weight distance from the v-GNE)', fontsize=9, color=INK)
    if len(curve):
        ax.plot(curve[:, 0], curve[:, 1], c=INK, lw=2, zorder=2.5, label='threshold curve S*(τ) (exact)')
    ax.axhline(0, c=INK, lw=1, ls=(0, (3, 3)), zorder=0)
    OFF = {'SW': (8, -14), 'NBS': (-34, 10), 'MMloss': (-30, -16), 'KS': (8, 8), 'SW_IR': (8, 2)}
    for k, (c, mk, lab) in ANCHOR.items():
        if k in A:
            ax.scatter(A[k].sum(), A[k].min(), s=90, c=c, marker=mk, edgecolor='white', lw=2, zorder=3, label=lab)
            ax.annotate(lab, (A[k].sum(), A[k].min()), xytext=OFF[k], textcoords='offset points',
                        fontsize=10, color=INK, zorder=4)
    # zoom on the relevant part: around the anchors (all IR or nearly so)
    AS = np.array([A[k].sum() for k in A]); AM = np.array([A[k].min() for k in A])
    span = max(AS.max() - AS.min(), 0.5)
    x0, x1 = AS.min() - 1.5 * span, AS.max() + 0.4 * span
    y1 = max(AM.max(), 0) + 0.15 * span
    y0 = min(AM.min(), 0) - 1.2 * span
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    out_n = int(((U.sum(1) < x0) | (U.min(1) < y0)).sum())
    ax.text(.02, .02, f'{out_n} of {len(U)} sampled GNEs lie outside this window\n'
            f'(total gain down to {U.sum(1).min():.0f} EUR, worst-off down to {U.min(1).min():.0f} EUR)',
            transform=ax.transAxes, fontsize=9, color=MUTE, va='bottom')
    ax.set_xlabel('total gain S = Σ uᵢ  (EUR/day)')
    ax.set_ylabel('worst-off gain minᵢ uᵢ  (EUR/day)')
    ax.set_title('A  Efficiency vs worst-off (dashed: no trading)', loc='left', fontsize=12, color=INK, fontweight='bold')
    ax.grid(c=GRID, lw=.6)
    ax.legend(frameon=False, fontsize=9, loc='upper left')

    # (B)
    ax = fig.add_subplot(gs[0, 1])
    x = np.arange(N)
    rng = np.random.default_rng(0)
    sub = rng.choice(len(U), size=min(400, len(U)), replace=False)
    for r in U[sub]:
        ax.plot(x, (r / us)[order], c='#B9BFCC', lw=.6, alpha=.35, zorder=1)
    for k, (c, mk, lab) in ANCHOR.items():
        if k in A:
            ax.plot(x, (A[k] / us)[order], c=c, lw=2, marker=mk, ms=6, mec='white', zorder=3, label=lab)
    ax.axhline(0, c=INK, lw=1, ls=(0, (3, 3)))
    ax.axhline(1, c=MUTE, lw=1, ls=(0, (1, 2)))
    ax.set_xticks(x, [f'P{i + 1}\n{ustar[i]:.2f}' for i in order], fontsize=9)
    ax.set_ylabel('uᵢ / uᵢ*  (share of ideal IR gain)')
    lo = np.percentile((U / us).min(1), 2)
    ax.set_ylim(max(lo, -3), 1.35)
    ax.set_title('B  Each prosumer, relative to its ideal (uᵢ* below label, EUR)', loc='left',
                 fontsize=12, color=INK, fontweight='bold')
    ax.legend(frameon=False, fontsize=9, ncol=5, loc='upper center', bbox_to_anchor=(.5, -.2))
    ax.grid(axis='y', c=GRID, lw=.6)

    # (C)
    ax = fig.add_subplot(gs[1, 1])
    for j, f, c in ((-0.17, 'ring', '#5B8FD1'), (0.17, 'explore', '#C9CDD6')):
        V = (U[fam == f] / us)[:, order]
        if not len(V):
            continue
        q = np.percentile(V, [0, 5, 50, 95, 100], axis=0)
        ax.vlines(x + j, q[0], q[4], color=c, lw=1.2)
        ax.vlines(x + j, q[1], q[3], color=c, lw=6)
        ax.scatter(x + j, q[2], s=14, c=INK, zorder=3)
    ax.axhline(0, c=INK, lw=1, ls=(0, (3, 3)))
    ax.axhline(1, c=MUTE, lw=1, ls=(0, (1, 2)))
    ax.set_xticks(x, [f'P{i + 1}' for i in order], fontsize=9)
    ax.set_ylim(max(lo, -3), 1.35)
    ax.set_ylabel('uᵢ / uᵢ*')
    ax.set_title('C  Coverage: range reached (thin: min–max, thick: 5–95 %, dot: median)', loc='left',
                 fontsize=12, color=INK, fontweight='bold')
    ax.text(.5, -.13, 'per prosumer: left bar ring samples, right bar exploration samples', transform=ax.transAxes,
            ha='center', va='top', fontsize=9, color=MUTE)
    ax.grid(axis='y', c=GRID, lw=.6)

    n_ir = int((U.min(1) >= -1e-6).sum())
    fig.suptitle(f'{structure}, {date}: {len(U)} GNEs (verified sample: {R["verified_GNE"]}/{R["verified"]}), '
                 f'{n_ir} without losers', x=.06, ha='left', fontsize=13, color=INK)
    out = HERE / 'figures' / f'grid_{structure}_{date}.png'
    fig.savefig(out, dpi=170, bbox_inches='tight')
    print('saved', out)
    coverage(U, fam, A, ustar)


CHOICE = {   # rule -> (colour, marker, label); grey lines behind: sampled GNEs
    'SW': ('#14213D', 'o', 'v-GNE (SW)'), 'NBS': ('#f47230', 's', 'NBS'),
    'MMloss': ('#00b894', 'D', 'MM'), 'KS': ('#f2a600', '^', 'KS'),
    'SW_IR': ('#ee7fac', 'v', 'SW w/o losers'), 'TW_half': ('#257de0', 'o', 'TW, τ = ½τ_MM'),
    'TW_MM': ('#7c3aed', 'P', 'TW, τ = τ_MM')}


def spectrum(structure, date):
    """The GNE spectrum prosumer by prosumer: u_i / u_i* for the sampled GNEs (grey) and every
    selection rule (coloured, POF in the legend). -> figures/spectrum_<structure>_<date>.png"""
    R, U, fam, A, ustar, rad, curve = load(structure, date)
    ok = [c for c in R.get('curve', []) if 'gains' in c and not c.get('failed')]
    n = max((int(c['name'].split('_')[1]) for c in R.get('curve', [])), default=0)
    byk = {int(c['name'].split('_')[1]): np.array(c['gains']) for c in ok}
    if n // 2 in byk:
        A['TW_half'] = byk[n // 2]
    if n in byk:
        A['TW_MM'] = byk[n]
    N, us, order = U.shape[1], np.maximum(ustar, 1e-3), np.argsort(-ustar)
    x, Sv = np.arange(N), A['SW'].sum()
    fig, ax = plt.subplots(figsize=(11, 5.6))
    rng = np.random.default_rng(0)
    for r in U[rng.choice(len(U), size=min(400, len(U)), replace=False)]:
        ax.plot(x, (r / us)[order], c='#B9BFCC', lw=.6, alpha=.35, zorder=1)
    for k, (c, mk, lab) in CHOICE.items():
        if k in A:
            pof = (Sv - A[k].sum()) / Sv
            ax.plot(x, (A[k] / us)[order], c=c, lw=2.4 if k == 'SW' else 2, marker=mk, ms=7,
                    mec='white', zorder=4 if k == 'SW' else 3, ls=(0, (4, 2)) if k == 'SW' else '-',
                    label=lab if k == 'SW' else f'{lab}  (POF {100 * pof:.1f} %)')
    ax.plot([], [], c='#B9BFCC', lw=1.5, label=f'sampled GNEs ({len(U)}, 400 shown)')
    ax.axhline(0, c=INK, lw=1, ls=(0, (3, 3)))
    ax.axhline(1, c=MUTE, lw=1, ls=(0, (1, 2)))
    ax.text(N - .6, 0.02, 'no trade', color=INK, fontsize=9, va='bottom', ha='right')
    ax.text(N - .6, 1.02, 'ideal IR gain uᵢ*', color=MUTE, fontsize=9, va='bottom', ha='right')
    ax.set_xticks(x, [f'P{i + 1}\n{ustar[i]:.2f}' for i in order], fontsize=10)
    ax.set_xlabel('prosumer, sorted by ideal gain uᵢ* (EUR/day, below label)')
    ax.set_ylabel('uᵢ / uᵢ*  (share of ideal IR gain)')
    lo = min(min((A[k] / us).min() for k in A), 0) - .45     # zoom on the rules
    ax.set_ylim(lo, 1.3)
    below = int(((U / us).min(1) < lo).sum())
    ax.text(.01, .02, f'{below} of {len(U)} sampled GNEs leave a prosumer below {lo:.1f} '
            f'(cut off)', transform=ax.transAxes, fontsize=9, color=MUTE)
    ax.grid(axis='y', c=GRID, lw=.6)
    ax.legend(frameon=False, fontsize=10, loc='upper left', bbox_to_anchor=(1.01, 1))
    ax.set_title(f'GNE spectrum, {structure}, {date}: every prosumer under each selection rule',
                 loc='left', fontsize=13, color=INK)
    out = HERE / 'figures' / f'spectrum_{structure}_{date}.png'
    fig.savefig(out, dpi=170, bbox_inches='tight')
    print('saved', out)


def coverage(U, fam, A, ustar):
    """How much of the surface the samples reach (printed)."""
    us = np.maximum(ustar, 1e-3)
    R = U / us
    ir = U.min(1) >= -1e-6
    sw = A['SW'] / us
    dist = np.linalg.norm(R - sw, axis=1) / np.sqrt(U.shape[1])
    print(f'points {len(U)}: rings {(fam == "ring").sum()}, exploration {(fam == "explore").sum()}; '
          f'without losers {ir.sum()} ({100 * ir.mean():.1f} %)')
    print('per prosumer, best u_i/u_i* reached  all samples :', np.round(R.max(0), 2).tolist())
    print('                                      IR samples  :',
          np.round(R[ir].max(0), 2).tolist() if ir.any() else '-')
    print('                                      worst       :', np.round(R.min(0), 1).tolist())
    for f in ('ring', 'explore'):
        d = dist[fam == f]
        if len(d):
            print(f'RMS distance to SW in u/u* ({f}): median {np.median(d):.2f}, '
                  f'5-95 % {np.percentile(d, 5):.2f}-{np.percentile(d, 95):.2f}')
    uniq = len(np.unique(np.round(U, 4), axis=0))
    print(f'distinct allocations (rounded to 0.1 ct): {uniq} of {len(U)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--structure', default='ieee33_8_cyclic')
    ap.add_argument('--date', default='2016-06-14')
    ap.add_argument('--spectrum', action='store_true', help='only the per-prosumer spectrum figure')
    a = ap.parse_args()
    (spectrum if a.spectrum else main)(a.structure, a.date)
