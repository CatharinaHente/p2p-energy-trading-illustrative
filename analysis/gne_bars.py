"""Slide build: each prosumer's gain under the selected GNE, adding one rule at a time.

    python gne_bars.py [--structure ieee33_4_cyclic --date 2016-06-14]
    -> figures/gne_bars_<structure>_<date>_<step>.png, steps 1..4:
       1 v-GNE   2 + MM, NBS   3 + Var   4 + KS
    and figures/gne_table_<structure>_<date>.png (POF / PoO per rule, best and worst marked)
Bars keep fixed slots across the steps (no jumping when a rule is added), axes fixed.

Rules from fgne_grid/result.json (grid_search.py): SW (v-GNE), MMloss (MM), NBS, KS exact;
Var from fgne_var/ (strategic_GNE_selection/var_search.py, weight search) if present, else the
minimum-variance GNE without losers among the sampled GNEs and the exact rules.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
INK, MUTE, GRID = '#14213D', '#8A93A6', '#E3E1DA'
RULES = [   # key, label, colour (same as grid_plot.py)
    ('SW', 'v-GNE (max. welfare)', '#257de0'), ('MMloss', 'MM (max. worst-off)', '#00b894'),
    ('NBS', 'NBS (Nash bargaining)', '#f47230'), ('Var', 'Var (min. variance)', '#7c3aed'),
    ('KS', 'KS (proportional to ideal)', '#f2a600')]
STEPS = [['SW'], ['SW', 'MMloss', 'NBS'], ['SW', 'MMloss', 'NBS', 'Var'],
         ['SW', 'MMloss', 'NBS', 'Var', 'KS']]
plt.rcParams.update({'font.family': ['Helvetica Neue', 'DejaVu Sans'], 'font.size': 13,
                     'axes.edgecolor': MUTE, 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})


def load(structure, date, res='1h'):
    f = ROOT / 'structures' / structure / 'results' / date / 'fair_gne' / res / 'fgne_grid' / 'result.json'
    R = json.loads(f.read_text())
    A = {k: np.array(v['gains']) for k, v in R['anchors'].items()}
    U = np.array([p['gains'] for p in R['points'] if not p.get('failed') and p.get('is_GNE', True)])
    ir = U[U.min(1) >= -1e-6]
    fv = f.parent.parent / 'fgne_var' / 'result.json'          # var_search.py, if run
    if fv.exists():
        A['Var'] = np.array(json.loads(fv.read_text())['gains'])
        R['var_source'] = 'search'
    else:                                                       # best among what we have
        pool = np.vstack([ir] + [A[k][None] for k in A if A[k].min() >= -1e-6])
        A['Var'] = pool[np.argmin(pool.std(1))]
        R['var_source'] = 'pool'
    return R, A, len(ir), len(U)


def main(structure, date):
    R, A, n_ir, n = load(structure, date)
    N = len(A['SW'])
    net, nn = structure.split('_')[:2]
    pop = json.loads((HERE / 'figures' / 'feeder_data.json').read_text())['populations'].get(f'{net}_{nn}')
    names = [p['name'].replace('Residential ', 'Res. ') for p in pop] if pop else [''] * N
    x, w = np.arange(N), 0.16
    ymax = max(max(A[k].max() for k, _, _ in RULES) * 1.12, 0.1)
    ymin = min(min(A[k].min() for k, _, _ in RULES), 0) * 1.3
    for step, keys in enumerate(STEPS, 1):
        fig, ax = plt.subplots(figsize=(13.33, 5.6))   # fixed canvas: builds overlay exactly
        fig.subplots_adjust(left=.07, right=.70, bottom=.16, top=.95)
        for j, (k, lab, c) in enumerate(RULES):
            off = (j - (len(RULES) - 1) / 2) * w
            if k not in keys:
                ax.bar(x + off, np.zeros(N), w, color='none')   # keep the slot
                continue
            ax.bar(x + off, A[k], w * .92, color=c, label=lab, zorder=3)
        ax.axhline(0, c=INK, lw=1)
        ax.set_xticks(x, [f'P{i + 1}\n{names[i]}' for i in range(N)])
        ax.set_ylabel('gain vs no trade  (EUR/day)')
        ax.set_ylim(ymin, ymax)
        ax.grid(axis='y', c=GRID, lw=.6, zorder=0)
        ax.legend(frameon=False, loc='upper left', bbox_to_anchor=(1.0, 1), fontsize=12)
        if 'Var' in keys and R['var_source'] == 'pool':
            ax.text(1.02, 0.02, f'Var: lowest-variance GNE without losers among\n{n_ir} of {n} '
                    'sampled GNEs and the exact rules', transform=ax.transAxes, fontsize=10,
                    color=MUTE, va='bottom')
        fig.savefig(HERE / 'figures' / f'gne_bars_{structure}_{date}_{step}.png', dpi=200)
        plt.close(fig)
    print('saved', HERE / 'figures' / f'gne_bars_{structure}_{date}_[1-4].png')
    for k, lab, _ in RULES:
        print(f'{lab:32s}', np.round(A[k], 3), f'sum {A[k].sum():.3f}')
    table(structure, date, A)


GOOD, BAD = ('#DDF2E8', '#0B6B45'), ('#FBE1DC', '#A3271B')     # (fill, text)
COLS = [   # key, header, sub-header, higher is better?, format
    ('S', 'Total gain', 'EUR/day', True, '{:.2f}'), ('POF', 'POF', 'efficiency lost', False, '{:.1%}'),
    ('PoO_IR', 'PoO_IR', 'participation', True, '{:.2f}'), ('PoO_EQ', 'PoO_EQ', 'equity', True, '{:.2f}'),
    ('PoO_25', 'PoO_25', 'protection', True, '{:.2f}')]


def table(structure, date, A):
    """Metric table for the four fair rules vs the v-GNE; best (green) and worst (red) per
    column, no highlight where all rules tie. -> figures/gne_table_<structure>_<date>.png"""
    from panel import fairness_measures, prices
    keys = ['MMloss', 'NBS', 'Var', 'KS']
    V = {k: dict(S=A[k].sum(), **prices(A['SW'], A[k]), **fairness_measures(A[k])) for k in keys}
    lab = {k: (lb.split(' (')[0], lb.split(' (')[1][:-1], c) for k, lb, c in RULES}
    nr, nc = len(keys), len(COLS)
    fig = plt.figure(figsize=(13.33, 4.5))
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
    ax.set_xlim(0, 1); ax.set_ylim(nr + 2.0, 0)
    x0, cw = 0.30, 0.68 / nc
    for j, (_, h, sub, _, _) in enumerate(COLS):
        cx = x0 + (j + .5) * cw
        ax.text(cx, .55, h, ha='center', va='center', fontsize=17, color=INK, fontweight='bold')
        ax.text(cx, 1.05, sub, ha='center', va='center', fontsize=12, color=MUTE)
    ax.plot([.02, .98], [1.4, 1.4], c=INK, lw=1.2)
    for j, (m, _, _, hi, fmt) in enumerate(COLS):
        vals = np.array([V[k][m] for k in keys])
        shown = [fmt.format(v) for v in vals]                     # compare what is displayed
        tie = len(set(shown)) == 1
        best = vals.argmax() if hi else vals.argmin()
        worst = vals.argmin() if hi else vals.argmax()
        for i, k in enumerate(keys):
            y = 1.4 + i + .5
            fill, col = (GOOD if i == best else BAD if i == worst else (None, INK)) if not tie \
                else (None, INK)
            if shown[i] == shown[best] and not tie:
                fill, col = GOOD          # shared best
            if fill:
                ax.add_patch(plt.Rectangle((x0 + j * cw + .006, y - .42), cw - .012, .84,
                                           fc=fill, ec='none', zorder=0))
            ax.text(x0 + (j + .5) * cw, y, fmt.format(vals[i]), ha='center', va='center',
                    fontsize=17, color=col, fontweight='bold' if fill else 'normal')
    for i, k in enumerate(keys):
        y = 1.4 + i + .5
        nm, desc, c = lab[k]
        ax.add_patch(plt.Rectangle((.03, y - .22), .014, .44, fc=c, ec='none'))
        ax.text(.055, y, nm, va='center', fontsize=17, color=INK, fontweight='bold')
        ax.text(.115, y, desc, va='center', fontsize=13, color=MUTE)
        if i < nr - 1:
            ax.plot([.02, .98], [y + .5, y + .5], c=GRID, lw=.8)
    ax.text(.98, nr + 1.9, 'against the v-GNE  ·  green: best, red: worst per column  ·  '
            'no colour: all equal', ha='right', va='bottom', fontsize=11, color=MUTE)
    out = HERE / 'figures' / f'gne_table_{structure}_{date}.png'
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--structure', default='ieee33_4_cyclic')
    ap.add_argument('--date', default='2016-06-14')
    a = ap.parse_args()
    main(a.structure, a.date)
