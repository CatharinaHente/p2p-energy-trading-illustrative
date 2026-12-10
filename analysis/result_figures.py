"""Result figures (kept deliberately simple).

    python result_figures.py      -> figures/res_*.png + the numbers behind them (stdout)

    res_price_nbs.png        NBS, ieee33 N = 8 cyclic: cost / equity / Q25 per price profile
    res_price_rules.png      the same, one column per rule (SW-IR, KS, NBS, MM)
    res_pof_vs_N.png         PoF against N, ieee33 cyclic, same days at every N
    res_equity_vs_pof_N.png  PoO equity against PoF, one panel per N (NBS, KS, MM)
    res_season_gain.png      v-GNE gain per season, ieee33 N = 8 cyclic
    res_season_losers.png    share of prosumers losing at the v-GNE, per season
    res_topology.png         equity improvement, cyclic vs knn, ieee33 N = 8
    res_gne_choices.png      rows = PoOs, columns = N; selected GNEs + grey sampled GNE pool

EUR values are per prosumer per day: cost = (S_v - S_rule)/N, equity = drop of the std of
prosumer gains, Q25 = rise of the 25 % quantile gain. Reads fair_metrics.pkl (fair_metrics.py).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / 'figures'
INK, MUTE, GRID = '#1a1a1a', '#6b6b6b', '#e6e6e6'
COL = {'NBS': '#b06f2e', 'MM': '#3a7d82', 'KS': '#7553a0', 'TW_half': '#2f5596', 'SW_IR': '#6b7280'}
LAB = {'NBS': 'NBS', 'MM': 'MM', 'KS': 'KS', 'TW_half': 'TW', 'SW_IR': 'SW-IR'}
BAR, BAR2 = '#6a9bef', '#84c48a'
RULES = ['SW_IR', 'KS', 'NBS', 'MM']   # TW not part of the analysis
SKIP = {('KS', 32)}                     # too thin: 15 days, cyclic only, 4 months -> not shown
SKIP_NOTE = 'KS not shown at N = 32 (only 15 days, cyclic, 4 months)'
SEASON = {12: 'Winter', 1: 'Winter', 2: 'Winter', 3: 'Spring', 4: 'Spring', 5: 'Spring',
          6: 'Summer', 7: 'Summer', 8: 'Summer', 9: 'Autumn', 10: 'Autumn', 11: 'Autumn'}
SEASONS = ['Winter', 'Spring', 'Summer', 'Autumn']
plt.rcParams.update({'font.family': ['Helvetica Neue', 'DejaVu Sans'], 'font.size': 12,
                     'axes.edgecolor': MUTE, 'axes.labelcolor': INK, 'xtick.color': INK,
                     'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})


def load():
    D = pd.read_pickle(HERE / 'fair_metrics.pkl')
    need = set(RULES) | {'v-GNE', 'NT'}
    D = D[D.groupby(['structure', 'date']).rule.transform(lambda r: need <= set(r))].copy()
    D['month'] = pd.to_datetime(D.date).dt.month
    D['season'] = D.month.map(SEASON)
    D['cost'] = D.POF * D.s
    D['eq'] = D.PoO_EQ * D.s
    D['q25'] = D.PoO_25 * D.s
    D['PoF'] = 100 * D.POF
    return D


def matched_over_N(D, network='ieee33', graph='cyclic'):
    """Only (price, month) cells present at every N: weather and prices identical, only N varies."""
    D = D[(D.network == network) & (D.graph == graph)]
    Ns = sorted(D.N.unique())
    cells = set.intersection(*[set(map(tuple, D[D.N == n][['price', 'month']].values)) for n in Ns])
    return D[[c in cells for c in map(tuple, D[['price', 'month']].values)]], Ns


def title(ax, t, sub=None):
    ax.set_title(t, loc='left', fontsize=14, color=INK, fontweight='bold', pad=26 if sub else 10)
    if sub:
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=11, color=MUTE)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print('saved', OUT / name)


# ── 1 price profile, NBS ────────────────────────────────────────────────────────────────────
def price_nbs(D):
    C = D[(D.network == 'ieee33') & (D.N == 8) & (D.graph == 'cyclic') & (D.rule == 'NBS')]
    prices = sorted(C.price.unique())
    rows = [('cost', 'Efficiency cost', '#b06f2e'), ('eq', 'Equity improvement', '#6f86a6'),
            ('q25', 'Q25 improvement', '#3a7d82')]
    M = {p: {k: C[C.price == p][k].median() for k, _, _ in rows} for p in prices}
    vmax = max(max(v.values()) for v in M.values())
    fig, axs = plt.subplots(len(prices), 1, figsize=(8, 1.45 * len(prices) + 1.2), sharex=True)
    for ax, p in zip(axs, prices):
        for i, (k, lab, c) in enumerate(rows):
            y = len(rows) - 1 - i
            ax.barh(y, vmax, height=.3, color='#f0f0f0')
            ax.barh(y, M[p][k], height=.3, color=c)
            ax.text(vmax * 1.02, y, f'€{M[p][k]:.3f}' if k == 'cost' else f'€{M[p][k]:.2f}',
                    va='center', fontsize=11.5, color=INK)
        ax.set_yticks(range(len(rows)), [r[1] for r in rows][::-1], fontsize=11.5, color=MUTE)
        ax.tick_params(length=0)
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(str(p), loc='left', fontsize=13, fontweight='bold', color=INK)
        ax.set_xlim(0, vmax * 1.14)
    n = C.groupby('price').size().iloc[0]
    a, b = prices[0], prices[-1]
    ratio = '     '.join(f'{lab} {M[b][k] / M[a][k]:.1f}×' for k, lab, _ in rows)
    fig.suptitle('Fairness improvements increase under higher price profiles', x=.02, ha='left',
                 fontsize=14, fontweight='bold', color=INK)
    fig.text(.02, .935, f'NBS · IEEE 33 · N = 8 · same {n} days · EUR/prosumer/day', fontsize=11,
             color=MUTE)
    fig.text(.02, .0, f'{b} vs {a}:   {ratio}', fontsize=11.5, color=INK)
    fig.tight_layout(rect=(0, .03, 1, .93))
    save(fig, 'res_price_nbs.png')
    print(pd.DataFrame(M).round(4).to_string())


# ── 1b price profile, every rule (panel) ───────────────────────────────────────────────────
def price_rules(D):
    """Same bars as price_nbs, one column per rule; one shared EUR scale so rules compare."""
    C = D[(D.network == 'ieee33') & (D.N == 8) & (D.graph == 'cyclic')]
    prices = sorted(C.price.unique())
    rules = ['SW_IR', 'KS', 'NBS', 'MM']
    rows = [('cost', 'Efficiency cost', '#b06f2e'), ('eq', 'Equity improvement', '#6f86a6'),
            ('q25', 'Q25 improvement', '#3a7d82')]
    M = {(r, p): {k: C[(C.rule == r) & (C.price == p)][k].median() for k, _, _ in rows}
         for r in rules for p in prices}
    vmax = max(max(v.values()) for v in M.values())
    fig, axs = plt.subplots(len(prices), len(rules), figsize=(3.3 * len(rules) + 1.6, 1.45 * len(prices) + 1.6),
                            sharex=True, squeeze=False)
    for j, r in enumerate(rules):
        for i, p in enumerate(prices):
            ax = axs[i, j]
            for q, (k, lab, c) in enumerate(rows):
                y = len(rows) - 1 - q
                v = M[(r, p)][k]
                ax.barh(y, vmax, height=.3, color='#f0f0f0')
                ax.barh(y, max(v, 0), height=.3, color=c)
                ax.text(vmax * 1.03, y, f'€{v:.3f}' if k == 'cost' else f'€{v:.2f}', va='center',
                        fontsize=9.5, color=INK)
            ax.set_yticks(range(len(rows)), [x[1] for x in rows][::-1] if j == 0 else [''] * 3,
                          fontsize=10, color=MUTE)
            ax.tick_params(length=0)
            ax.set_xticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_xlim(0, vmax * 1.35)
            ax.set_title(f'{LAB[r]} · {p}' if i else f'{LAB[r]}\n{p}', loc='left', fontsize=10.5,
                         fontweight='bold' if i == 0 else 'normal', color=COL[r] if i == 0 else INK)
        a, b = prices[0], prices[-1]
        ratio = '\n'.join(f'{lab.split()[0]} {M[(r, b)][k] / M[(r, a)][k]:.1f}×'
                          if M[(r, a)][k] > 1e-4 else f'{lab.split()[0]} –' for k, lab, _ in rows)
        axs[-1, j].text(0, -.55, f'{b} vs {a}:\n{ratio}', transform=axs[-1, j].transAxes,
                        fontsize=9.5, color=INK, va='top')
    n = C[(C.rule == 'NBS')].groupby('price').size().iloc[0]
    fig.suptitle('Fairness improvements under higher price profiles, by selection rule', x=.01,
                 ha='left', fontsize=14, fontweight='bold', color=INK)
    fig.text(.01, .925, f'IEEE 33 · N = 8 · cyclic · same {n} days · median EUR/prosumer/day · '
             'one scale for all panels', fontsize=11, color=MUTE)
    fig.tight_layout(rect=(0, .1, 1, .92))
    save(fig, 'res_price_rules.png')
    T = pd.DataFrame({(LAB[r], p): M[(r, p)] for r in rules for p in prices}).T
    print(T.round(4).to_string())


# ── 2 PoF against N ─────────────────────────────────────────────────────────────────────────
def pof_vs_n(D):
    M, Ns = matched_over_N(D)
    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(Ns))
    T = {}
    for r in ['MM', 'KS', 'NBS', 'SW_IR']:
        y = np.array([np.nan if (r, n) in SKIP else M[(M.N == n) & (M.rule == r)].PoF.median()
                      for n in Ns])
        T[LAB[r]] = y
        ls = '--' if r == 'MM' else '-'
        ok = np.isfinite(y)
        ax.plot(x[ok], y[ok], ls, c=COL[r], lw=2.5)
        for k, n in enumerate(Ns):
            if not ok[k]:
                continue
            hollow = r == 'MM' and n == 32
            ax.plot(x[k], y[k], 'o', ms=10, mfc='white' if hollow else COL[r], mec=COL[r], mew=2)
        kl = np.where(ok)[0][-1]
        ax.text(x[kl] + .12, y[kl], LAB[r] + ('*' if r == 'MM' else ''), color=COL[r],
                fontsize=13, fontweight='bold', va='center')
    ax.set_xticks(x, [str(n) for n in Ns])
    ax.set_xlabel('Number of prosumers')
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
    ax.grid(axis='y', c=GRID)
    ax.spines['left'].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(-.3, len(Ns) - .3)
    nd = M[M.rule == 'NT'].groupby('N').size().iloc[0]
    title(ax, 'Economic efficiency sacrifice — PoF',
          f'IEEE 33 · cyclic · same {nd} days at every N · median')
    fig.text(.01, -.02, '* MM at N = 32: solver not converged on some days · ' + SKIP_NOTE,
             fontsize=9.5, color=MUTE)
    save(fig, 'res_pof_vs_N.png')
    print(pd.DataFrame(T, index=Ns).round(2).to_string())


# ── 3 equity against PoF, one panel per N ───────────────────────────────────────────────────
def equity_vs_pof(D):
    M, Ns = matched_over_N(D)
    rules = ['KS', 'NBS', 'MM']
    fig, axs = plt.subplots(1, len(Ns), figsize=(4.2 * len(Ns), 4.6), sharey=True)
    T = {}
    for ax, n in zip(axs, Ns):
        S = M[M.N == n]
        cl = S[S.rule.isin([r for r in RULES if (r, n) not in SKIP])]
        ax.scatter(cl.PoF, cl.PoO_EQ, s=14, c='#b5b5b5', alpha=.55, lw=0, zorder=1)
        off = int(((cl.PoF > 30) | (cl.PoO_EQ > 2.0)).sum())
        if off:
            ax.text(.98, .02, f'{off} of {len(cl)} grey points off scale', transform=ax.transAxes,
                    ha='right', fontsize=9, color=MUTE)
        ax.plot(0, 0, 'o', ms=9, c=INK)
        ax.annotate('v-GNE', (0, 0), xytext=(8, 8), textcoords='offset points', fontsize=11)
        for r in rules:
            if (r, n) in SKIP:
                continue
            a, b = S[S.rule == r].PoF.median(), S[S.rule == r].PoO_EQ.median()
            T[(n, LAB[r])] = (a, b)
            hollow = r == 'MM' and n == 32
            ax.plot(a, b, 'o', ms=15, mfc='white' if hollow else COL[r], mec=COL[r], mew=2.5)
            ax.annotate(LAB[r] + ('*' if hollow else ''), (a, b), xytext=(10, -2),
                        textcoords='offset points', color=COL[r], fontsize=13, fontweight='bold',
                        va='center')
        ax.set_xlim(-.5, 30)
        ax.set_ylim(-.05, 2.0)
        ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
        ax.grid(c=GRID)
        ax.set_title(f'N = {n}', loc='left', fontsize=13, fontweight='bold', color=INK)
        ax.set_xlabel('Price of Fairness (%)')
        # preferred region: top left (cheap and fair)
        ax.plot([1.5, 1.5, 9], [1.45, 1.78, 1.78], c='#4f7f52', lw=2)
        ax.text(10, 1.78, 'Preferred region', color='#4f7f52', fontsize=11, va='center')
    axs[0].set_ylabel('PoO — Equity')
    nd = M[M.rule == 'NT'].groupby('N').size().iloc[0]
    fig.suptitle(f'IEEE 33 · cyclic · same {nd} days at every N · coloured: median · '
                 'grey: every selected GNE (all rules) on every day · ' + SKIP_NOTE + '   '
                 '(* MM at N = 32: solver not converged on some days)', x=.01, ha='left',
                 fontsize=11, color=MUTE)
    fig.tight_layout()
    save(fig, 'res_equity_vs_pof_N.png')
    print(pd.DataFrame(T, index=['PoF %', 'PoO_EQ']).T.round(3).to_string())


# ── 4/5 seasons ─────────────────────────────────────────────────────────────────────────────
def season_bars(D):
    C = D[(D.network == 'ieee33') & (D.N == 8) & (D.graph == 'cyclic')]
    v, nt = C[C.rule == 'v-GNE'], C[C.rule == 'NT']
    gain = [v[v.season == s].s.median() for s in SEASONS]
    lose = [100 * nt[nt.season == s].PoO_IR.mean() for s in SEASONS]   # share: mean (median jumps in 1/N steps)
    days = [int((v.season == s).sum()) for s in SEASONS]
    foot = (f'IEEE 33 · N = 8 · cyclic · gain: median, losers: mean over days · '
            f'{min(days)}–{max(days)} days per season')
    for vals, name, t, fmt, ylab in [
            (gain, 'res_season_gain.png', 'Economic gain at the v-GNE', lambda y: f'€{y:.2f}',
             'EUR per prosumer per day'),
            (lose, 'res_season_losers.png', 'Prosumers experiencing losses at the v-GNE',
             lambda y: f'{y:.0f}%', None)]:
        fig, ax = plt.subplots(figsize=(7, 4.6))
        ax.bar(SEASONS, vals, width=.72, color=BAR)
        for k, y in enumerate(vals):
            ax.text(k, y, fmt(y), ha='center', va='bottom', fontsize=11.5, color=INK)
        ax.grid(axis='y', c=GRID, ls='--')
        ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False)
        ax.tick_params(length=0)
        if ylab is None:
            ax.yaxis.set_major_formatter(lambda y, _: f'{y:.0f}%')
        title(ax, t, ylab)
        fig.text(.01, -.02, foot, fontsize=10, color=MUTE)
        save(fig, name)
    print(pd.DataFrame({'days': days, 'gain €/pros': gain, 'losers %': lose}, index=SEASONS)
          .round(3).to_string())


# ── 5b seasons, one panel: gain, losers, cost and equity of the fair GNEs ───────────────────
def season_panel(D):
    C = D[(D.network == 'ieee33') & (D.N == 8) & (D.graph == 'cyclic')]
    v, nt = C[C.rule == 'v-GNE'], C[C.rule == 'NT']
    gain = [v[v.season == s].s.median() for s in SEASONS]
    lose = [100 * nt[nt.season == s].PoO_IR.mean() for s in SEASONS]
    days = [int((v.season == s).sum()) for s in SEASONS]
    rules = ['SW_IR', 'KS', 'NBS', 'MM']
    cost = {r: [100 * C[(C.rule == r) & (C.season == s)].cost.median() for s in SEASONS] for r in rules}
    eq = {r: [C[(C.rule == r) & (C.season == s)]['eq'].median() for s in SEASONS] for r in rules}
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.6))
    x = np.arange(len(SEASONS))

    def style(ax, t, sub, fmt):
        ax.grid(axis='y', c=GRID, ls='--')
        ax.set_axisbelow(True)
        ax.spines['left'].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xticks(x, SEASONS)
        ax.yaxis.set_major_formatter(fmt)
        title(ax, t, sub)

    for ax, vals, t, sub, fmt, lab in [
            (axs[0, 0], gain, 'What there is to share', 'gain at the v-GNE · EUR per prosumer per day',
             lambda y, _: f'€{y:.1f}', lambda y: f'€{y:.2f}'),
            (axs[0, 1], lose, 'Who loses at the welfare optimum',
             'share of prosumers worse off than without trading', lambda y, _: f'{y:.0f}%',
             lambda y: f'{y:.0f}%')]:
        ax.bar(x, vals, width=.62, color=BAR)
        for k, y in enumerate(vals):
            ax.text(k, y, lab(y), ha='center', va='bottom', fontsize=11, color=INK)
        style(ax, t, sub, fmt)
    w = .2
    for ax, M, t, sub, fmt, lab in [
            (axs[1, 0], cost, 'What fairness costs', 'efficiency given up · euro cent per prosumer per day',
             lambda y, _: f'{y:.0f}¢', lambda y: f'{y:.1f}'),
            (axs[1, 1], eq, 'What fairness buys', 'equity improvement (spread of gains reduced) · '
             'EUR per prosumer per day', lambda y, _: f'€{y:.1f}', lambda y: f'{y:.2f}')]:
        for q, r in enumerate(rules):
            xs = x + (q - 1.5) * w
            ax.bar(xs, M[r], width=w * .92, color=COL[r], label=LAB[r])
            for xi, y in zip(xs, M[r]):
                ax.text(xi, max(y, 0), lab(y), ha='center', va='bottom', fontsize=8, color=INK)
        style(ax, t, sub, fmt)
    axs[1, 0].legend(frameon=False, ncol=2, loc='upper right', fontsize=10)
    fig.suptitle('Unfairness arises when there is little to share — there, each euro of efficiency buys the most fairness',
                 x=.01, ha='left', fontsize=15, fontweight='bold', color=INK)
    fig.text(.01, -.01, f'IEEE 33 · N = 8 · cyclic · 2016/2020/2024 prices pooled · '
             f'{min(days)}–{max(days)} days per season (winter {days[0]}) · medians; losers: mean '
             'share over days', fontsize=10, color=MUTE)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, 'res_season_panel.png')
    T = pd.DataFrame({'days': days, 'gain €': gain, 'losers %': lose,
                      **{f'{LAB[r]} cost ¢': cost[r] for r in rules},
                      **{f'{LAB[r]} eq €': eq[r] for r in rules}}, index=SEASONS)
    print(T.round(3).to_string())


# ── 5c cost of protecting the worst-off: the exact threshold curve ─────────────────────────
def protection_curve(D=None, network='ieee33', n=8, graph='cyclic', affordable=.9):
    """x = share of the max-min protection reached: (min_i u_i - min_i u_v) / (min u_MM - min u_v);
    y = PoF %. Each point of the exact threshold curve is the most welfare any GNE keeps while
    guaranteeing every prosumer at least tau (grid_search.py, k = 0 .. n; k = 0 = nobody loses,
    k = n = the max-min level). Days kept: curve endpoint solved and feasible, S_v > 0.05 EUR."""
    import json
    from panel import STRUCTURES
    grid = np.linspace(0, 1, 101)
    Y, NB, MMp = [], [], []
    base = f'{network}_{n}_{graph}'
    for s in (base, base + '_p2020', base + '_p2024'):
        for f in sorted(STRUCTURES.glob(f'{s}/results/*/fair_gne/1h/fgne_*/result.json')):
            if f.parent.name not in ('fgne_anchors', 'fgne_grid'):
                continue
            L = f.parent.parent / 'fgne_lean' / 'result.json'
            if not L.exists():
                continue
            A = json.loads(f.read_text())
            P = {p['name']: np.array(p['gains']) for p in json.loads(L.read_text())['points']}
            uv = P['SW']
            Sv, mv, mm = uv.sum(), uv.min(), P['MMloss'].min()
            if Sv <= .05 or mm - mv < 1e-3:
                continue
            ok = [c for c in A['curve'] if 'gains' in c and not c.get('failed')
                  and abs(c.get('gap', 0)) < 1e-5 and min(c['gains']) >= c['tau'] - 1e-4]
            k_max = max(int(c['name'].split('_')[1]) for c in A['curve'])
            if not any(c['name'] == f'TW_{k_max}' for c in ok):
                continue
            pts = np.array(sorted([(0., 0.)] + [((min(c['gains']) - mv) / (mm - mv),
                                                 100 * (1 - sum(c['gains']) / Sv)) for c in ok]))
            Y.append(np.interp(grid, pts[:, 0], np.maximum.accumulate(pts[:, 1])))
            NB.append(((P['NBS'].min() - mv) / (mm - mv), 100 * (1 - P['NBS'].sum() / Sv)))
            MMp.append(100 * (1 - P['MMloss'].sum() / Sv))
    Y, NB = np.array(Y), np.array(NB)
    med, lo, hi = np.median(Y, 0), np.quantile(Y, .25, 0), np.quantile(Y, .75, 0)
    fig, ax = plt.subplots(figsize=(8.6, 5.8))
    ka = int(round(affordable * 100))
    ax.axvspan(0, 100 * affordable, color='#f2f4f9', zorder=0)
    ax.fill_between(100 * grid, lo, hi, color='#6f86a6', alpha=.15, lw=0, zorder=2)
    ax.plot(100 * grid, med, c='#6f86a6', lw=3.5, zorder=3)
    ax.plot(0, 0, 'o', ms=11, c=INK, zorder=5)
    ax.annotate('v-GNE', (0, 0), xytext=(10, 8), textcoords='offset points', fontsize=12)
    ax.plot(100 * affordable, med[ka], 'o', ms=12, c='#6f86a6', mec='white', mew=1.5, zorder=5)
    ax.annotate(f'{100 * affordable:.0f} % of the protection\nfor {med[ka]:.1f} % of welfare',
                (100 * affordable, med[ka]), xytext=(-12, 30), textcoords='offset points',
                ha='right', fontsize=11, color=INK,
                arrowprops=dict(arrowstyle='-', color='#6f86a6', lw=1, ls='--'))
    ax.plot(100, med[-1], 'o', ms=12, c='#b06f2e', mec='white', mew=1.5, zorder=5)
    ax.annotate(f'Full max-min protection\n{med[-1]:.1f} % of welfare', (100, med[-1]),
                xytext=(-10, 14), textcoords='offset points', ha='right', fontsize=11.5,
                color='#b06f2e', fontweight='bold')
    nx, ny = np.median(NB, 0)
    ax.text(100 * affordable / 2, hi.max() * .78, 'Affordable fairness', ha='center',
            fontsize=15, fontweight='bold', color=INK)
    ax.text(100 * affordable / 2, hi.max() * .78, '\nlarge gains at low cost', ha='center',
            va='top', fontsize=12, color=MUTE)
    ax.set_xlim(-2, 104)
    ax.set_ylim(-.3, max(hi.max(), med[-1]) * 1.15)
    ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
    ax.set_xlabel('Fairness improvement: share of the max-min protection of the worst-off reached')
    ax.set_ylabel('Economic efficiency sacrifice (PoF)')
    ax.grid(c=GRID, lw=.6)
    title(ax, 'The cost of protecting the worst-off rises steeply at the end',
          f'{network.upper().replace("IEEE", "IEEE ")} · N = {n} · {graph} · {len(Y)} days '
          '(2016/2020/2024) · line: median, band: interquartile range')
    fig.text(.01, -.03, f'Exact curve: most welfare any GNE keeps while every prosumer gets at least '
             f'the given floor. The MM point as computed sits at median {np.median(MMp):.1f} % PoF '
             '(not welfare-maximal at its floor).', fontsize=9, color=MUTE)
    save(fig, f'res_protection_curve_{network}_N{n}.png')
    print(f'days {len(Y)}; median PoF at 25/50/75/90/100 %: '
          f'{[round(float(med[k]), 2) for k in (25, 50, 75, 90, 100)]}; NBS x={nx:.2f} PoF={ny:.2f}; '
          f'MM point PoF median {np.median(MMp):.2f}')


# ── 6 trading topology ──────────────────────────────────────────────────────────────────────
def topology(D):
    G = D[(D.network == 'ieee33') & (D.N == 8)].copy()
    G['key'] = G.price.astype(str) + G.date
    G = G[G.groupby('key').graph.transform('nunique') == 2]
    rules = ['SW_IR', 'KS', 'NBS', 'MM']
    c = [G[(G.rule == r) & (G.graph == 'cyclic')]['eq'].median() for r in rules]
    k = [G[(G.rule == r) & (G.graph == 'knn')]['eq'].median() for r in rules]
    x = np.arange(len(rules))
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.bar(x - .2, c, width=.38, color=BAR, label='Cyclic')
    ax.bar(x + .2, k, width=.38, color=BAR2, label='kNN')
    for xi, a, b in zip(x, c, k):
        ax.text(xi - .2, a, f'{a:.2f}', ha='center', va='bottom', fontsize=10.5)
        ax.text(xi + .2, b, f'{b:.2f}', ha='center', va='bottom', fontsize=10.5)
    ax.set_xticks(x, [LAB[r] for r in rules])
    ax.grid(axis='y', c=GRID, ls='--')
    ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc='upper right', ncol=2)
    n = G[(G.rule == 'NT') & (G.graph == 'cyclic')].shape[0]
    title(ax, 'Sensitivity to trading topology',
          f'Equity improvement · EUR/prosumer/day · IEEE 33 · N = 8 · {n} paired days')
    drop = [100 * (1 - b / a) for a, b in zip(c, k)]
    fig.text(.01, -.03, 'kNN vs cyclic, equity improvement: ' +
             ', '.join(f'{LAB[r]} {-d:+.0f}%' for r, d in zip(rules, drop)) + '.',
             fontsize=10.5, color=INK)
    save(fig, 'res_topology.png')
    print(pd.DataFrame({'cyclic': c, 'knn': k, 'change %': [-d for d in drop]},
                       index=[LAB[r] for r in rules]).round(3).to_string())


# ── 7 GNE choices: rows = PoOs, columns = N, grey = sampled GNE pool ───────────────────────
def gne_pool(network='ieee33', graph='cyclic', n=4):
    """PoF / PoO of every verified sampled GNE (fgne_grid, grid_search.py) against that day's v-GNE."""
    import json
    from panel import STRUCTURES, prices
    s = f'{network}_{n}_{graph}' if graph == 'cyclic' else f'{network}_{n}_{graph}{n // 4}'
    rows = []
    for f in sorted(STRUCTURES.glob(f'{s}/results/*/fair_gne/1h/fgne_grid/result.json')):
        R = json.loads(f.read_text())
        uv = np.array(R['anchors']['SW']['gains'])
        for p in R['points']:
            if p.get('failed') or p.get('is_GNE') is False:
                continue
            m = prices(uv, p['gains'])
            if np.isfinite(m['POF']):
                rows.append(dict(date=R['date'], **m))
    return pd.DataFrame(rows)


def gne_choices(D):
    M, Ns = matched_over_N(D)
    rules = ['SW_IR', 'KS', 'NBS', 'MM']
    OFF = {'SW_IR': ((7, 12), 'left', 'bottom'), 'KS': ((0, -13), 'center', 'top'),
           'NBS': ((9, -1), 'left', 'center'), 'MM': ((9, -1), 'left', 'center')}
    rows = [('PoO_IR', 'PoO — Participation', (-.05, .7)), ('PoO_EQ', 'PoO — Equity', (-.1, 2.0)),
            ('PoO_25', 'PoO — Protection', (-.1, 2.0))]
    pools = {n: gne_pool(n=n) for n in Ns}
    fig, axs = plt.subplots(len(rows), len(Ns), figsize=(4.2 * len(Ns), 3.6 * len(rows)),
                            sharex=True, sharey='row')
    for j, n in enumerate(Ns):
        S, P = M[M.N == n], pools[n]
        for i, (m, ylab, ylim) in enumerate(rows):
            ax = axs[i, j]
            if len(P):
                ax.scatter(100 * P.POF, P[m], s=4, c='#b5b5b5', alpha=.25, lw=0, zorder=1,
                           rasterized=True)
            elif i == 0:
                ax.text(.98, .97, 'GNE pool not computed yet', transform=ax.transAxes,
                        ha='right', va='top', fontsize=9.5, color=MUTE)
            ax.plot(0, 0, 'o', ms=8, c=INK, zorder=4)
            if j == 0:
                ax.annotate('v-GNE', (0, 0), xytext=(8, -4), textcoords='offset points', fontsize=10,
                            va='top')
            for r in rules:
                if (r, n) in SKIP:
                    continue
                a, b = S[S.rule == r].PoF.median(), S[S.rule == r][m].median()
                hollow = r == 'MM' and n == 32
                ax.plot(a, b, 'o', ms=13, mfc='white' if hollow else COL[r], mec=COL[r], mew=2.3,
                        zorder=5)
                if m == 'PoO_IR':          # all rules on one line: stagger labels
                    (dx, dy), ha, va = OFF[r] if r != 'MM' else ((0, 12), 'center', 'bottom')
                else:
                    (dx, dy), ha, va = {'SW_IR': ((-2, 12), 'left', 'bottom'),
                                        'KS': ((9, 2), 'left', 'bottom')}.get(r, OFF[r])
                ax.annotate(LAB[r] + ('*' if hollow else ''), (a, b), xytext=(dx, dy),
                            textcoords='offset points', color=COL[r], fontsize=12,
                            fontweight='bold', ha=ha, va=va, zorder=6)
            ax.set_xlim(-.5, 30)
            ax.set_ylim(*ylim)
            ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
            ax.grid(c=GRID)
            lo, hi = ylim
            ax.plot([1.5, 1.5, 9], [lo + .72 * (hi - lo), lo + .88 * (hi - lo), lo + .88 * (hi - lo)],
                    c='#4f7f52', lw=1.8, zorder=3)
            if j == 0:
                ax.text(10, lo + .88 * (hi - lo), 'Preferred region', color='#4f7f52',
                        fontsize=10, va='center')
                ax.set_ylabel(ylab)
            if i == 0:
                pool = (f'grey: {len(P)} sampled GNEs, {P.date.nunique()} days (2016)'
                        if len(P) else 'grey: –')
                ax.set_title(f'N = {n}', loc='left', fontsize=13, fontweight='bold', color=INK,
                             pad=18)
                ax.text(0, 1.02, pool, transform=ax.transAxes, fontsize=9, color=MUTE)
            if i == len(rows) - 1:
                ax.set_xlabel('Price of Fairness (%)')
    nd = M[M.rule == 'NT'].groupby('N').size().iloc[0]
    fig.suptitle(f'GNE choices · IEEE 33 · cyclic · coloured: median of the selected GNE over the same '
                 f'{nd} days at every N (2016 + 2024 prices) · * MM at N = 32: solver not converged '
                 'on some days · ' + SKIP_NOTE, x=.01, ha='left', fontsize=11, color=MUTE)
    fig.tight_layout(rect=(0, 0, 1, .98))
    save(fig, 'res_gne_choices.png')
    for n, P in pools.items():
        if len(P):
            print(f'N = {n}: pool {len(P)} GNEs on {P.date.nunique()} days; share of pool with '
                  f'PoF < NBS median and PoO_EQ > NBS median: '
                  f'{100 * ((100 * P.POF < M[(M.N == n) & (M.rule == "NBS")].PoF.median()) & (P.PoO_EQ > M[(M.N == n) & (M.rule == "NBS")].PoO_EQ.median())).mean():.1f} %')


def gne_choices_n(D, n=8):
    """One N of gne_choices, the three PoOs side by side (1 x 3)."""
    M, _ = matched_over_N(D)
    S, P = M[M.N == n], gne_pool(n=n)
    rules = ['SW_IR', 'KS', 'NBS', 'MM']
    cols = [('PoO_IR', 'PoO — Participation', (-.05, .7)), ('PoO_EQ', 'PoO — Equity', (-.1, 2.0)),
            ('PoO_25', 'PoO — Protection', (-.1, 2.0))]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    for ax, (m, ylab, ylim) in zip(axs, cols):
        if len(P):
            ax.scatter(100 * P.POF, P[m], s=4, c='#b5b5b5', alpha=.25, lw=0, zorder=1, rasterized=True)
        ax.plot(0, 0, 'o', ms=8, c=INK, zorder=4)
        ax.annotate('v-GNE', (0, 0), xytext=(8, -4), textcoords='offset points', fontsize=10, va='top')
        for r in rules:
            if (r, n) in SKIP:
                continue
            a, b = S[S.rule == r].PoF.median(), S[S.rule == r][m].median()
            ax.plot(a, b, 'o', ms=13, c=COL[r], mec='white', mew=1.5, zorder=5)
            if m == 'PoO_IR':          # all rules on one line: stagger labels
                (dx, dy), ha, va = {'SW_IR': ((-4, 12), 'center', 'bottom'), 'KS': ((0, -13), 'center', 'top'),
                                    'NBS': ((9, -1), 'left', 'center'), 'MM': ((0, 12), 'center', 'bottom')}[r]
            else:
                (dx, dy), ha, va = {'SW_IR': ((10, -2), 'left', 'center'), 'KS': ((0, 11), 'center', 'bottom'),
                                    'NBS': ((9, -1), 'left', 'center'), 'MM': ((9, -1), 'left', 'center')}[r]
            ax.annotate(LAB[r], (a, b), xytext=(dx, dy), textcoords='offset points', color=COL[r],
                        fontsize=12, fontweight='bold', ha=ha, va=va, zorder=6)
        ax.set_xlim(-.5, 30)
        ax.set_ylim(*ylim)
        ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0f}%')
        ax.yaxis.set_major_locator(plt.MultipleLocator(.1 if m == 'PoO_IR' else .5))
        ax.yaxis.set_major_formatter(lambda v, _: f'{v:.1f}')
        ax.grid(c=GRID)
        lo, hi = ylim
        ax.plot([1.5, 1.5, 9], [lo + .72 * (hi - lo), lo + .88 * (hi - lo), lo + .88 * (hi - lo)],
                c='#4f7f52', lw=1.8, zorder=3)
        ax.text(10, lo + .88 * (hi - lo), 'Preferred region', color='#4f7f52', fontsize=10, va='center')
        ax.set_title(ylab, loc='left', fontsize=13, fontweight='bold', color=INK)
        ax.set_xlabel('Price of Fairness (%)')
    nd = S[S.rule == 'NT'].shape[0]
    fig.suptitle(f'GNE choices at N = {n} · IEEE 33 · cyclic · coloured: median of the selected GNE over '
                 f'{nd} days (2016 + 2024) · grey: {len(P)} sampled GNEs, {P.date.nunique()} days (2016)',
                 x=.01, ha='left', fontsize=11, color=MUTE)
    fig.tight_layout(rect=(0, 0, 1, .95))
    save(fig, f'res_gne_choices_N{n}.png')


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    pd.set_option('display.width', 160)
    D = load()
    for f in (price_nbs, price_rules, pof_vs_n, equity_vs_pof, season_bars, season_panel, protection_curve, topology, gne_choices, gne_choices_n):
        print(f'\n== {f.__name__}')
        f(D)
