"""Figures shared by 00_overview_vGNE and 00_overview_fGNE.

Every function takes `sets`, an ordered {label: (day, pros)} dict (panel.load_panel() or
panel.fgne_panel()), and draws one row per set with the y-axis shared within each column, so
rows compare directly (v-GNE vs a fair GNE on the same days, or one set alone).
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

import panel as P


def _has_data(sets, what='figure'):
    if not sets or all(len(d) == 0 for d, _ in sets.values()):
        print(f'no data for this {what} yet (f-GNE batch still running?)')
        return False
    return True


def _rows(sets, ncols, w=3.3, h=3.4, sharey='col', sharex=False):
    fig, axes = plt.subplots(len(sets), ncols, figsize=(w * ncols, h * len(sets)),
                             sharey=sharey, sharex=sharex, squeeze=False)
    return fig, axes


def _rowlabel(ax, label):
    ax.annotate(label, (-0.32, 0.5), xycoords='axes fraction', rotation=90, va='center',
                ha='center', fontsize=11, fontweight='bold', color=P.C['ink'])


def _title(fig, text):
    fig.suptitle(text, x=0.01, ha='left', fontweight='bold')


# ── tables ────────────────────────────────────────────────────────────────────

HEAD = dict(S='S [EUR/d]', S_per_pros='S/N [EUR/d]', TW='TW', B='B', L='L', loss_ratio='L/B',
            loser_frac='loser share', min_gain='min gain', IR='IR days')


def headline(sets, by=('network', 'N')):
    t = pd.concat({k: d.groupby(list(by))[list(HEAD)].mean().rename(columns=HEAD)
                   for k, (d, _) in sets.items()}, names=['set'])
    return (t.style.format('{:.3f}')
            .format('{:.1%}', subset=['TW', 'L/B', 'loser share', 'IR days']))


def effect_table(sets, cols=('S_per_pros', 'L', 'loser_frac', 'min_gain')):
    """Median paired difference for each factor change (same structure-minus-factor, same day)."""
    out = {}
    for k, (D, _) in sets.items():
        rows = []
        for factor, b0, o in [('graph', 'cyclic', 'knn'), ('price', 2016, 2020), ('price', 2016, 2024)]:
            for col in cols:
                d = P.paired(D, factor, b0, o, col)
                if len(d):
                    rows.append(dict(change=f'{factor}: {b0} → {o}', metric=col,
                                     median=d.iloc[:, -1].median(), pairs=len(d)))
        s = D.assign(season=D.season.astype(str))
        for col in cols:
            w = s[s.season == 'winter'].groupby(['network', 'N', 'graph', 'price'])[col].median()
            su = s[s.season == 'summer'].groupby(['network', 'N', 'graph', 'price'])[col].median()
            if len(w) and len(su):
                rows.append(dict(change='season: winter → summer', metric=col,
                                 median=(su - w).median(), pairs=int((su - w).notna().sum())))
        if rows:
            out[k] = pd.DataFrame(rows).pivot(index='change', columns='metric', values='median')
    return pd.concat(out, names=['set']).round(3) if out else pd.DataFrame()


# ── economic gap ──────────────────────────────────────────────────────────────

def gap_grid(sets, x, panel=None, x_order=None, panel_order=None, stat='mean', per_pros=False,
             title='', panel_fmt='{}'):
    """Economic gap bars by `x`, one column per value of `panel`, one row per set."""
    if not _has_data(sets):
        return None
    D0 = next(iter(sets.values()))[0]
    pvals = panel_order or (sorted(D0[panel].unique()) if panel else [None])
    pvals = [p for p in pvals if panel is None or any((d[panel] == p).any() for d, _ in sets.values())]
    if not pvals:
        print('no data for these panels yet')
        return None
    fig, axes = _rows(sets, len(pvals))
    for r, (lab, (D, _)) in enumerate(sets.items()):
        for c, pv in enumerate(pvals):
            ax = axes[r, c]
            sub = D if panel is None else D[D[panel] == pv]
            order = [v for v in (x_order or sorted(D[x].unique())) if v in set(sub[x])]
            if len(sub):
                P.gap_bars(ax, sub, x, order, stat, per_pros)
            if r == 0 and panel:
                ax.set_title(panel_fmt.format(pv), fontsize=10)
            if c:
                ax.set_ylabel('')
            if r == len(sets) - 1:
                ax.set_xlabel(x)
            ax.tick_params(axis='x', labelsize=8)
        if len(sets) > 1:
            _rowlabel(axes[r, 0], lab)
    axes[0, 0].legend(fontsize=8, loc='upper left')
    _title(fig, title)
    fig.tight_layout()
    return fig


def gap_lines(sets, x='N', x_order=None, stat='mean', per_pros=False):
    if not _has_data(sets):
        return None
    fig, axes = _rows(sets, 1, w=6, h=3.6)
    for r, (lab, (D, _)) in enumerate(sets.items()):
        P.gap_lines(axes[r, 0], D, x, x_order or sorted(D[x].unique()), stat, per_pros)
        axes[r, 0].set_title(lab if len(sets) > 1 else 'Economic gains and losses from P2P trading')
    axes[0, 0].legend(fontsize=8)
    axes[-1, 0].set_xlabel(x)
    fig.tight_layout()
    return fig


# ── trends over N ─────────────────────────────────────────────────────────────

TREND = [('TW', 'Total welfare TW', 100, '%'), ('S_per_pros', 'Gain per prosumer', 1, 'EUR/day'),
         ('loser_frac', 'Share of prosumers losing', 100, '%'),
         ('min_gain', 'Worst-off gain', 1, 'EUR/day')]


def trend_grid(sets, specs=TREND, color_by='network', x='N', x_order=None):
    if not _has_data(sets):
        return None
    fig, axes = _rows(sets, len(specs), w=3.8, h=3.4)
    for r, (lab, (D, _)) in enumerate(sets.items()):
        xs = x_order or sorted(D[x].unique())
        for c, (col, t, sc, unit) in enumerate(specs):
            ax = axes[r, c]
            for v in [v for v in P.COLOR[color_by] if v in set(D[color_by])]:
                P.iqr_line(ax, D[D[color_by] == v], x, col, P.COLOR[color_by][v], str(v), sc, xs)
            if r == 0:
                ax.set_title(t, fontsize=10)
            ax.set_ylabel(unit if c == 0 or unit != specs[c - 1][3] else '')
            if col in ('min_gain', 'S_per_pros'):
                ax.axhline(0, color=P.C['ink2'], lw=.8)
            if r == len(sets) - 1:
                ax.set_xlabel(x)
        if len(sets) > 1:
            _rowlabel(axes[r, 0], lab)
    axes[0, 0].legend(fontsize=8)
    _title(fig, 'Median and interquartile range over days')
    fig.tight_layout()
    return fig


# ── seasonality ───────────────────────────────────────────────────────────────

def seasonality(sets, Ns=None):
    if not _has_data(sets):
        return None
    fig, axes = _rows(sets, 3, w=4.6, h=3.4, sharex=True)
    for r, (lab, (D, _)) in enumerate(sets.items()):
        m = D.assign(Lpp=D.L / D.N)
        for n in Ns or sorted(D.N.unique()):
            s = m[m.N == n].groupby('month')
            if not len(s):
                continue
            axes[r, 0].plot(s['S_per_pros'].median(), 'o-', color=P.COLOR['N'][n], label=f'N={n}')
            axes[r, 1].plot(s['Lpp'].median(), 'o-', color=P.COLOR['N'][n])
            axes[r, 2].plot(100 * s['loser_frac'].mean(), 'o-', color=P.COLOR['N'][n])
        for c, (t, u) in enumerate([('Net gain per prosumer', 'EUR/day (median)'),
                                    ('Losses per prosumer', 'EUR/day (median)'),
                                    ('Share of prosumers losing', '% (mean)')]):
            ax = axes[r, c]
            if r == 0:
                ax.set_title(t, fontsize=10)
            ax.set_ylabel(u)
            ax.set_xticks(range(1, 13), list('JFMAMJJASOND'))
        if len(sets) > 1:
            _rowlabel(axes[r, 0], lab)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    return fig


# ── paired factor effects ─────────────────────────────────────────────────────

PAIRED = [('S_per_pros', 'Δ gain per prosumer [EUR/day]', 1), ('L', 'Δ losses L [EUR/day]', 1),
          ('loser_frac', 'Δ loser share [pp]', 100)]


def paired_grid(sets, factor, base, others, cols=PAIRED):
    if not _has_data(sets):
        return None
    fig, axes = _rows(sets, len(cols), w=4.8, h=3.4)
    for r, (lab, (D, _)) in enumerate(sets.items()):
        for c, (col, t, sc) in enumerate(cols):
            ax = axes[r, c]
            data, labels, colors = [], [], []
            for o in others:
                d = P.paired(D, factor, base, o, col)
                for n in sorted(d['N'].unique()):
                    data.append(d.loc[d['N'] == n, d.columns[-1]] * sc)
                    labels.append(f'{o}\nN={n}' if len(others) > 1 else f'N={n}')
                    colors.append(P.COLOR[factor][o])
            if data:
                bp = ax.boxplot(data, patch_artist=True, showfliers=False, widths=.6)
                for b, cc in zip(bp['boxes'], colors):
                    b.set(facecolor=cc, alpha=.35, edgecolor=cc)
                for med in bp['medians']:
                    med.set(color=P.C['ink'], lw=1.5)
                ax.set_xticks(range(1, len(labels) + 1), labels, fontsize=8)
            ax.axhline(0, color=P.C['ink2'], lw=.8)
            if r == 0:
                ax.set_title(t, fontsize=10)
        if len(sets) > 1:
            _rowlabel(axes[r, 0], lab)
    _title(fig, f'Paired effect of {factor}: ' + ', '.join(f'{o} − {base}' for o in others))
    fig.tight_layout()
    return fig


# ── who loses ─────────────────────────────────────────────────────────────────

def who_loses(sets, Ns=None):
    if not _has_data(sets):
        return (None, None)
    fig, axes = _rows(sets, 2, w=6.5, h=.55 * 7 + 1, sharey=True)
    order = None
    tabs = {}
    for r, (lab, (_, Q)) in enumerate(sets.items()):
        t = (Q.assign(lose=Q.gain < -P.TOL).groupby(['devices', 'N'])
              .agg(mean_gain=('gain', 'mean'), lose_share=('lose', 'mean')).reset_index())
        tabs[lab] = t
        if order is None:
            order = list(t.groupby('devices')['mean_gain'].mean().sort_values().index)
        ns = Ns or sorted(Q.N.unique())
        for j, n in enumerate(ns):
            tt = t[t.N == n].set_index('devices').reindex(order)
            y = np.arange(len(order)) + (j - (len(ns) - 1) / 2) * .18
            axes[r, 0].barh(y, tt['mean_gain'], .18, color=P.COLOR['N'][n], label=f'N={n}')
            axes[r, 1].barh(y, 100 * tt['lose_share'], .18, color=P.COLOR['N'][n])
        axes[r, 0].set_yticks(range(len(order)), order)
        axes[r, 0].axvline(0, color=P.C['ink2'], lw=.8)
        axes[r, 1].set_xlim(0, 100)
        if r == 0:
            axes[r, 0].set_title('Mean gain per prosumer-day [EUR]', fontsize=10)
            axes[r, 1].set_title('Share of days the prosumer loses [%]', fontsize=10)
        if len(sets) > 1:
            axes[r, 0].annotate(lab, (0, 1.02), xycoords='axes fraction', fontweight='bold')
    axes[0, 1].legend(*axes[0, 0].get_legend_handles_labels(), fontsize=8, loc='lower right')
    fig.tight_layout()
    tab = pd.concat({k: v.pivot(index='devices', columns='N', values='lose_share').reindex(order)
                     for k, v in tabs.items()}, names=['set'])
    return fig, tab


def individual(sets, network, N):
    """Per-prosumer gain distribution of one structure; one column per set, same order."""
    if not _has_data(sets):
        return None
    fig, axes = plt.subplots(1, len(sets), figsize=(5.2 * len(sets), .3 * N + 1.8), sharey=True,
                             sharex=True, squeeze=False)
    order_i = None
    for c, (lab, (_, Q)) in enumerate(sets.items()):
        sub = Q[(Q.network == network) & (Q.N == N)]
        if sub.empty:
            continue
        names = sub.groupby('i')['name'].first()
        if order_i is None:
            order_i = list(sub.groupby('i')['gain'].mean().sort_values().index)
        ax = axes[0, c]
        for pos, i in enumerate(order_i):
            g = sub.loc[sub.i == i, 'gain']
            col = P.COLOR['gain'] if g.mean() >= 0 else P.COLOR['loss']
            ax.boxplot(g, positions=[pos], vert=False, widths=.55, patch_artist=True,
                       showfliers=False, boxprops=dict(facecolor=col, alpha=.3, edgecolor=col),
                       medianprops=dict(color=col))
            ax.scatter(g.mean(), pos, marker='D', s=16, color=col, zorder=4)
        ax.axvline(0, color=P.C['ink'], ls='--', lw=.8)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel(f'gain [EUR/day] over {sub.date.nunique()} days')
        ax.set_yticks(range(len(order_i)), [f'P{i + 1} {names[i]}' for i in order_i], fontsize=8)
    _title(fig, f'Individual gains: {network}, N = {N}')
    fig.tight_layout()
    return fig


# ── fairness indicators, heatmap ──────────────────────────────────────────────

FAIR = {'JI_J': "Jain's index on costs JI(J)", 'top_share': 'gain share of top 25 % winners',
        'loss_ratio': 'L/B', 'd_min': 'worst proportional saving'}


def fairness_lines(sets, cols=('JI_J', 'top_share', 'loss_ratio')):
    if not _has_data(sets):
        return (None, None)
    fig, axes = _rows(sets, len(cols), w=4.3, h=3.3)
    for r, (lab, (D, _)) in enumerate(sets.items()):
        xs = sorted(D.N.unique())
        for c, col in enumerate(cols):
            for net in [n for n in P.NETWORKS if n in set(D.network)]:
                P.iqr_line(axes[r, c], D[D.network == net], 'N', col, P.COLOR['network'][net],
                           net, 1, xs)
            if r == 0:
                axes[r, c].set_title(FAIR[col], fontsize=10)
        if len(sets) > 1:
            _rowlabel(axes[r, 0], lab)
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    table = pd.concat({k: d.groupby('N')[list(FAIR)].median().rename(columns=FAIR).T
                       for k, (d, _) in sets.items()}, names=['set']).round(3)
    return fig, table


def heatmap(sets, value='loser_frac'):
    if not _has_data(sets):
        return None
    D0 = next(iter(sets.values()))[0]
    nrows = D0.groupby(['network', 'N']).ngroups
    fig, axes = plt.subplots(len(sets), 1, figsize=(14, (.32 * nrows + 1) * len(sets)),
                             squeeze=False)
    allv = pd.concat([d[value] for d, _ in sets.values()])
    vmin, vmax = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
    for r, (lab, (D, _)) in enumerate(sets.items()):
        pv = D.pivot_table(index=['network', 'N'], columns='didx', values=value)
        pv = pv.reindex(columns=range(36))
        ax = axes[r, 0]
        im = ax.imshow(pv.values, aspect='auto', interpolation='nearest', vmin=vmin, vmax=vmax,
                       cmap='Reds' if value in ('loser_frac', 'L', 'loss_ratio') else 'viridis')
        ax.set_yticks(range(len(pv)), [f'{a} N={b}' for a, b in pv.index], fontsize=8)
        ax.set_xticks(range(1, 36, 3), list('JFMAMJJASOND'))
        ax.grid(False)
        ax.set_title(f'{lab}: {value} per analysis day' if len(sets) > 1 else f'{value} per analysis day',
                     fontsize=10)
        fig.colorbar(im, ax=ax, pad=.01)
    fig.tight_layout()
    return fig


# ── v-GNE only (needs schedules): trade volume and network use ────────────────

def trade_network(D):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    xs = sorted(D.N.unique())
    for net in [n for n in P.NETWORKS if n in set(D.network)]:
        s = D[D.network == net]
        axes[0].scatter(s.trade_kwh / s.N, s.S_per_pros, s=8, alpha=.5,
                        color=P.COLOR['network'][net], label=net)
        P.iqr_line(axes[1], s, 'N', 'max_loading', P.COLOR['network'][net], net, 100, xs)
        P.iqr_line(axes[2], s, 'N', 'trade_kwh', P.COLOR['network'][net], net, 1, xs)
    axes[0].set_xlabel('traded kWh per prosumer'); axes[0].set_ylabel('gain per prosumer [EUR/day]')
    axes[0].set_title('Trade volume vs gain'); axes[0].legend(fontsize=8, markerscale=2)
    axes[1].set_title('Max line loading [% of rating]'); axes[1].set_xlabel('prosumers N')
    axes[2].set_title('Traded energy [kWh/day]'); axes[2].set_xlabel('prosumers N')
    fig.tight_layout()
    return fig


def show(obj):
    """Display a figure or (figure, table) pair."""
    if isinstance(obj, tuple):
        plt.show()
        display(obj[1])
    else:
        plt.show()
