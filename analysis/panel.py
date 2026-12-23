"""Shared data layer for the analysis notebooks.

load_panel()   one row per (structure, day) and one row per (structure, day, prosumer),
               read from structures/<s>/results/<date>/{centralized,no_trade,distributed}.json
               and cached in analysis/_cache/panel.pkl (delete it or pass refresh=True after
               new batch runs).
load_fgne()    every structures/<s>/results/<date>/fair_gne/<res>/fgne/result.json
               (run_fgne.py output), one row per selected point, with PoF / PoO.

Definitions (all on the evaluated 24 h, EUR/day, J = cost_eval of prosumer.py):
    gain_i = J_i(no trade) - J_i(x)            individual gain vs disagreement point
    S      = sum_i gain_i                      total gain (absolute TW)
    TW     = S / sum_i J_i(no trade)           relative total welfare (metrics.tw)
    B      = sum_i max(gain_i, 0)              gains of winners
    L      = sum_i max(-gain_i, 0)             losses of losers      (S = B - L)
    d_i    = gain_i / |J_i(no trade)|          proportional saving (metrics.savings)
"""
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (ROOT, ROOT / 'strategic_GNE_selection'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

os.environ.setdefault('P2P_RESULTS', 'structures')      # first campaign (dates, folder)
STRUCTURES = ROOT / os.environ['P2P_RESULTS']
CACHE = HERE / '_cache' / 'panel.pkl'
FIGS = HERE / 'figures'

NETWORKS = ['ieee33', 'lv3', 'lv5', 'lv6']
NETWORK_LABEL = {'ieee33': 'IEEE33 (MV, 12.66 kV)', 'lv3': 'SimBench LV3 (rural)',
                 'lv5': 'SimBench LV5 (semi-urban)', 'lv6': 'SimBench LV6 (urban)'}
POPULATIONS = [4, 8, 16, 32]
GRAPHS = ['cyclic', 'knn']
PRICE_YEARS = [2016, 2020, 2024]
SEASONS = ['winter', 'spring', 'summer', 'autumn']
SEASON_OF_MONTH = {12: 'winter', 1: 'winter', 2: 'winter', 3: 'spring', 4: 'spring',
                   5: 'spring', 6: 'summer', 7: 'summer', 8: 'summer', 9: 'autumn',
                   10: 'autumn', 11: 'autumn'}
TOL = 1e-6          # EUR; |gain| below this counts as neutral
RES_H = 0.5         # batch resolution (batch_main.SETTINGS)
T_EVAL = int(24 / RES_H)

_NAME = re.compile(r'^(?P<network>[a-z]+\d*)_(?P<N>\d+)_(?P<graph>cyclic|knn(?P<k>\d+))'
                   r'(?:_p(?P<price>\d{4}))?$')

# ── colours: fixed per entity, never by rank (dataviz reference palette, light mode) ──
C = dict(blue='#257de0', orange='#f47230', aqua='#00b894', yellow='#f2a600',
         magenta='#ee7fac', green='#008a17', violet='#6a4ce2', red='#ec4647',
         grey='#8a8f96', ink='#191919', ink2='#666666')
COLOR = {
    'network': dict(zip(NETWORKS, [C['blue'], C['orange'], C['aqua'], C['violet']])),
    'N': {4: '#9cc3f0', 8: '#5a9be6', 16: '#257de0', 32: '#11498c'},   # sequential (one hue)
    'graph': {'cyclic': C['blue'], 'knn': C['orange']},
    'price': {2016: C['blue'], 2020: C['orange'], 2024: C['aqua']},
    'season': {'winter': C['blue'], 'spring': C['green'], 'summer': C['yellow'],
               'autumn': C['orange']},
    'gain': C['green'], 'loss': C['red'],
}


def parse_structure(name):
    m = _NAME.match(name)
    if not m:
        return None
    return dict(structure=name, network=m['network'], N=int(m['N']),
                graph='cyclic' if m['graph'] == 'cyclic' else 'knn',
                k=int(m['k']) if m['k'] else None, price=int(m['price'] or 2016))


def population(network, N):
    """Prosumer definitions of a structure (populations/*.py)."""
    from importlib import import_module
    mod = import_module('populations.' + ('ieee33' if network == 'ieee33' else f'simbench_{network}'))
    return mod._PROSUMER_SCENARIOS[N]


def _type_flags(p):
    return dict(name=p['name'], bus=p['bus'], pv=bool(p.get('pv_capacity_kwp', 0) > 0),
                bess=bool(p.get('bess_kwh', 0) > 0), hp=bool(p.get('has_hp')),
                ev=p.get('ev_type') or 'none',
                devices='+'.join(x for x, on in (('PV', p.get('pv_capacity_kwp', 0) > 0),
                                                 ('BESS', p.get('bess_kwh', 0) > 0),
                                                 ('HP', p.get('has_hp')),
                                                 ('EV', p.get('ev_type'))) if on) or 'none')


def _read_day(args):
    meta, date_dir = args
    c_path, nt_path = date_dir / 'centralized.json', date_dir / 'no_trade.json'
    if not (c_path.exists() and nt_path.exists()):
        return None
    c = json.loads(c_path.read_text())
    J = np.asarray(c['costs'], float)
    Jnt = np.asarray(json.loads(nt_path.read_text())['J_nt'], float)
    g = Jnt - J
    N = len(J)
    # trades: q_ij [kW] per step; reciprocity q_ij = -q_ji, so each exchange appears twice
    vol = 0.0
    tr_i = np.zeros(N)
    for key, q in c.get('trades', {}).items():
        ij, t = key.split('@')
        if int(t) >= T_EVAL:
            continue
        i = int(ij.split('->')[0])
        vol += abs(q)
        tr_i[i] += abs(q) * RES_H
    vol *= 0.5 * RES_H                                 # kWh exchanged (each counted once)
    buy = np.asarray(c['buy'], float)[:, :T_EVAL].sum() * RES_H
    sell = np.asarray(c['sell'], float)[:, :T_EVAL].sum() * RES_H
    net = c.get('network', {})
    lim = net.get('line_limit_mva') or np.nan
    load = [v for k, v in net.get('apparent_mva', {}).items()
            if int(k.strip('()').split(',')[-1]) < T_EVAL]
    admm = np.nan
    if (date_dir / 'distributed.json').exists():
        Jd = np.asarray(json.loads((date_dir / 'distributed.json').read_text())['costs'], float)
        admm = float(np.abs(Jd - J).max())
    day = dict(**meta, date=date_dir.name, **day_metrics(J, Jnt),
               trade_kwh=vol, import_kwh=buy, export_kwh=sell,
               max_loading=float(max(load) / lim) if load and lim == lim else np.nan,
               congestion=bool(net.get('any_congestion', False)),
               voltage_violation=bool(net.get('any_voltage_violation', False)),
               admm_max_dev=admm)
    pros = [dict(structure=meta['structure'], date=date_dir.name, i=i, J=J[i], J_nt=Jnt[i],
                 gain=g[i], d=g[i] / (abs(Jnt[i]) if abs(Jnt[i]) > 1e-9 else 1.0),
                 traded_kwh=tr_i[i]) for i in range(N)]
    return day, pros


def day_metrics(J, Jnt):
    """Per-day metrics of one allocation (costs J) against the no-trade costs Jnt."""
    J, Jnt = np.asarray(J, float), np.asarray(Jnt, float)
    g = Jnt - J
    N = len(J)
    d = g / np.where(np.abs(Jnt) > 1e-9, np.abs(Jnt), 1.0)
    pos = g[g > 0]
    return dict(
        Jnt_sum=Jnt.sum(), J_sum=J.sum(), S=g.sum(),
        TW=g.sum() / Jnt.sum() if Jnt.sum() > 1e-9 else np.nan,
        B=np.clip(g, 0, None).sum(), L=np.clip(-g, 0, None).sum(),
        n_losers=int((g < -TOL).sum()), n_winners=int((g > TOL).sum()),
        min_gain=g.min(), max_gain=g.max(), d_min=d.min(), d_mean=d.mean(),
        IR=bool((g >= -TOL).all()),
        geo_gain=float(np.exp(np.log(g).mean())) if (g > 0).all() else 0.0,
        JI_J=float(J.sum() ** 2 / (N * (J ** 2).sum())) if (J ** 2).sum() > 1e-12 else np.nan,
        Var_J=float(np.var(J)),
        top_share=float(np.sort(pos)[::-1][:max(1, N // 4)].sum() / pos.sum()) if len(pos) else np.nan,
        **fairness_measures(g))


# ── evaluation framework: one efficiency measure, three fairness dimensions ──────────────
#   utilities u_i = J_i(x_bar) - J_i(x) (saving against no trading), s = SYSTEM / N with
#   SYSTEM = sum_i u_i(x_v) (the v-GNE). POF: Bertsimas, Farias & Trichakis (2011), Sec. 2.2.
#   PoO: fairness given up by choosing the v-GNE instead of x_f, per dimension (own definition).

def fairness_measures(u):
    """F_IR: share with u_i >= 0 (participation); sigma_u: std of utilities, 1/N (equity);
    Q25: mean utility of the lowest N/4 (protection). Utilities in EUR."""
    u = np.asarray(u, float)
    n = max(1, len(u) // 4)
    return dict(F_IR=float((u >= -TOL).mean()), sigma_u=float(u.std()),
                Q25=float(np.sort(u)[:n].mean()))


def prices(u_v, u_f, s_min=0.05):
    """POF and the three PoO of allocation u_f against the v-GNE u_v (positive = fairness the
    v-GNE gives up). NaN when SYSTEM = sum(u_v) <= s_min EUR (ratios meaningless)."""
    u_v, u_f = np.asarray(u_v, float), np.asarray(u_f, float)
    system = u_v.sum()
    if system <= s_min:
        return dict(POF=np.nan, PoO_IR=np.nan, PoO_EQ=np.nan, PoO_25=np.nan, s=system / len(u_v))
    s = system / len(u_v)
    fv, ff = fairness_measures(u_v), fairness_measures(u_f)
    return dict(POF=1 - u_f.sum() / system, PoO_IR=ff['F_IR'] - fv['F_IR'],
                PoO_EQ=(fv['sigma_u'] - ff['sigma_u']) / s, PoO_25=(ff['Q25'] - fv['Q25']) / s,
                s=s)


def _finish(day, pros):
    """Calendar, derived columns and prosumer attributes (shared by batch and f-GNE panels)."""
    import config
    day['date'] = pd.to_datetime(day['date'])
    day['month'] = day['date'].dt.month
    day['season'] = pd.Categorical(day['month'].map(SEASON_OF_MONTH), SEASONS, ordered=True)
    # day index 0..35 aligns the per-network shifted dates (config.DATE_OFFSET_DAYS)
    idx = {(n, pd.Timestamp(x)): k for n in day['network'].unique()
           for k, x in enumerate(config.analysis_dates(n))}
    day['didx'] = [idx.get((n, t), -1) for n, t in zip(day['network'], day['date'])]
    day['S_per_pros'] = day['S'] / day['N']
    day['loser_frac'] = day['n_losers'] / day['N']
    day['loss_ratio'] = day['L'] / day['B'].where(day['B'] > TOL)
    pros['date'] = pd.to_datetime(pros['date'])
    pros = pros.merge(day[['structure', 'date', 'network', 'N', 'graph', 'price', 'month',
                           'season', 'didx']], on=['structure', 'date'])
    attrs = []
    for (net, N) in pros[['network', 'N']].drop_duplicates().itertuples(index=False):
        for i, p in enumerate(population(net, N)):
            attrs.append(dict(network=net, N=N, i=i, **_type_flags(p)))
    pros = pros.merge(pd.DataFrame(attrs), on=['network', 'N', 'i'], how='left')
    return day, pros


def load_panel(refresh=False, workers=None):
    """(day, pros) DataFrames for every structure under structures/."""
    if CACHE.exists() and not refresh:
        day, pros = pd.read_pickle(CACHE)
        return day, pros
    jobs = []
    for s in sorted(STRUCTURES.iterdir()):
        meta = parse_structure(s.name)
        if meta is None or not (s / 'results').is_dir():
            continue
        for d in sorted((s / 'results').iterdir()):
            if d.is_dir() and d.name.startswith('2016-') and not (d / 'infeasible.json').exists():
                jobs.append((meta, d))
    with ProcessPoolExecutor(max_workers=workers or max(1, (os.cpu_count() or 2) - 1)) as ex:
        out = [r for r in ex.map(_read_day, jobs, chunksize=8) if r is not None]
    day = pd.DataFrame([r[0] for r in out])
    pros = pd.DataFrame([p for r in out for p in r[1]])
    day, pros = _finish(day, pros)
    CACHE.parent.mkdir(exist_ok=True)
    pd.to_pickle((day, pros), CACHE)
    return day, pros


def select(df, network=None, N=None, graph=None, price=None, season=None):
    """Filter by scalar or list for each factor (None = all)."""
    m = pd.Series(True, index=df.index)
    for col, val in (('network', network), ('N', N), ('graph', graph), ('price', price),
                     ('season', season)):
        if val is not None:
            m &= df[col].isin(val if isinstance(val, (list, tuple, set)) else [val])
    return df[m]


def paired(day, factor, base, other, value, keys=('network', 'N', 'graph', 'price', 'didx')):
    """Paired difference value(other) - value(base) on identical (structure-minus-factor, day)."""
    keys = [k for k in keys if k != factor]
    a = day[day[factor] == base].set_index(keys)[value]
    b = day[day[factor] == other].set_index(keys)[value]
    return (b - a).dropna().rename(f'{value}: {other} - {base}').reset_index()


# ── f-GNE results (run_fgne.py) ───────────────────────────────────────────────

def load_fgne():
    """One row per selected point of every run_fgne result.json found.

    PoF(x)  = 1 - S(x) / S(x_SW)                      Bertsimas et al. (2011), on gains
    PoO_F   = 1 - max(F(x_SW), 0) / F(x_F)           earlier definition with F >= 0 so the
              ratio keeps its meaning: NBS -> geometric-mean gain (0 if anyone loses, Nash
              product convention), MMloss -> min gain, MM -> reduction of the highest cost,
              PoO_MM = (max J(x_SW) - max J(x_MM)) / max J(x_SW). PoO = 1 means x_SW leaves
              someone below no trade. fair_gain = F(x_F) - F(x_SW) in EUR is the unclipped version.

    Evaluation framework (prices(), fairness_measures()): POF, PoO_IR, PoO_EQ, PoO_25 against the
    run's SW point, and the levels F_IR, sigma_u, Q25. Every run also gets a synthetic point
    'NT' (no trading, all gains 0) as a sanity comparison: POF = 1, PoO_IR = 1 - F_IR(SW),
    PoO_EQ = sigma(SW)/s, PoO_25 = -Q25(SW)/s.
    """
    rows, files = [], sorted(f for d in ('fgne', 'fgne_lean')
                              for f in STRUCTURES.glob(f'*/results/*/fair_gne/*/{d}/result.json'))
    for f in files:
        R = json.loads(f.read_text())
        meta = parse_structure(R['structure']) or {}
        pts = {p['name']: p for p in R['points']}
        samp = np.array([s['gains'] for s in R['samples']]) if R['samples'] else None
        for p in R['points']:
            tag = '_a' + p['name'].split('_a')[1] if '_a' in p['name'] else ''
            base = p['name'].split('_a')[0]
            sw = pts['SW' + tag]
            g, gsw = np.array(p['gains']), np.array(sw['gains'])
            a = np.ones(len(g)); a[0] = p['a1']
            F = {'NBS': lambda x: float(np.exp(np.log(x).mean())) if (x > 0).all() else 0.0,
                 'MM': lambda x: -float((a * (np.array(R['Jbar']) - x)).max()),
                 'MMloss': lambda x: float((a * x).min()),
                 'SW': lambda x: float(x.sum())}[base]
            f_x, f_sw = F(g), F(gsw)
            rows.append(dict(
                **meta, date=R['date'], res=R['res'], mode=R.get('mode', 'full'), point=base,
                a1=p['a1'],
                S=g.sum(), min_gain=g.min(), gains=g, J=np.array(p['J']),
                B=float(np.clip(g, 0, None).sum()), L=float(np.clip(-g, 0, None).sum()),
                S_sw=float(gsw.sum()), L_sw=float(np.clip(-gsw, 0, None).sum()),
                Jbar=np.array(R['Jbar']), IR=bool((g >= -TOL).all()),
                n_losers=int((g < -TOL).sum()),
                PoF=1 - g.sum() / gsw.sum() if abs(gsw.sum()) > 1e-9 else np.nan,
                PoO=(np.nan if base == 'SW' else
                     (f_x - f_sw) / -f_sw if base == 'MM' else
                     1 - max(f_sw, 0.0) / f_x if f_x > 1e-12 else np.nan),
                fair_gain=f_x - f_sw,
                is_GNE=p['verification']['is_GNE'], br_gap=p['verification']['max_br_gain_eur'],
                mm_gap=p.get('mm_certified_gap'), nbs_gap=p.get('nbs_certified_gap'),
                seconds=p.get('seconds'), total_seconds=R['total_seconds'],
                samples_min_S=float(samp.sum(1).min()) if samp is not None else np.nan,
                samples_max_S=float(samp.sum(1).max()) if samp is not None else np.nan,
                samples_GNE=f"{sum(s['is_GNE'] for s in R['samples'])}/{len(R['samples'])}",
                path=str(f), **prices(gsw, g), **fairness_measures(g)))
        if 'SW' in pts:                       # no-trading comparison point
            gsw = np.array(pts['SW']['gains'])
            g0 = np.zeros_like(gsw)
            rows.append(dict(
                **meta, date=R['date'], res=R['res'], mode=R.get('mode', 'full'), point='NT',
                a1=1.0, S=0.0, min_gain=0.0, gains=g0, J=np.array(R['Jbar']), B=0.0, L=0.0,
                S_sw=float(gsw.sum()), L_sw=float(np.clip(-gsw, 0, None).sum()),
                Jbar=np.array(R['Jbar']), IR=True, n_losers=0,
                PoF=1.0 if abs(gsw.sum()) > 1e-9 else np.nan, PoO=np.nan, fair_gain=np.nan,
                is_GNE=False, br_gap=np.nan, path=str(f), total_seconds=R['total_seconds'],
                **prices(gsw, g0), **fairness_measures(g0)))
    F = pd.DataFrame(rows)
    if len(F):
        F['month'] = pd.to_datetime(F['date']).dt.month
        F['season'] = pd.Categorical(F['month'].map(SEASON_OF_MONTH), SEASONS, ordered=True)
        F['S_per_pros'] = F['S'] / F['N']
    return F


def fgne_panel(points=('SW', 'NBS', 'MMloss'), mode='lean', res='1h', a1=1.0):
    """{point: (day, pros)} from the f-GNE runs, same columns as load_panel() (no trade /
    network columns). All points share the same days, so rows compare one-to-one.

    'v-GNE (batch)' in `points` adds the batch result restricted to the same days (48 h
    horizon with lookahead, 30 min; see STATUS.md).
    """
    rows = {p: ([], []) for p in points}
    files = sorted(STRUCTURES.glob(f"*/results/*/fair_gne/{res}/{'fgne_lean' if mode == 'lean' else 'fgne'}/result.json"))
    for f in files:
        R = json.loads(f.read_text())
        meta = parse_structure(R['structure'])
        Jnt = np.array(R['Jbar'])
        for p in R['points']:
            if p['a1'] != a1 or p['name'].split('_a')[0] not in rows or not p['verification']['is_GNE']:
                continue
            J = np.array(p['J'])
            dl, pl = rows[p['name'].split('_a')[0]]
            dl.append(dict(**meta, date=R['date'], **day_metrics(J, Jnt)))
            pl.extend(dict(structure=meta['structure'], date=R['date'], i=i, J=J[i], J_nt=Jnt[i],
                           gain=Jnt[i] - J[i],
                           d=(Jnt[i] - J[i]) / (abs(Jnt[i]) if abs(Jnt[i]) > 1e-9 else 1.0))
                      for i in range(len(J)))
    out = {p: _finish(pd.DataFrame(d), pd.DataFrame(q)) for p, (d, q) in rows.items() if d}
    if 'v-GNE (batch)' in points and out:
        day, pros = load_panel()
        keys = pd.concat([v[0][['structure', 'date']] for v in out.values()]).drop_duplicates()
        out['v-GNE (batch)'] = (day.merge(keys), pros.merge(keys))
    # keep only days present for every point
    if len(out) > 1:
        common = None
        for d, _ in out.values():
            k = set(zip(d.structure, d.date))
            common = k if common is None else common & k
        out = {p: (d[[x in common for x in zip(d.structure, d.date)]],
                   q[[x in common for x in zip(q.structure, q.date)]]) for p, (d, q) in out.items()}
    return {p: out[p] for p in points if p in out}


# ── figure helpers ────────────────────────────────────────────────────────────

def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        'figure.dpi': 110, 'savefig.dpi': 200, 'font.size': 10, 'axes.titlesize': 11,
        'axes.titleweight': 'bold', 'axes.titlelocation': 'left',
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': '#b5b9be', 'axes.labelcolor': C['ink'], 'xtick.color': C['ink2'],
        'ytick.color': C['ink2'], 'axes.grid': True, 'grid.color': '#e8e8e8',
        'grid.linewidth': 0.8, 'axes.axisbelow': True, 'legend.frameon': False,
        'lines.linewidth': 2, 'lines.markersize': 6,
    })


def save(fig, name, enabled=False, sub='', ext='png'):
    """Export one figure on demand (off by default: figures live in the notebooks)."""
    if not enabled or fig is None:
        return
    out = FIGS / sub
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f'{name}.{ext}', bbox_inches='tight')


def iqr_line(ax, frame, x, y, color, label=None, scale=1.0, xs=None, marker='o', offset=0.0):
    """Median line with 25-75 % band of `y` grouped by `x`."""
    g = frame.groupby(x, observed=True)[y]
    xs = xs if xs is not None else sorted(frame[x].unique())
    med = g.median().reindex(xs) * scale
    lo, hi = g.quantile(.25).reindex(xs) * scale, g.quantile(.75).reindex(xs) * scale
    pos = np.arange(len(xs)) + offset
    ax.fill_between(pos, lo, hi, color=color, alpha=.15, lw=0)
    ax.plot(pos, med, marker=marker, color=color, label=label)
    ax.set_xticks(np.arange(len(xs)), [str(v) for v in xs])
    return med


# ── economic gap (winners' gains B vs losers' losses L, net S = B - L) ─────────

def gap_table(frame, by, order=None, stat='mean', per_pros=False):
    v = frame.assign(**{c: frame[c] / (frame['N'] if per_pros else 1) for c in ('B', 'L', 'S')})
    g = v.groupby(by, observed=True)[['B', 'L', 'S']].agg(stat)
    g['L/B'] = g['L'] / g['B']
    g['days'] = v.groupby(by, observed=True).size()
    return g.reindex(order) if order is not None else g


def gap_bars(ax, frame, by, order=None, stat='mean', per_pros=False, annotate=True, width=.62):
    """Diverging bars: B up (green), L down (red), net S as a diamond. Means add up (S = B - L)."""
    g = gap_table(frame, by, order, stat, per_pros)
    x = np.arange(len(g))
    ax.bar(x, g['B'], width, color=COLOR['gain'], alpha=.85, label="winners' gains B")
    ax.bar(x, -g['L'], width, color=COLOR['loss'], alpha=.85, label="losers' losses L")
    ax.scatter(x, g['S'], marker='D', s=36, color=C['ink'], zorder=4, label='net S = B − L')
    ax.axhline(0, color=C['ink2'], lw=.8)
    ax.set_xticks(x, [str(i) for i in g.index])
    if annotate:
        lo = (-g['L']).min()
        for xi, (l, r) in enumerate(zip(g['L'], g['L/B'])):
            if r == r:
                ax.annotate(f'{100 * r:.0f}%', (xi, -l), xytext=(0, -11), textcoords='offset points',
                            ha='center', fontsize=8, color=C['ink2'])
        ax.plot([0], [lo * 1.3 - 0.02 * g['B'].max()], alpha=0)   # room for labels, keeps autoscale
    ax.set_ylabel(('EUR / prosumer / day' if per_pros else 'EUR / day') + f' ({stat})')
    return g


def gap_lines(ax, frame, by, order=None, stat='mean', per_pros=False):
    """The original ieee33.ipynb style: B and L as lines, net benefit shaded."""
    g = gap_table(frame, by, order, stat, per_pros)
    x = np.arange(len(g))
    ax.plot(x, g['B'], 'o-', color=COLOR['gain'], label="winners' gains B")
    ax.plot(x, g['L'], 'o-', color=COLOR['loss'], label="losers' losses L")
    ax.fill_between(x, g['L'], g['B'], color=COLOR['gain'], alpha=.12, label='net S')
    ax.set_xticks(x, [str(i) for i in g.index])
    ax.set_ylabel(('EUR / prosumer / day' if per_pros else 'EUR / day') + f' ({stat})')
    return g
