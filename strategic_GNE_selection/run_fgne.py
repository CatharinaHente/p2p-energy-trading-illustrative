"""Run the f-GNE pipeline (fgne.py) for one structure, date and time resolution.

Command line (scenario from arguments, via the same P2P_* variables as batch_sweep.py):
    python run_fgne.py --network ieee33 --n 4 --trading cyclic --res 1h --date-index 16
Notebook (scenario from config.py):
    from run_fgne import run_case; result = run_case(res='1h')

Writes structures/<structure>/results/<date>/fair_gne/<res>/fgne/result.json.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _p in (ROOT, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def result_path(res, lean=False):
    import config
    return (ROOT / config.RESULTS / config.structure_name() / 'results' / config.gne_date()
            / 'fair_gne' / res / ('fgne_lean' if lean else 'fgne') / 'result.json')


def run_case(res='1h', scale=3.0, frontier=15, samples=15, verbose=True, lean=False):
    """Full pipeline for the scenario selected in config.py. Returns the result dict (also saved).

    lean=True (batch_fgne.py): only a_1 = 1, points SW, MMloss and NBS (the individually
    rational fair points, PoF/PoO inputs), no Hall raw-cost MM, no Lemma 2 face check, no
    frontier, no samples. Writes fgne_lean/result.json next to the full run.
    """
    if lean:
        scale, frontier, samples = 1.0, 0, 0
    import numpy as np
    import config
    import fgne
    import p2p.setup as S
    from p2p.setup import build_game, load_grid
    from scenarios import make_scenario_horizon

    DATE, STRUCT = config.gne_date(), config.structure_name()
    if not (ROOT / config.RESULTS / STRUCT / 'results').is_dir():
        raise FileNotFoundError(f'No batch results for {STRUCT}; run batch_main.py first')
    out_file = result_path(res, lean)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    timing = {}

    def say(*a):
        if verbose:
            print(*a, flush=True)

    def tick(name, t0):
        timing[name] = round(time.time() - t0, 3)
        say(f'  {name}: {timing[name]:.2f} s')

    say(f'{STRUCT} {DATE} res={res}')
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        data = make_scenario_horizon(DATE, seed=42, resolution_h=0.5, lookahead_h=0)
    if data.get('market') == 'pool':
        raise ValueError('run_fgne.py is bilateral only; pool: run_day.py')
    if res == '1h':
        data, _ = S.aggregate_to_hour(data, 1.0)
    case = build_game(data, grid=load_grid(), clearing_epsilon_kw=0.0,
                      input_regularization=0.0, state_regularization=0.0)
    G = fgne.SparseGame(case)
    tick('build', t0)
    size = dict(N=G.N, T=G.T, variables=G.n, equalities=G.Aeq.shape[0],
                inequalities=G.Ain.shape[0])
    say('  size', size)

    t0 = time.time()
    z_nt = G.weighted(np.ones(G.N), fixed_trades=np.zeros((len(G.trade_pairs), G.T)))
    Jbar = G.model_costs(z_nt)
    tick('no_trade', t0)

    def finish(name, z, extra, t_start, a):
        t1 = time.time()
        zp, pol = G.polish(z)
        ver = G.verify(zp)
        timing[name + '_polish_verify'] = round(time.time() - t1, 3)
        J = G.model_costs(zp)
        g = Jbar - J
        rec = dict(name=name, a1=float(a[0]), J=J.tolist(), gains=g.tolist(),
                   total_gain=float(g.sum()), min_gain=float(g.min()),
                   max_cost_scaled=float((a * J).max()),
                   max_loss_scaled=float((a * (J - Jbar)).max()),
                   log_nbs=float(np.log(g).sum()) if np.all(g > 0) else None,
                   polish=pol, verification=ver, seconds=round(time.time() - t_start, 3), **extra)
        tick(name, t_start)
        say(f'    gains {np.round(g, 4).tolist()}  GNE={ver["is_GNE"]}  '
            f'br={ver["max_br_gain_eur"]:.1e}')
        return rec, zp

    points, zs = [], {}
    for a1 in dict.fromkeys((1.0, float(scale))):
        a = np.ones(G.N); a[0] = a1
        tag = '' if a1 == 1.0 else f'_a{a1:g}'
        t0 = time.time()
        z = G.weighted(a)
        rec, zs['SW' + tag] = finish('SW' + tag, z, dict(note='SW = v-GNE (Lemma 1, Hall Prop. 3)'),
                                     t0, a)
        points.append(rec)
        if a1 == 1.0 and not lean:
            t0 = time.time()
            rng = G.cost_range_on_face(a, z)
            rec['lemma2_cost_range_eur'] = float(np.abs(rng - G.model_costs(z)[:, None]).max())
            tick('lemma2_face_check', t0)
        variants = (('MMloss' + tag, Jbar),) if lean else (('MM' + tag, np.zeros(G.N)),
                                                           ('MMloss' + tag, Jbar))
        for nm, c in variants:
            t0 = time.time()
            r = fgne.solve_mm(G, a, c)
            rec, zp = finish(nm, r['z'], dict(iterations=r['iterations'], source=r['source'],
                                              mm_lower_bound=r['mm_lower_bound'],
                                              lam=r['lam'].tolist()), t0, a)
            val = float((a * (G.model_costs(zp) - c)).max())
            rec.update(mm_value=val, mm_certified_gap=val - r['mm_lower_bound'])
            points.append(rec); zs[nm] = zp
        t0 = time.time()
        r = fgne.solve_nbs(G, a, Jbar, z_start=zs['SW'])
        rec, zs['NBS' + tag] = finish('NBS' + tag, r['z'],
                                      dict(iterations=r['iterations'], method=r['method'],
                                           dual=r['dual'], lam=r['lam'].tolist()), t0, a)
        g = a * (Jbar - G.model_costs(zs['NBS' + tag]))
        rec['nbs_certified_gap'] = float(r['dual'] - np.log(g).sum()) if np.all(g > 0) else None
        points.append(rec)

    fr, hr = np.zeros((0, 1 + G.N)), []
    if frontier:
        t0 = time.time()
        fr = fgne.frontier(G, n=frontier)
        tick('frontier', t0)
    if samples:
        t0 = time.time()
        hr = fgne.hit_and_run_trades(G, 0.5 * G.trades(zs['SW']), samples=samples)
        tick('hit_and_run', t0)
    samp = [dict(gains=(Jbar - s['J']).tolist(), is_GNE=s['verification']['is_GNE'],
                 br=s['verification']['max_br_gain_eur']) for s in hr]

    out = dict(structure=STRUCT, date=DATE, res=res, mode='lean' if lean else 'full', size=size, Jbar=Jbar.tolist(),
               points=points, frontier=fr.tolist(), samples=samp, timing=timing,
               total_seconds=round(sum(v for k, v in timing.items()
                                       if not k.endswith('_polish_verify')), 2))
    out_file.write_text(json.dumps(out, indent=1))
    say(f'  samples GNE: {sum(s["is_GNE"] for s in samp)}/{len(samp)}')
    say('saved', out_file)
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--network', default='ieee33')
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--trading', default='cyclic')
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--price-year', type=int, default=2016)
    ap.add_argument('--date-index', type=int, default=16)
    ap.add_argument('--res', choices=['1h', '0p5h'], default='1h')
    ap.add_argument('--scale', type=float, default=3.0, help='a_1 of the comparability experiment')
    ap.add_argument('--frontier', type=int, default=15)
    ap.add_argument('--samples', type=int, default=15)
    ap.add_argument('--lean', action='store_true', help='SW, MMloss, NBS only (batch_fgne.py)')
    args = ap.parse_args()
    os.environ.update(P2P_NETWORK=args.network, P2P_N=str(args.n), P2P_TRADING=args.trading,
                      P2P_K=str(args.k), P2P_PRICE_YEAR=str(args.price_year),
                      P2P_GNE_DATE_INDEX=str(args.date_index))
    run_case(res=args.res, scale=args.scale, frontier=args.frontier, samples=args.samples,
             lean=args.lean)
