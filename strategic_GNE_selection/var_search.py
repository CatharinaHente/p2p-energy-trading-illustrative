"""Minimum-variance GNE without losers (one structure, one day), by local search over weights.

Every argmin_{z in K} sum_i w_i J_i, w > 0, is a GNE (Lemma 1). Variance of the gains is not
monotone, so there is no exact convex program; instead Nelder-Mead over centred log-weights
v (w = exp v), objective var(u) + penalty * sum(min(u, 0)^2), started from the SW, NBS and
MMloss weights. The result is polished and verified like the other anchors.

    python var_search.py --network ieee33 --n 4 --date-index 1
-> .../fair_gne/<res>/fgne_var/result.json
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
for _p in (ROOT, HERE, Path.home() / 'Documents/Github/dynect_py_p2p'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))


def run(res='1h', penalty=1e3):
    import numpy as np
    from scipy.optimize import minimize
    import config
    import fgne
    import strategic_GNE_selection as S
    from explore_weights import centred_log
    from p2p.setup import build_game, load_grid
    from scenarios import make_scenario_horizon

    DATE, STRUCT = config.gne_date(), config.structure_name()
    base = ROOT / 'structures' / STRUCT / 'results' / DATE / 'fair_gne' / res
    lean = json.loads((base / 'fgne_lean' / 'result.json').read_text())
    pts = {p['name']: p for p in lean['points']}
    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        data = make_scenario_horizon(DATE, seed=42, resolution_h=0.5, lookahead_h=0)
    if res == '1h':
        data, _ = S.aggregate_to_hour(data, 1.0)
    G = fgne.SparseGame(build_game(data, grid=load_grid(), clearing_epsilon_kw=0.0,
                                   input_regularization=0.0, state_regularization=0.0))
    Jbar = np.array(lean['Jbar'])

    def gains(v):
        w = np.exp(np.clip(v - v.mean(), -9.2, 9.2))       # ratio <= 1e4 (STATUS 1b)
        z = G.weighted(w / w.max())
        return z, Jbar - G.model_costs(z)

    def obj(v):
        try:
            u = gains(v)[1]
        except RuntimeError:
            return 1e6
        return float(np.var(u) + penalty * np.sum(np.minimum(u, 0) ** 2))

    starts = {'SW': np.zeros(G.N)}
    for nm in ('NBS', 'MMloss'):
        if nm in pts and 'lam' in pts[nm]:
            starts[nm] = centred_log(pts[nm]['lam'])
    runs = {}
    for nm, v0 in starts.items():
        r = minimize(obj, v0, method='Nelder-Mead',
                     options=dict(xatol=1e-4, fatol=1e-10, maxiter=400 * G.N))
        runs[nm] = dict(v=r.x, f=r.fun, nfev=r.nfev)
        print(f'  start {nm:6s}: objective {r.fun:.3e} after {r.nfev} QPs', flush=True)
    best = min(runs, key=lambda k: runs[k]['f'])
    z, u = gains(runs[best]['v'])
    zp, _ = G.polish(z)
    ver = G.verify(zp)
    J = G.model_costs(zp)
    u = Jbar - J
    out = dict(structure=STRUCT, date=DATE, res=res, N=G.N, name='Var', start=best,
               gains=u.tolist(), J=J.tolist(), var=float(np.var(u)), min_gain=float(u.min()),
               is_GNE=bool(ver['is_GNE']), br=ver['max_br_gain_eur'],
               logw=(runs[best]['v'] - runs[best]['v'].mean()).tolist(),
               starts={k: dict(f=v['f'], nfev=v['nfev']) for k, v in runs.items()},
               seconds=round(time.time() - t0, 1))
    f = base / 'fgne_var' / 'result.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out))
    print(f'{STRUCT} {DATE}: Var gains {np.round(u, 4).tolist()} var {out["var"]:.2e} '
          f'GNE {out["is_GNE"]} ({out["seconds"]} s) -> {f}')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--network', default='ieee33')
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--trading', default='cyclic')
    ap.add_argument('--k', type=int, default=3)
    ap.add_argument('--price-year', type=int, default=2016)
    ap.add_argument('--date-index', type=int, default=1)
    ap.add_argument('--res', choices=['1h', '0p5h'], default='1h')
    a = ap.parse_args()
    os.environ.update(P2P_NETWORK=a.network, P2P_N=str(a.n), P2P_TRADING=a.trading,
                      P2P_K=str(a.k), P2P_PRICE_YEAR=str(a.price_year),
                      P2P_GNE_DATE_INDEX=str(a.date_index))
    run(res=a.res)
