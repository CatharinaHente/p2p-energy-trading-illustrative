"""Weight-sweep exploration of the efficient GNEs (one structure, one day).

Every argmin_{z in K} sum_i w_i J_i(z) with w > 0 is a normalized GNE on the Pareto frontier
(Lemma 1). Weights are scale-free, so everything lives in centred log-weight space
v = log w - mean(log w); SW is v = 0. Families of points:

    grid        log-uniform grid over [1e-2, 1e2] for players 1..N-1, w_N = 1 (global view)
    ray_<F>     v = t * v_F, t in [-3, 3]: t = 0 SW, t = 1 the fair point F's dual weights,
                t < 0 the opposite direction (weight moved towards the prosumers F protects less)
    cloud_<F>   v_F + sigma * eps         (local cloud around the fair weights)
    anti_<F>    -v_F + sigma * eps        (same cloud mirrored through SW)

F in {NBS, MMloss}; their dual weights lam come from the lean run (fgne_lean/result.json),
which must exist. Zero dual weights (MMloss on a vertex) are clipped to 1e-3 * max.

    python explore_weights.py --network ieee33 --n 4 --date-index 1
    (one day per process; loop over days in the shell)
Writes .../fair_gne/<res>/fgne_explore/result.json.
"""
import argparse
import contextlib
import io
import itertools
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


def centred_log(lam, floor=1e-3):
    import numpy as np
    lam = np.asarray(lam, float)
    lam = np.maximum(lam, floor * lam.max())
    v = np.log(lam)
    return v - v.mean()


def weight_plan(N, fair, *, grid_levels=7, span=2.0, ray_t=None, cloud=40, sigma=0.3, seed=0):
    """List of (family, t, v) with v centred log-weights."""
    import numpy as np
    rng = np.random.default_rng(seed)
    ray_t = np.linspace(-3, 3, 25) if ray_t is None else ray_t
    out = []
    lv = np.linspace(-span, span, grid_levels) * np.log(10)
    for combo in itertools.product(lv, repeat=N - 1):
        v = np.r_[combo, 0.0]
        out.append(('grid', np.nan, v - v.mean()))
    for name, vF in fair.items():
        for t in ray_t:
            out.append((f'ray_{name}', float(t), t * vF))
        for sgn, fam in ((1, 'cloud'), (-1, 'anti')):
            for _ in range(cloud):
                v = sgn * vF + sigma * rng.normal(size=N)
                out.append((f'{fam}_{name}', float(sgn), v - v.mean()))
    return out


def run(res='1h', verify_every=5, verbose=True, **plan_kw):
    import numpy as np
    import config
    import fgne
    import strategic_GNE_selection as S
    from p2p.setup import build_game, load_grid
    from scenarios import make_scenario_horizon

    DATE, STRUCT = config.gne_date(), config.structure_name()
    base = ROOT / 'structures' / STRUCT / 'results' / DATE / 'fair_gne' / res
    lean = json.loads((base / 'fgne_lean' / 'result.json').read_text())
    pts = {p['name']: p for p in lean['points']}
    out_file = base / 'fgne_explore' / 'result.json'
    out_file.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        data = make_scenario_horizon(DATE, seed=42, resolution_h=0.5, lookahead_h=0)
    if res == '1h':
        data, _ = S.aggregate_to_hour(data, 1.0)
    case = build_game(data, grid=load_grid(), clearing_epsilon_kw=0.0,
                      input_regularization=0.0, state_regularization=0.0)
    G = fgne.SparseGame(case)
    Jbar = np.array(lean['Jbar'])
    z_nt = G.weighted(np.ones(G.N), fixed_trades=np.zeros((len(G.trade_pairs), G.T)))
    jbar_diff = float(np.abs(G.model_costs(z_nt) - Jbar).max())

    fair = {nm: centred_log(pts[nm]['lam']) for nm in ('NBS', 'MMloss')}
    plan = weight_plan(G.N, fair, **plan_kw)
    if verbose:
        print(f'{STRUCT} {DATE}: {len(plan)} weight vectors, Jbar check {jbar_diff:.1e}', flush=True)
    rows, t_qp, t_ver = [], 0.0, 0.0
    for k, (fam, t, v) in enumerate(plan):
        w = np.exp(v)
        t1 = time.time()
        z = G.weighted(w / w.max())
        t_qp += time.time() - t1
        J = G.model_costs(z)
        rec = dict(family=fam, t=None if np.isnan(t) else t, logw=v.tolist(),
                   gains=(Jbar - J).tolist())
        if verify_every and (k % verify_every == 0 or fam.startswith('ray')):
            t1 = time.time()
            ver = G.verify(z)
            t_ver += time.time() - t1
            rec.update(is_GNE=ver['is_GNE'], br=ver['max_br_gain_eur'])
        rows.append(rec)
    nver = sum('is_GNE' in r for r in rows)
    out = dict(structure=STRUCT, date=DATE, res=res, N=G.N, Jbar=Jbar.tolist(),
               jbar_check=jbar_diff,
               fair={nm: dict(logw=fair[nm].tolist(), gains=pts[nm]['gains']) for nm in fair},
               SW=dict(gains=pts['SW']['gains']), points=rows,
               verified=nver, verified_GNE=sum(bool(r.get('is_GNE')) for r in rows),
               seconds=dict(total=round(time.time() - t0, 1), qp=round(t_qp, 1),
                            verify=round(t_ver, 1)))
    out_file.write_text(json.dumps(out))
    if verbose:
        print(f"  done {out['seconds']}  GNE {out['verified_GNE']}/{nver} verified -> {out_file}",
              flush=True)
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
    ap.add_argument('--grid-levels', type=int, default=7)
    ap.add_argument('--cloud', type=int, default=40)
    ap.add_argument('--verify-every', type=int, default=5)
    a = ap.parse_args()
    os.environ.update(P2P_NETWORK=a.network, P2P_N=str(a.n), P2P_TRADING=a.trading,
                      P2P_K=str(a.k), P2P_PRICE_YEAR=str(a.price_year))
    os.environ['P2P_GNE_DATE_INDEX'] = str(a.date_index)   # config reads it at import
    run(res=a.res, verify_every=a.verify_every, grid_levels=a.grid_levels, cloud=a.cloud)
