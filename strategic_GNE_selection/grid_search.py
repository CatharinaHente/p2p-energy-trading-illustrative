"""Grid search over the efficient GNEs (one structure, one day), with exact anchor points.

Every argmin_{z in K} sum_i w_i J_i, w > 0, is a normalized GNE on the Pareto frontier (Lemma 1).
Weights live in centred log space v = log w - mean(log w); SW is v = 0. Weight ratios are capped
at 1e4 (larger ratios fall below the solver tolerance, STATUS 1b).

Exact anchors (each polished and verified):
    SW      from the lean run            NBS, MMloss   from the lean run (dual weights)
    SW_IR   max sum u s.t. u >= 0        (fgne.solve_sw_ir)
    KS      max min_i u_i / u_i*          (fgne.solve_ks; u* = fgne.ideal_utilities)

Sampled points (no sample is placed by a fairness rule):
    ring      around the v-GNE (v = 0): isotropic directions in centred log-weight space, RMS
              radius r on `n_rings` log-spaced values in [r_min, r_max], `per_ring` points each
              (radius 0.1 ~ weights 10 % apart; outcomes degrade fast beyond ~0.1-0.3)
    explore   a few scrambled Sobol points in the full box (ratios <= 1e4), for exploration only

Exact threshold curve (threshold welfare): S*(tau) = max sum u  s.t.  u_i >= tau for all i,
tau = k/n * min_i u_i(MMloss), k = 0..n (k = 0 is SW_IR); solve_sw_ir with Jbar - tau.

    python grid_search.py --network ieee33 --n 4 --date-index 1 [--anchors-only]
Writes .../fair_gne/<res>/fgne_grid/result.json (fgne_anchors/ with --anchors-only: no samples).
A threshold point whose dual gap exceeds 1e-5 or that misses tau is stored with 'failed'.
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

from explore_weights import centred_log  # noqa: E402

SPAN = 2.0          # decades either side: weights in [1e-2, 1e2], ratio <= 1e4


def plan(N, *, n_rings=12, r_min=0.005, r_max=1.0, per_ring=None, explore_m=7, seed=0):
    import numpy as np
    from scipy.stats import qmc
    rng = np.random.default_rng(seed)
    per_ring = per_ring or (100 if N <= 4 else 200)
    out = []
    for r in np.geomspace(r_min, r_max, n_rings):
        for _ in range(per_ring):
            e = rng.normal(size=N)
            e -= e.mean()
            out.append(('ring', float(r), r * e / np.sqrt(np.mean(e ** 2))))
    lo, hi = -SPAN * np.log(10), SPAN * np.log(10)
    for p in qmc.Sobol(d=N - 1, scramble=True, seed=seed).random_base2(m=explore_m):
        v = np.r_[lo + (hi - lo) * p, 0.0]
        out.append(('explore', None, v - v.mean()))
    return out


def _point(G, z, Jbar, name, **extra):
    import numpy as np
    zp, pol = G.polish(z)
    ver = G.verify(zp)
    J = G.model_costs(zp)
    return dict(name=name, J=J.tolist(), gains=(np.asarray(Jbar) - J).tolist(),
                is_GNE=bool(ver['is_GNE']), br=ver['max_br_gain_eur'], **extra)


def run(res='1h', verify_every=10, verbose=True, n_curve=8, anchors_only=False, **plan_kw):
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
    out_file = base / ('fgne_anchors' if anchors_only else 'fgne_grid') / 'result.json'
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

    # ---- exact anchors
    t1 = time.time()
    anchors_out = {nm: dict(name=nm, J=pts[nm]['J'], gains=pts[nm]['gains'],
                            is_GNE=pts[nm]['verification']['is_GNE'],
                            br=pts[nm]['verification']['max_br_gain_eur'])
                   for nm in ('SW', 'NBS', 'MMloss') if nm in pts}
    ir = fgne.solve_sw_ir(G, Jbar)
    anchors_out['SW_IR'] = _point(G, ir['z'], Jbar, 'SW_IR', method=ir['method'], gap=ir['gap'],
                                  weights=(1 + ir['mu']).tolist())
    ustar, udet = fgne.ideal_utilities(G, Jbar)
    ks = fgne.solve_ks(G, Jbar, ustar)
    anchors_out['KS'] = _point(G, ks['z'], Jbar, 'KS', ks_value=ks['ks_value'],
                               ks_gap=ks['mm_gap'], floored=ks['floored'],
                               weights=(ks['lam'] * ks['a']).tolist())

    curve = []
    tau_max = float(np.min(pts['MMloss']['gains'])) if 'MMloss' in pts else 0.0
    for k in range(n_curve + 1):
        tau = (tau_max * k / n_curve) if tau_max > 0 else 0.0
        if k and tau_max <= 0:
            break
        try:
            rt = fgne.solve_sw_ir(G, Jbar - tau * (1 - 1e-4 * (k == n_curve)))
            pt = _point(G, rt['z'], Jbar, f'TW_{k}', tau=tau, method=rt['method'], gap=rt['gap'])
            if abs(rt['gap']) > 1e-5 or min(pt['gains']) < tau * (1 - 1e-3) - 1e-6:
                pt['failed'] = f"gap {rt['gap']:.3g}, min gain {min(pt['gains']):.4g} < tau"
            curve.append(pt)
        except Exception as exc:  # noqa: BLE001
            curve.append(dict(name=f'TW_{k}', tau=tau, failed=str(exc)[:200]))
    t_anchor = time.time() - t1

    vlog = {'SW': np.zeros(G.N),
            'NBS': centred_log(pts['NBS']['lam']), 'MMloss': centred_log(pts['MMloss']['lam']),
            'SW_IR': centred_log(1 + ir['mu']), 'KS': centred_log(ks['lam'] * ks['a'])}
    P = [] if anchors_only else plan(G.N, **plan_kw)
    if verbose:
        print(f'{STRUCT} {DATE}: anchors {t_anchor:.0f} s (KS {ks["ks_value"]:.3f}, '
              f'u* {np.round(ustar, 3).tolist()}), {len(P)} weight vectors', flush=True)

    rows, t_qp, t_ver = [], 0.0, 0.0
    for k, (fam, s, v) in enumerate(P):
        w = np.exp(v)
        t1 = time.time()
        try:
            z = G.weighted(w / w.max())
        except RuntimeError:
            rows.append(dict(family=fam, radius=s, logw=np.round(v, 5).tolist(), failed=True))
            continue
        t_qp += time.time() - t1
        J = G.model_costs(z)
        rec = dict(family=fam, radius=s, logw=np.round(v, 5).tolist(),
                   gains=np.round(Jbar - J, 9).tolist())
        if verify_every and k % verify_every == 0:
            t1 = time.time()
            ver = G.verify(z)
            t_ver += time.time() - t1
            rec.update(is_GNE=bool(ver['is_GNE']), br=ver['max_br_gain_eur'])
        rows.append(rec)
    nver = sum('is_GNE' in r for r in rows)
    out = dict(structure=STRUCT, date=DATE, res=res, N=G.N, Jbar=Jbar.tolist(),
               ustar=ustar.tolist(), ustar_details=udet, anchors=anchors_out,
               anchor_logw={k: v.tolist() for k, v in vlog.items()}, curve=curve, plan=plan_kw,
               points=rows, verified=nver,
               verified_GNE=sum(bool(r.get('is_GNE')) for r in rows),
               failed=sum(bool(r.get('failed')) for r in rows),
               seconds=dict(total=round(time.time() - t0, 1), anchors=round(t_anchor, 1),
                            qp=round(t_qp, 1), verify=round(t_ver, 1)))
    out_file.write_text(json.dumps(out))
    if verbose:
        print(f"  done {out['seconds']}  GNE {out['verified_GNE']}/{nver} verified, "
              f"{out['failed']} failed -> {out_file}", flush=True)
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
    ap.add_argument('--n-rings', type=int, default=12)
    ap.add_argument('--per-ring', type=int, default=None)
    ap.add_argument('--explore-m', type=int, default=7)
    ap.add_argument('--n-curve', type=int, default=8)
    ap.add_argument('--verify-every', type=int, default=10)
    ap.add_argument('--anchors-only', action='store_true',
                    help='exact anchors + threshold curve only, no samples -> fgne_anchors/')
    a = ap.parse_args()
    os.environ.update(P2P_NETWORK=a.network, P2P_N=str(a.n), P2P_TRADING=a.trading,
                      P2P_K=str(a.k), P2P_PRICE_YEAR=str(a.price_year))
    os.environ['P2P_GNE_DATE_INDEX'] = str(a.date_index)   # config reads it at import
    run(res=a.res, verify_every=a.verify_every, n_curve=a.n_curve, anchors_only=a.anchors_only,
        n_rings=a.n_rings,
        per_ring=a.per_ring, explore_m=a.explore_m)
