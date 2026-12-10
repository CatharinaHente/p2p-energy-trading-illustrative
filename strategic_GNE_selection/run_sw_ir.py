"""SW-IR point (fgne.solve_sw_ir) for one structure and day, next to an existing lean run.

Standalone until the lean batch is finished; then it moves into run_fgne.py (see STATUS.md).
Reads fgne_lean/result.json (Jbar, SW gains), writes fgne_swir/result.json.

    python run_sw_ir.py --network ieee33 --n 4 --date-index 1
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


def run(res='1h'):
    import numpy as np
    import config
    import fgne
    import strategic_GNE_selection as S
    from p2p.setup import build_game, load_grid
    from scenarios import make_scenario_horizon

    DATE, STRUCT = config.gne_date(), config.structure_name()
    base = ROOT / 'structures' / STRUCT / 'results' / DATE / 'fair_gne' / res
    lean = json.loads((base / 'fgne_lean' / 'result.json').read_text())
    with contextlib.redirect_stdout(io.StringIO()):
        data = make_scenario_horizon(DATE, seed=42, resolution_h=0.5, lookahead_h=0)
    if res == '1h':
        data, _ = S.aggregate_to_hour(data, 1.0)
    case = build_game(data, grid=load_grid(), clearing_epsilon_kw=0.0,
                      input_regularization=0.0, state_regularization=0.0)
    G = fgne.SparseGame(case)
    Jbar = np.array(lean['Jbar'])
    t0 = time.time()
    r = fgne.solve_sw_ir(G, Jbar)
    zp, pol = G.polish(r['z'])
    ver = G.verify(zp)
    J = G.model_costs(zp)
    g = Jbar - J
    rec = dict(name='SW_IR', a1=1.0, J=J.tolist(), gains=g.tolist(), total_gain=float(g.sum()),
               min_gain=float(g.min()), mu=r['mu'].tolist(), method=r['method'],
               dual_gap_eur=r['gap'], iterations=r['iterations'], polish=pol, verification=ver,
               seconds=round(time.time() - t0, 3),
               note='min sum J s.t. J_i <= Jbar_i (most efficient GNE without losers)')
    out = dict(structure=STRUCT, date=DATE, res=res, Jbar=Jbar.tolist(), points=[rec])
    f = base / 'fgne_swir' / 'result.json'
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    S_sw = float(np.sum(next(p for p in lean['points'] if p['name'] == 'SW')['gains']))
    print(f'{STRUCT} {DATE}: S {g.sum():.4f} (SW {S_sw:.4f}), min gain {g.min():.4f}, '
          f'GNE {ver["is_GNE"]} br {ver["max_br_gain_eur"]:.1e}, active IR {(r["mu"] > 1e-9).sum()}, gap {r["gap"]:.1e}, {r["method"]}, '
          f'{rec["seconds"]:.1f} s', flush=True)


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
    run(a.res)
