"""All market outcomes for one (N, market, price year), several days, one or more networks.

    python run_day.py --n 8 --market pool --price 2016 --days 1 16
    python run_day.py --n 8 --market knn --networks lv5 --price 2024 --days 16

Points (no trade as reference):
    SW (= v-GNE), SW_IR, NBS, MM, LMM (N > 4), KS (max min u_i / ideal gain of i, Kalai-Smorodinsky),
    MM_cost (min max J_i, Hall et al. Table 1), SW_a3 and MM_a3 (utility of prosumer 1 counted 3 times:
    test of interpersonal comparability; NBS does not change under such scaling).
 Model: active + reactive power, 48 h horizon
(day + 24 h lookahead), 30 min steps, as batch_main.py.

Two sets of costs per point: J / gains = whole horizon, the game the players solve (GNE check, fairness
rules and certificates refer to it); J_24h / gains_24h = first 24 h, incl. the value of the energy left
in BESS and EV, for the economic and fairness evaluation.

Feeder: pool and cyclic games are identical in all networks except for the feeder limits. The game is
therefore solved once without feeder; a network whose limits hold at a point has the same optimum
(relaxation argument) and zero multipliers. If any point violates a limit, that network is solved
again with the feeder inside the game and the multipliers are stored.

Writes <RESULTS>/<structure>/results/<date>/market.json (+ schedules.npz) after every day.
"""
import argparse
import contextlib
import io
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT), str(HERE)]

KNN_K = {8: 2, 16: 4, 32: 8}
NETWORKS = ['ieee33', 'lv3', 'lv5', 'lv6']
VERSION = 4          # 2: reactive power, local clock time; 3: 48 h / 30 min, p_cost on net position; 4: KS, MM_cost, _a3
KS_FLOOR = 1e-3      # EUR: smaller ideal gains are raised to this value


def structure(network, n, market, price):
    label = f'knn{KNN_K[n]}' if market == 'knn' else market
    return f'{network}_{n}_{label}' + ('' if price == 2016 else f'_p{price}')


def out_path(network, n, market, price, date):
    import config
    return ROOT / config.RESULTS / structure(network, n, market, price) / 'results' / date / 'market.json'


def finished(path):
    """Complete result of the current version."""
    try:
        with open(path, encoding='utf8') as f:
            return f.read(40).startswith('{"version": %d,' % VERSION)
    except OSError:
        return False


def solve_points(case, say):
    """No trade + every rule on one game. Returns (G, Jbar, z0, {name: record}, {name: z}, ideal)."""
    import numpy as np
    from conic import EPS, ConicGame, fairness_value
    from p2p.setup import cost_components, evaluated_costs, unpack_controls
    G = ConicGame(case)
    z0 = G.weighted(np.ones(G.N), no_trade=True)
    Jbar = G.model_costs(z0)
    limit, Te = float(case.data['trade_limit']), int(case.data['T_eval'])
    Jbar24 = evaluated_costs(case, z0[:G.n_u])
    recs, zs, scale = {}, {}, None
    t0 = time.time()
    best_i = [G.ideal(Jbar, i) for i in range(G.N)]
    ustar = np.array([b[0] for b in best_i])
    ideal = dict(gains=ustar.tolist(), upper_bounds=[b[1] for b in best_i], floor=KS_FLOOR, z=[b[2] for b in best_i])
    say(f'    ideal gains: max gap {max(b[1] - b[0] for b in best_i):.0e}  {time.time() - t0:.1f} s')
    a3 = np.ones(G.N); a3[0] = 3.0
    plan = [('SW', 'SW', Jbar, None), ('SW_IR', 'SW_IR', Jbar, None), ('MM', 'MM', Jbar, None),
            ('LMM', 'LMM', Jbar, None), ('NBS', 'NBS', Jbar, None),
            ('KS', 'MM', Jbar, 1.0 / np.maximum(ustar, KS_FLOOR)),
            ('MM_cost', 'MM', np.zeros(G.N), None), ('SW_a3', 'SW', Jbar, a3), ('MM_a3', 'MM', Jbar, a3)]
    for name, base, ref, a in plan:
        if name == 'LMM' and G.N < 8:                        # N = 4: identical to MM
            continue
        t0 = time.time()
        try:
            best = None                                      # NBS: several scalings, best certificate
            for sc in (['newton', scale, 3 * scale, scale / 3, 'dual']
                       if name == 'NBS' and scale is not None else [None]):
                if name == 'SW_a3':
                    z, mult, info = G.weighted(a, info=True); w = a
                else:
                    try:
                        z, w, mult, info = (G.nbs_dual(Jbar, scale) if isinstance(sc, str) and sc == 'dual'
                                            else G.nbs_newton(Jbar, zs['MM']) if isinstance(sc, str)
                                            else G.rule(base, ref, scale=sc, a=a))
                    except RuntimeError:
                        if isinstance(sc, str) and sc == 'dual' and best is None or name != 'NBS':
                            raise
                        continue
                zp, pol = G.polish(z)
                gap = G.certificate(base, zp, w, ref, a=a)
                if best is None or gap < best[0]:
                    best = gap, zp, w, mult, info, pol
                if gap < 1e-5:
                    break
            gap, zp, w, mult, info, pol = best
            ver = G.verify(zp)
        except RuntimeError as exc:
            recs[name] = dict(name=name, failed=str(exc))
            say(f'    {name}: FAILED {exc}')
            continue
        J = G.model_costs(zp)
        u = Jbar - J
        parts, parts24 = (cost_components(case, zp[:G.n_u], first_day=f) for f in (False, True))
        J24 = sum(parts24.values())
        ctl = unpack_controls(case, zp[:G.n_u])
        recs[name] = dict(
            name=name, J=J.tolist(), gains=u.tolist(), total_gain=float(u.sum()), min_gain=float(u.min()),
            value=fairness_value(base, (ref - J) * (1.0 if a is None else a)), certified_gap=gap, weights=np.asarray(w).tolist(),
            cost_parts={k: v.tolist() for k, v in parts.items()},
            J_24h=J24.tolist(), gains_24h=(Jbar24 - J24).tolist(),
            cost_parts_24h={k: v.tolist() for k, v in parts24.items()},
            max_trade_share=float(np.abs(zp[G.trade_cols]).max() / limit),
            traded_kwh_24h=float(sum(np.abs(c[a][:Te]).sum() for c, tn in zip(ctl, case.trade_names)
                                     for a, _ in tn) / 2 * case.data['dt']),
            max_q_kvar=max([float(np.abs(v).max()) for c in ctl
                            for k, v in c.items() if k.startswith('q_')], default=0.0),
            feeder_multipliers=mult, polish=pol, verification=ver, solver=info,
            seconds=round(time.time() - t0, 2))
        zs[name] = zp
        if name == 'MM':
            scale = np.maximum(u, 1e-3)
        say(f'    {name:7s} S {u.sum():8.4f}  min {u.min():8.4f}  gap {gap:.0e}  '
            f'GNE {ver["is_GNE"]}  {recs[name]["seconds"]:.1f} s')
    return G, Jbar, z0, recs, zs, ideal


def run(n, market, price, days, networks, force=False, verbose=True, res=0.5, lookahead=24):
    import numpy as np
    import config
    import scenarios as S
    from network import load_network
    from p2p.setup import build_game, cost_components, evaluated_costs, feeder_results, injections, load_grid

    def say(*a):
        if verbose:
            print(*a, flush=True)
    grids = {net: load_grid(net) for net in networks}
    limits = {net: float(load_network(net)['line_limit_mva']) for net in networks}
    pops = {net: S._load_population(net, n) for net in networks}
    strip = [[{k: v for k, v in p.items() if k != 'bus'} for p in pops[net]] for net in networks]
    if any(x != strip[0] for x in strip):
        raise ValueError('populations differ between networks by more than the bus')
    bus = {net: [p['bus'] for p in pops[net]] for net in networks}
    failed = 0
    for d in days:
        date = config.analysis_dates(networks[0])[d]
        files = {net: out_path(net, n, market, price, date) for net in networks}
        if not force and all(finished(f) for f in files.values()):
            continue
        t0 = time.time()
        say(f'N={n} {market} {price} {date}')
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                data = S.make_scenario_horizon(date, seed=42, resolution_h=res, lookahead_h=lookahead)
            data['trade_cost_on'] = 'net'
            build = dict(state_regularization=0.0, input_regularization=0.0)
            free = solve_points(build_game(data, grid=None, **build), say)
            for net in networks:
                def check(G, z0, zs, ideal):
                    return {k: feeder_results(injections(G.case, z[:G.n_u]), grids[net], bus[net], limits[net])
                            for k, z in {'no_trade': z0, **zs,
                                         **{f'ideal_{i}': z for i, z in enumerate(ideal['z'])}}.items()}
                G, Jbar, z0, recs, zs, ideal = free
                fee, mode = check(G, z0, zs, ideal), 'relaxation'
                if not all(f['within_limits'] for f in fee.values()):
                    say(f'  {net}: feeder limit active, solving with feeder')
                    mode = 'feeder_in_game'
                    dn = dict(data, agent_bus=bus[net], line_limit_mva=limits[net])
                    G, Jbar, z0, recs, zs, ideal = solve_points(build_game(dn, grid=grids[net], **build), say)
                    fee = check(G, z0, zs, ideal)
                out = dict(
                    version=VERSION, structure=structure(net, n, market, price), network=net, N=n,
                    market=market, price=price, date=date, date_index=d, res_h=res, horizon_h=24 + lookahead, feeder_mode=mode,
                    trade_cost_on=data['trade_cost_on'], p_cost=data['p_cost'], q_cost=data['q_cost'], trade_fee=data['trade_fee'], edges=[list(e) for e in data['edges']],
                    agent_bus=bus[net], names=data['prosumer_names'], Jbar=Jbar.tolist(),
                    Jbar_24h=evaluated_costs(G.case, z0[:G.n_u]).tolist(),
                    no_trade_parts={k: v.tolist() for k, v in cost_components(
                        G.case, z0[:G.n_u], first_day=False).items()},
                    no_trade_parts_24h={k: v.tolist() for k, v in cost_components(G.case, z0[:G.n_u]).items()},
                    ideal={k: v for k, v in ideal.items() if k != 'z'},
                    points=list(recs.values()), feeder={k: v for k, v in fee.items() if not k.startswith('ideal_')},
                    prices={k: np.asarray(data[k]).tolist() for k in ('buy_price', 'sell_price', 'p2p_price')},
                    variables=int(G.n), seconds=round(time.time() - t0, 1))
                f = files[net]
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(f.parent / 'schedules.npz', no_trade=z0, **zs)
                tmp = f.with_suffix('.tmp')
                tmp.write_text(json.dumps(out), encoding='utf8')
                tmp.replace(f)                               # complete files only: safe to interrupt
            say(f'  done {time.time() - t0:.1f} s')
        except Exception:                                    # noqa: BLE001  keep the other days running
            failed += 1
            print(f'  FAILED N={n} {market} {price} {date}\n{traceback.format_exc()}', flush=True)
    return failed


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--market', choices=['pool', 'cyclic', 'knn'], required=True)
    ap.add_argument('--price', type=int, default=2016)
    ap.add_argument('--days', type=int, nargs='+', default=[16], help='day indices 0..35')
    ap.add_argument('--networks', nargs='+', default=None, help='default: all; knn: exactly one')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--res', type=float, default=0.5, choices=[0.25, 0.5, 1.0], help='step [h]')
    ap.add_argument('--lookahead', type=int, default=24, choices=[0, 24], help='[h]')
    a = ap.parse_args()
    nets = a.networks or (NETWORKS if a.market != 'knn' else ap.error('knn needs --networks <one>'))
    if a.market == 'knn' and len(nets) != 1:
        ap.error('the knn graph depends on the network: give exactly one')
    os.environ.update(P2P_NETWORK=nets[0], P2P_N=str(a.n), P2P_TRADING=a.market,
                      P2P_K=str(KNN_K.get(a.n, 3)), P2P_PRICE_YEAR=str(a.price))
    sys.exit(1 if run(a.n, a.market, a.price, a.days, nets, a.force, res=a.res, lookahead=a.lookahead) else 0)
