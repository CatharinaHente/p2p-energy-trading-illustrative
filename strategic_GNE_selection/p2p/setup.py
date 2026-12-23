"""Scenario data -> game matrices (active and reactive power, same device model as prosumer.py).

Reactive power: q_pv (|q| <= P_pv tan phi), q_batt and q_ev (8-sided P-Q polygon), heat pump and
load at fixed power factor; cost q_cost * q^2; feeder limits on P, Q (8-sided) and voltage.
Trade regularisation: data['trade_cost_on'] = 'net' puts p_cost on the squared net position of a
prosumer (pool and all-to-all trading then cost the same); 'trade' = original, p_cost * sum_j p_ij^2.

data['reactive'] = False gives the active-only model of the first fair-GNE campaign.

Market: data['market'] = 'pool' (one net position per prosumer, sum = 0) or bilateral trades on
data['edges']. The feeder is optional: grid=None leaves it out (see feeder_results for the check).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import math
from types import SimpleNamespace
from typing import Any

import numpy as np


@dataclass
class GameBundle:
    game: Any
    x0: np.ndarray
    data: dict
    grid: dict | None
    state_names: list[str]
    state_index: dict[tuple[int, str], int]
    controls: list[dict[str, int]]
    peers: list[list[int]]
    shared_labels: list[str]
    choices: dict
    trade_names: list = None        # per agent: [(net trade control, |trade| control), ...]

    @property
    def N(self):
        return self.game.N

    @property
    def T(self):
        return self.game.T_hor




def load_grid(topology: str | None = None):
    """Feeder of network.load_network() (IEEE33 or SimBench LV) for the shared constraints."""
    import network
    g = network.load_network(topology)
    return dict(name=f"{g['name']} (LinDistFlow)", root=int(g['root']),
                bus_count=int(g['bus_count']), branches=[tuple(map(int, e)) for e in g['branches']],
                r_ohm=np.asarray(g['r_ohm'], float), x_ohm=np.asarray(g['x_ohm'], float),
                p_load_mw=np.asarray(g['p_load_mw'], float), q_load_mvar=np.asarray(g['q_load_mvar'], float),
                voltage_kv=np.asarray(g['voltage_kv'], float),
                voltage_min=np.asarray(g['voltage_min'], float),
                voltage_max=np.asarray(g['voltage_max'], float),
                root_voltage=float(g['root_voltage']))


def _feeder_maps(grid: dict, agent_bus: list[int]):
    """Linear maps: P = p0 + L @ p_inj[kW], Q = q0 + L @ q_inj[kvar], v^2 = v0^2 - Dp @ P - Dq @ Q."""
    branches = grid['branches']
    root = grid['root']
    children = {v: [] for v in range(grid['bus_count'])}
    for u, v in branches:
        children[u].append(v)
    order, queue = [], [root]
    while queue:
        v = queue.pop(0)
        order.append(v)
        queue.extend(children[v])
    if len(order) != grid['bus_count']:
        raise ValueError('Feeder does not connect all buses to its root')
    subtree = {v: {v} for v in reversed(order)}
    for v in reversed(order):
        for child in children[v]:
            subtree[v] |= subtree[child]
    E, N = len(branches), len(agent_bus)
    flow0, qflow0 = (np.array([sum(grid[key][k] for k in subtree[v]) for u, v in branches])
                     for key in ('p_load_mw', 'q_load_mvar'))
    # Positive injection reduces upstream flow, original units are kW.
    L = np.array([[-.001 if agent_bus[i] in subtree[v] else 0. for i in range(N)]
                  for u, v in branches])
    # v_squared = vroot_squared - Drop @ flow[M W].
    drop, qdrop = np.zeros((grid['bus_count'], E)), np.zeros((grid['bus_count'], E))
    path = {root: []}
    for v in order:
        for child in children[v]:
            k = branches.index((v, child))
            path[child] = path[v] + [k]
            for k2 in path[child]:
                u2, _ = branches[k2]
                drop[child, k2] = 2 * float(grid['r_ohm'][k2]) / float(grid['voltage_kv'][u2])**2
                qdrop[child, k2] = 2 * float(grid['x_ohm'][k2]) / float(grid['voltage_kv'][u2])**2
    return flow0, qflow0, L, drop, qdrop


def _trade_names(peers, pool):
    return [('pool', 'pool_abs')] if pool else [(f'trade_{j}', f'trade_abs_{j}') for j in peers]


def _tan(pf):
    return math.tan(math.acos(min(1.0, max(1e-6, float(pf)))))


def _q_names(data, i):
    """Reactive decisions of prosumer i: only for devices it owns."""
    if not data.get('reactive', True):
        return []
    own = (('q_pv', np.max(data['generation'][i])), ('q_batt', data['battery_power'][i]), ('q_ev', data['ev_power'][i]))
    return [k for k, size in own if float(size) > 0]


def _q_fixed(data, i):
    """Fixed-power-factor load [kvar] and kvar per kW of heat-pump power."""
    if not data.get('reactive', True):
        return np.zeros(len(data['buy_price'])), 0.0
    return (np.asarray(data['demand'][i], float) * _tan(data.get('pf_load', 0.95)),
            _tan(data.get('pf_hp', 0.97)))


def _net_cost(data):
    """Bilateral market with p_cost on the net position (extra variable net = sum of trades)."""
    kind = data.get('trade_cost_on', 'trade')
    if kind not in ('trade', 'net'):
        raise ValueError("trade_cost_on must be 'trade' or 'net'")
    return kind == 'net' and data.get('market', 'bilateral') != 'pool'


def _layout_for_agent(trade_names, q_names=()):
    names = ['buy', 'sell', 'charge', 'discharge', 'ev_charge', 'ev_discharge', 'hp_power']
    for pair in trade_names:
        names.extend(pair)
    names.extend(q_names)
    return {name: k for k, name in enumerate(names)}


def assemble_game(data: dict, *, grid: dict | None = None,
                  clearing_epsilon_kw: float = 0.0,
                  state_regularization: float = 1e-9,
                  input_regularization: float = 1e-9) -> dict:
    """Assemble keyword arguments matching DynLQGameTV without constructing it.

    Passing grid=None leaves out feeder limits; grid=load_grid(name) includes them.
    An epsilon > 0 changes the game and is for partial GNE-set exploration.
    """
    if clearing_epsilon_kw < 0 or state_regularization < 0 or input_regularization < 0:
        raise ValueError('Tolerances/regularisers must be nonnegative')
    N = len(data['demand'])
    T = len(data['buy_price'])
    dt = float(data['dt'])
    if N < 2 or T < 1:
        raise ValueError('Need at least two agents and one timestep')
    for key in ['demand', 'generation', 'ev_driving_load', 'ev_availability',
                'hp_base_power', 'hp_q_heat']:
        a = np.asarray(data[key], dtype=float)
        if a.shape != (N, T):
            raise ValueError(f'{key}: expected shape {(N,T)}, got {a.shape}')
    for key in ['sell_price', 'p2p_price']:
        if np.asarray(data[key]).shape != (T,):
            raise ValueError(f'{key}: expected shape {(T,)}')
    edges = [tuple(map(int, e)) for e in data['edges']]
    if any(i == j or i not in range(N) or j not in range(N) for i,j in edges):
        raise ValueError('Invalid edge endpoints')
    if len({tuple(sorted(e)) for e in edges}) != len(edges):
        raise ValueError('Duplicate or reversed-duplicate trading edges')
    edges = [tuple(sorted(e)) for e in edges]
    peers = [sorted(j if i == a else a for a,b in edges for j in [b] if i in (a,b))
             for i in range(N)]
    pool = data.get('market', 'bilateral') == 'pool'
    if pool and edges:
        raise ValueError('Pool market takes no bilateral edges')
    trade_names = [_trade_names(peers[i], pool) for i in range(N)]
    q_names = [_q_names(data, i) for i in range(N)]
    q_fixed = [_q_fixed(data, i) for i in range(N)]
    net_cost = _net_cost(data)
    controls = [_layout_for_agent(trade_names[i], (['net'] if net_cost else []) + q_names[i]) for i in range(N)]
    nu = [len(c) for c in controls]
    T_eval = int(data.get('T_eval', T))
    if not 1 <= T_eval <= T:
        raise ValueError('Invalid T_eval')
    state_names, state_index, x0 = [], {}, []
    for i in range(N):
        if float(data['battery_capacity'][i]) > 0:
            state_index[i, 'bess'] = len(x0)
            state_names.append(f'P{i+1} BESS SOC [kWh]')
            x0.append(float(data['initial_soc'][i]))
        if float(data['ev_capacity'][i]) > 0:
            state_index[i, 'ev'] = len(x0)
            state_names.append(f'P{i+1} EV SOC [kWh]')
            x0.append(float(data['ev_initial_soc'][i]))
        if float(data['hp_max_power'][i]) > 0:
            state_index[i, 'hp'] = len(x0)
            state_names.append(f'P{i+1} indoor temperature [C]')
            x0.append(float(data['hp_T_init'][i]))
    nx = len(x0)
    if nx == 0:
        raise ValueError('The chosen population has no dynamic device states')
    x0 = np.asarray(x0, dtype=float)
    eye = np.eye(nx)
    # In this game the state variables belong to individual prosumers; their
    # bounds become local after condensing, unlike feeder/trade constraints.
    A = [eye.copy() for _ in range(T)]
    B, c = [], []
    Q, q, R, r, C_x, b_x, C_loc, b_loc, C_u, b_u = ([] for _ in range(10))
    P = [state_regularization * eye.copy() for _ in range(N)]
    p = [np.zeros(nx) for _ in range(N)]
    for i in range(N):
        if (i, 'ev') in state_index and not data.get('ev_cyclic_soc', False):
            p[i][state_index[i, 'ev']] = -float(data['ev_terminal_price'])
    grid_limit = float(data['grid_limit'])
    trade_limit = float(data['trade_limit'])
    for t in range(T):
        B_t = [np.zeros((nx, nu[i])) for i in range(N)]
        c_t = np.zeros(nx)
        R_t = [[np.zeros((nu[i], nu[j])) for j in range(N)] for i in range(N)]
        r_t = [np.zeros(nu[i]) for i in range(N)]
        C_loc_t, b_loc_t = [], []
        for i in range(N):
            ix = controls[i]
            if (i, 'bess') in state_index:
                row = state_index[i, 'bess']
                B_t[i][row, ix['charge']] = dt * float(data['eta_charge'])
                B_t[i][row, ix['discharge']] = -dt / float(data['eta_discharge'])
            if (i, 'ev') in state_index:
                row = state_index[i, 'ev']
                B_t[i][row, ix['ev_charge']] = dt * float(data['ev_eta_charge'])
                B_t[i][row, ix['ev_discharge']] = -dt / float(data['ev_eta_discharge'])
                c_t[row] = -float(data['ev_driving_load'][i][t])
            if (i, 'hp') in state_index:
                row = state_index[i, 'hp']
                base = float(data['hp_base_power'][i][t])
                heat = float(data['hp_q_heat'][i][t])
                if base > 0:
                    B_t[i][row, ix['hp_power']] = dt * heat / base
                    c_t[row] = -dt * heat
            # Exactly the legacy linear operating costs (EUR per kWh).
            r_t[i][ix['buy']] = dt * float(data['buy_price'][t])
            r_t[i][ix['sell']] = -dt * float(data['sell_price'][t])
            r_t[i][ix['charge']] = r_t[i][ix['discharge']] = dt * float(data['battery_cost'])
            r_t[i][ix['ev_charge']] = r_t[i][ix['ev_discharge']] = dt * float(data['ev_cost'])
            r_t[i][ix['hp_power']] = dt * float(data.get('hp_cost', 0.))
            # All input blocks are positive definite when input_regularization > 0.
            R_t[i][i] = 2 * dt * input_regularization * np.eye(nu[i])
            pcost = float(data.get('p_cost', 0.))
            for name in ['charge','discharge','ev_charge','ev_discharge']:
                R_t[i][i][ix[name], ix[name]] += 2 * dt * pcost
            for tn, tan in trade_names[i]:
                a, aa = ix[tn], ix[tan]
                r_t[i][a] = -dt * float(data['p2p_price'][t])
                r_t[i][aa] = dt * float(data['trade_fee'])
                if not net_cost:
                    R_t[i][i][a, a] += 2 * dt * pcost
            if net_cost:
                R_t[i][i][ix['net'], ix['net']] += 2 * dt * pcost
            for name in q_names[i]:
                R_t[i][i][ix[name], ix[name]] += 2 * dt * float(data.get('q_cost', 0.))
            # Local constraints: own input bounds + own power balance + |trade| epigraph.
            bounds = {
                'buy':(0., grid_limit), 'sell':(0., grid_limit),
                'charge':(0., float(data['battery_power'][i])),
                'discharge':(0., float(data['battery_power'][i])),
                'ev_charge':(0., float(data['ev_power'][i]) * float(data['ev_availability'][i][t])),
                'ev_discharge':(0., float(data['ev_power'][i]) * float(data['ev_availability'][i][t])
                                * float(bool(data.get('ev_v2g', True)))),
                'hp_power':(0., float(data['hp_max_power'][i])),
            }
            for tn, tan in trade_names[i]:
                bounds[tn] = (-trade_limit, trade_limit)
                bounds[tan] = (0., trade_limit)
            if 'q_pv' in ix:
                q_max = float(data['generation'][i][t]) * _tan(data.get('pf_pv_min', 0.90))
                bounds['q_pv'] = (-q_max, q_max)
            lr, lb = [], []
            def row_constraint(coefs, rhs):
                rr = np.zeros(nu[i])
                for name, v in coefs.items():
                    rr[ix[name]] += v
                lr.append(rr)
                lb.append(float(rhs))
            for name, (lo, hi) in bounds.items():
                row_constraint({name:1.}, hi)
                row_constraint({name:-1.}, -lo)
            balance = {'buy':1.,'sell':-1., 'charge':-1.,'discharge':1.,
                       'ev_charge':-1.,'ev_discharge':1.,'hp_power':-1.}
            for tn, tan in trade_names[i]:
                balance[tn] = -1.
                row_constraint({tn:1., tan:-1.}, 0.)
                row_constraint({tn:-1., tan:-1.}, 0.)
            if net_cost:                     # net = sum of own trades
                own = {tn: 1. for tn, _ in trade_names[i]}
                row_constraint({**own, 'net': -1.}, 0.)
                row_constraint({**{k: -1. for k in own}, 'net': 1.}, 0.)
            # Preserve the Q=0 cross-section of the original 8-sided
            # BESS/EV active-reactive FOR polygons. At Q=0 the polygon
            # limits |P_net| to S_max*cos(pi/n), NOT to S_max.
            b_n = int(data.get('battery_polygon_sides',8))
            b_s = float(data.get('battery_smax',data['battery_power'])[i])
            b_active = b_s * math.cos(math.pi/b_n)
            row_constraint({'discharge':1.,'charge':-1.}, b_active)
            row_constraint({'discharge':-1.,'charge':1.}, b_active)
            e_n = int(data.get('ev_polygon_sides',8))
            e_s = float(data.get('ev_smax',data['ev_power'])[i])
            e_active = e_s * math.cos(math.pi/e_n)
            row_constraint({'ev_discharge':1.,'ev_charge':-1.}, e_active)
            row_constraint({'ev_discharge':-1.,'ev_charge':1.}, e_active)
            # The other sides of the same polygons, with reactive power.
            for qn, dis, ch, sides, s_act, on in (
                    ('q_batt', 'discharge', 'charge', b_n, b_active, 1.),
                    ('q_ev', 'ev_discharge', 'ev_charge', e_n, e_active, float(data['ev_availability'][i][t]))):
                if qn not in ix:
                    continue
                for k in range(sides):
                    a = 2 * math.pi * k / sides
                    ca, sa = round(math.cos(a), 15), round(math.sin(a), 15)
                    if sa:
                        row_constraint({dis: ca, ch: -ca, qn: sa}, s_act)
                if on == 0:                  # not plugged in: no reactive power either
                    row_constraint({qn: 1.}, 0.)
                    row_constraint({qn: -1.}, 0.)
            bal_rhs = float(data['demand'][i][t] - data['generation'][i][t])
            row_constraint(balance, bal_rhs)
            row_constraint({key:-v for key,v in balance.items()}, -bal_rhs)
            C_loc_t.append(np.vstack(lr))
            b_loc_t.append(np.asarray(lb))
        B.append(B_t)
        c.append(c_t)
        R.append(R_t)
        r.append(r_t)
        C_loc.append(C_loc_t)
        b_loc.append(b_loc_t)
        if t < T-1:
            Q.append([state_regularization * eye.copy() for _ in range(N)])
            q.append([np.zeros(nx) for _ in range(N)])
        # State bounds act on x[t+1]. Departure constraints update EV floors.
        xr, xb = [], []
        for (i, kind), idx in state_index.items():
            if kind == 'bess':
                cap = float(data['battery_capacity'][i])
                lo = float(data['soc_min_fraction']) * cap
                hi = float(data['soc_max_fraction']) * cap
            elif kind == 'ev':
                cap = float(data['ev_capacity'][i]) * float(data['ev_cap_factor'][i])
                lo = (.30 if data.get('season') == 'winter' else .20) * cap
                hi = cap
                if t + 1 < T and data['ev_availability'][i][t] == 1 and data['ev_availability'][i][t+1] == 0:
                    lo = max(lo, float(data['ev_soc_min_departure'][i]) * cap)
            else:
                lo = float(data['hp_T_min'])
                hi = float(data['hp_T_max'])
            xr.extend((eye[idx], -eye[idx]))
            xb.extend((hi, -lo))
        # Exact terminal SOC conditions, as in the legacy 48h optimization.
        # These rows occur only at the final step (Julia TV conversion accepts
        # time-varying state-constraint counts via block-diagonal C_x[t]).
        if t == T - 1:
            for (i, kind), idx in state_index.items():
                if (kind == 'bess' and data.get('cyclic_soc', True)) or (kind == 'ev' and data.get('ev_cyclic_soc', False)):
                    xr.extend((eye[idx], -eye[idx]))
                    xb.extend((x0[idx], -x0[idx]))
        C_x.append(np.vstack(xr))
        b_x.append(np.asarray(xb))
        # Shared constraints: each directed trading pair, followed by feeder rows.
        # Fixed row count m_u for all t (required by the Python constructor).
        shr, shb = [], []
        labels = []
        for a, b in edges:
            rr = [np.zeros(nu[i]) for i in range(N)]
            rr[a][controls[a][f'trade_{b}']] = 1.
            rr[b][controls[b][f'trade_{a}']] = 1.
            shr.append(rr)
            shb.append(float(clearing_epsilon_kw))
            labels.append(f'edge_{a}_{b}_pos')
            shr.append([-x for x in rr])
            shb.append(float(clearing_epsilon_kw))
            labels.append(f'edge_{a}_{b}_neg')
        if pool:                      # clearing: sum of net positions = 0
            rr = [np.zeros(nu[i]) for i in range(N)]
            for i in range(N):
                rr[i][controls[i]['pool']] = 1.
            for sign, tag in ((1., 'pos'), (-1., 'neg')):
                shr.append([sign * x for x in rr])
                shb.append(float(clearing_epsilon_kw))
                labels.append(f'pool_{tag}')
        if grid is not None:
            if any(int(b) not in range(grid['bus_count']) for b in data['agent_bus']):
                raise ValueError('Agent bus index is not a bus in the feeder')
            reactive = bool(data.get('reactive', True))
            f0, g0, L, drop, qdrop = _feeder_maps(grid, list(map(int, data['agent_bus'])))
            injection_constant = np.asarray(data['generation'],float)[:,t] - np.asarray(data['demand'],float)[:,t]
            const_flow = f0 + L @ injection_constant
            const_q = (g0 - L @ np.array([q_fixed[i][0][t] for i in range(N)])) if reactive else np.zeros(len(f0))
            # Injection_i = generation-demand -charge+discharge-ev_charge+ev_discharge-hp.
            inj_coef, qinj_coef = [], []
            for i in range(N):
                ci = np.zeros(nu[i])
                for name, sign in [('charge',-1),('discharge',1),('ev_charge',-1),
                                   ('ev_discharge',1),('hp_power',-1)]:
                    ci[controls[i][name]] = sign
                inj_coef.append(ci)
                qi = np.zeros(nu[i])
                for name in q_names[i]:
                    qi[controls[i][name]] = 1.
                qi[controls[i]['hp_power']] = -q_fixed[i][1]
                qinj_coef.append(qi)
            flow_coeff = [[L[k,i]*inj_coef[i] for i in range(N)] for k in range(len(f0))]
            q_coeff = [[L[k,i]*qinj_coef[i] for i in range(N)] for k in range(len(f0))]
            line_limit = float(data['line_limit_mva']) * math.cos(math.pi/8)   # 8-sided polygon as in network.py
            for k, edge in enumerate(grid['branches']):
                shr.append(flow_coeff[k]); shb.append(line_limit - const_flow[k]); labels.append(f'flow_{edge}_upper')
                shr.append([-v for v in flow_coeff[k]]); shb.append(line_limit + const_flow[k]); labels.append(f'flow_{edge}_lower')
                for side in (1, 2, 3, 5, 6, 7) if reactive else ():
                    ca, sa = math.cos(side * math.pi / 4), math.sin(side * math.pi / 4)
                    shr.append([ca * p_ + sa * q_ for p_, q_ in zip(flow_coeff[k], q_coeff[k])])
                    shb.append(line_limit - ca * const_flow[k] - sa * const_q[k]); labels.append(f'flow_{edge}_side{side}')
            for bus in range(grid['bus_count']):
                if bus == grid['root']:
                    continue
                voltage_const = float(grid['root_voltage'])**2 - drop[bus] @ const_flow - qdrop[bus] @ const_q
                voltage_coef = [-sum(drop[bus,k] * flow_coeff[k][i] + qdrop[bus,k] * q_coeff[k][i]
                                     for k in np.flatnonzero(drop[bus] + qdrop[bus]))
                                for i in range(N)]
                v_hi = float(grid['voltage_max'][bus]) ** 2
                v_lo = float(grid['voltage_min'][bus]) ** 2
                shr.append(voltage_coef); shb.append(v_hi - voltage_const); labels.append(f'voltage_{bus}_upper')
                shr.append([-v for v in voltage_coef]); shb.append(voltage_const - v_lo); labels.append(f'voltage_{bus}_lower')
        C_u.append([np.vstack([rr[i] for rr in shr]) for i in range(N)])
        b_u.append(np.asarray(shb))
        if t == 0:
            shared_labels = labels
        elif labels != shared_labels:
            raise AssertionError('Shared constraint ordering changed across timesteps')
    kwargs = dict(A=A,B=B,Q=Q,R=R,P=P,c=c,q=q,r=r,p=p,
                  C_x=C_x,b_x=b_x,C_loc=C_loc,b_loc=b_loc,C_u=C_u,b_u=b_u)
    return dict(kwargs=kwargs, x0=x0, state_index=state_index, state_names=state_names,
                controls=controls, peers=peers, trade_names=trade_names, shared_labels=shared_labels,
                choices=dict(clearing_epsilon_kw=clearing_epsilon_kw,
                             state_regularization=state_regularization,
                             input_regularization=input_regularization), grid=grid)


def build_game(data: dict, *, grid: dict | None = None,
               clearing_epsilon_kw: float = 0.,
               state_regularization: float = 1e-9,
               input_regularization: float = 1e-9) -> GameBundle:
    """Game matrices as a plain container (field names follow DyNECT's DynLQGameTV)."""
    a = assemble_game(data, grid=grid, clearing_epsilon_kw=clearing_epsilon_kw,
                      state_regularization=state_regularization,
                      input_regularization=input_regularization)
    game = SimpleNamespace(N=len(a['controls']), T_hor=len(a['kwargs']['A']), nx=len(a['x0']),
                           nu=[len(c) for c in a['controls']], **a['kwargs'])
    return GameBundle(game, a['x0'], data, grid, a['state_names'], a['state_index'],
                      a['controls'], a['peers'], a['shared_labels'], a['choices'], a['trade_names'])




def unpack_controls(bundle: GameBundle, u) -> list[dict[str, np.ndarray]]:
    """Turn agent-major stacked decisions into named T-length arrays."""
    u = np.asarray(u, float).reshape(-1)
    expected = bundle.T * sum(bundle.game.nu)
    if u.size != expected:
        raise ValueError(f'Expected {expected} decisions, got {u.size}')
    result = []
    cursor = 0
    for ctl in bundle.controls:
        mat = u[cursor:cursor+bundle.T*len(ctl)].reshape(bundle.T, len(ctl))
        result.append({name: mat[:, idx].copy() for name, idx in ctl.items()})
        cursor += bundle.T * len(ctl)
    return result


def rollout_states(bundle: GameBundle, u) -> np.ndarray:
    """Simulate x[0:T] from game dynamics for any stacked control vector."""
    us = unpack_controls(bundle, u)
    x = np.zeros((bundle.T+1, bundle.game.nx))
    x[0] = bundle.x0
    for t in range(bundle.T):
        x[t+1] = bundle.game.A[t] @ x[t] + bundle.game.c[t]
        for i in range(bundle.N):
            ui = np.array([us[i][name][t] for name in bundle.controls[i]])
            x[t+1] += bundle.game.B[t][i] @ ui
    return x


Q_NAMES = ('q_pv', 'q_batt', 'q_ev')
COST_PARTS = ('grid', 'market', 'wear', 'fee', 'regularisation', 'reactive', 'storage_value')


def cost_components(bundle: GameBundle, u, *, first_day: bool = True) -> dict[str, np.ndarray]:
    """Cost per prosumer [EUR], split. The sum is the cost J_i used everywhere.

    grid            buy - sell            market  settlement at the P2P price (sale = negative)
    wear            battery + EV          fee     trade fee on |trade|
    regularisation  p_cost * (P^2 terms)  reactive  q_cost * (Q^2 terms)
    storage_value  - value of stored BESS/EV energy
    """
    dt, data = float(bundle.data['dt']), bundle.data
    Te = int(data.get('T_eval', bundle.T)) if first_day else bundle.T
    control, states = unpack_controls(bundle, u), rollout_states(bundle, u)
    buy_p, sell_p, p2p = (np.asarray(data[k], float)[:Te] for k in ('buy_price', 'sell_price', 'p2p_price'))
    out = {k: np.zeros(bundle.N) for k in COST_PARTS}
    for i in range(bundle.N):
        z = {k: v[:Te] for k, v in control[i].items()}
        net = [z[a] for a, _ in bundle.trade_names[i]]
        out['grid'][i] = dt * (buy_p @ z['buy'] - sell_p @ z['sell'])
        out['market'][i] = -dt * sum(p2p @ q for q in net)
        out['wear'][i] = dt * (data['battery_cost'] * (z['charge'] + z['discharge']).sum()
                               + data.get('ev_cost', 0.) * (z['ev_charge'] + z['ev_discharge']).sum()
                               + data.get('hp_cost', 0.) * z['hp_power'].sum())
        out['fee'][i] = dt * data['trade_fee'] * sum(z[b].sum() for _, b in bundle.trade_names[i])
        out['regularisation'][i] = dt * data.get('p_cost', 0.) * sum(
            float(v @ v) for v in (z['charge'], z['discharge'], z['ev_charge'], z['ev_discharge'],
                                   *([z['net']] if 'net' in z else net)))
        out['reactive'][i] = dt * data.get('q_cost', 0.) * sum(float(z[q] @ z[q]) for q in Q_NAMES if q in z)
        if (i, 'ev') in bundle.state_index and (first_day or not data.get('ev_cyclic_soc', False)):
            k = bundle.state_index[i, 'ev']
            out['storage_value'][i] -= data['ev_terminal_price'] * (states[Te, k] - states[0, k])
        if first_day and (i, 'bess') in bundle.state_index:
            k = bundle.state_index[i, 'bess']
            value = data['ev_terminal_price'] * data['ev_eta_charge'] / data['eta_charge']
            out['storage_value'][i] -= value * (states[Te, k] - states[0, k])
    return out


def evaluated_costs(bundle: GameBundle, u, *, first_day: bool = True) -> np.ndarray:
    """J_i [EUR]: sum of cost_components."""
    return sum(cost_components(bundle, u, first_day=first_day).values())


def injections(bundle: GameBundle, u) -> tuple[np.ndarray, np.ndarray]:
    """(P [kW], Q [kvar]) injection per prosumer and step, positive = export / capacitive."""
    z = unpack_controls(bundle, u)
    d = bundle.data
    P = np.array([np.asarray(d['generation'][i], float) - np.asarray(d['demand'][i], float)
                  - z[i]['charge'] + z[i]['discharge'] - z[i]['ev_charge'] + z[i]['ev_discharge']
                  - z[i]['hp_power'] for i in range(bundle.N)])
    Q = []
    for i in range(bundle.N):
        load, tan_hp = _q_fixed(d, i)
        Q.append(sum((z[i][q] for q in Q_NAMES if q in z[i]), np.zeros(bundle.T)) - load - tan_hp * z[i]['hp_power'])
    return P, np.array(Q)


def feeder_results(inj, grid: dict, agent_bus, line_limit_mva: float, *, reactive: bool = True) -> dict:
    """Feeder check for given (P, Q) injections, same limits as the shared constraints.

    max_loading: largest side of the 8-sided polygon / its limit (1 = limit reached)."""
    p0, q0, L, Dp, Dq = _feeder_maps(grid, list(map(int, agent_bus)))
    P = p0[:, None] + L @ np.asarray(inj[0], float)
    Q = (q0[:, None] + L @ np.asarray(inj[1], float)) if reactive else np.zeros_like(P)
    a = np.arange(8) * math.pi / 4
    load = (np.cos(a)[:, None, None] * P + np.sin(a)[:, None, None] * Q).max(axis=0) / (
        line_limit_mva * math.cos(math.pi / 8))
    vsq = float(grid['root_voltage'])**2 - Dp @ P - Dq @ Q
    keep = np.arange(grid['bus_count']) != grid['root']
    hi = (grid['voltage_max'][:, None]**2 - vsq)[keep]
    lo = (vsq - grid['voltage_min'][:, None]**2)[keep]
    k, t = np.unravel_index(int(load.argmax()), load.shape)
    return dict(max_loading=float(load.max()), worst_line=str(grid['branches'][k]), worst_t=int(t),
                max_mva=float(np.hypot(P, Q).max()),
                v_min=float(np.sqrt(vsq[keep].min())), v_max=float(np.sqrt(vsq[keep].max())),
                voltage_margin=float(min(hi.min(), lo.min())),
                within_limits=bool(load.max() <= 1 + 1e-7 and min(hi.min(), lo.min()) >= -1e-7))


def aggregate_to_hour(data: dict, target_dt: float = 1.0):
    """Aggregate 24h source data. This changes temporal resolution (not exact)."""
    d = copy.deepcopy(data)
    old_dt = float(d['dt'])
    factor = int(round(target_dt / old_dt))
    if factor < 1 or not np.isclose(factor * old_dt, target_dt, atol=1e-12):
        raise ValueError('Target timestep must be an integer multiple of source timestep')
    T0 = len(d['buy_price'])
    Te = int(d.get('T_eval', T0))
    if T0 % factor or Te % factor:
        raise ValueError('Horizon and evaluation horizon must divide target timestep')
    n = len(d['demand']); T = T0 // factor
    for key in ('demand', 'generation', 'hp_base_power', 'hp_q_heat'):
        d[key] = np.asarray(d[key],float).reshape(n,T,factor).mean(axis=2)
    d['ev_driving_load'] = np.asarray(d['ev_driving_load'],float).reshape(n,T,factor).sum(axis=2)
    av = np.asarray(d['ev_availability'],int).reshape(n,T,factor)
    mixed = (av.min(axis=2) != av.max(axis=2))
    d['ev_availability'] = av.min(axis=2).astype(int)  # conservative if mixed
    for key in ('buy_price', 'sell_price', 'p2p_price'):
        d[key] = np.asarray(d[key],float).reshape(T,factor).mean(axis=1)
    d.update(dt=float(target_dt),resolution_h=float(target_dt),T=T,T_eval=Te//factor)
    return d, mixed
