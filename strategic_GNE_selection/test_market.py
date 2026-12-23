"""Checks of the pool market and the conic solver on a small synthetic game (no data files, < 1 min).

    python -m pytest strategic_GNE_selection/test_market.py -q
"""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
from conic import ConicGame, fairness_value  # noqa: E402
from p2p.setup import build_game, cost_components, feeder_results, injections  # noqa: E402

N, T = 4, 6


def data(market='pool', p_cost=1e-3, edges=None):
    rng = np.random.default_rng(1)
    pv = np.array([0, 1, 4, 5, 2, 0.])
    return dict(
        market=market, edges=[] if market == 'pool' else edges,
        demand=1 + 2 * rng.random((N, T)), generation=np.outer([2, 0, 1.5, 0], pv),
        ev_driving_load=np.zeros((N, T)), ev_availability=np.ones((N, T), int),
        hp_base_power=np.zeros((N, T)), hp_q_heat=np.zeros((N, T)),
        buy_price=np.array([.28, .30, .27, .27, .35, .33]), sell_price=np.full(T, .10),
        p2p_price=np.array([.19, .20, .185, .185, .225, .215]), dt=1., grid_limit=100., trade_limit=50.,
        battery_capacity=[10., 0, 0, 5.], battery_power=[4., 0, 0, 2.], initial_soc=[3., 0, 0, 1.5],
        ev_capacity=[0.] * N, ev_cap_factor=[1.] * N, ev_power=[0.] * N, ev_initial_soc=[0.] * N,
        ev_soc_min_departure=[0.] * N, hp_max_power=[0.] * N, hp_T_init=[20.] * N, hp_T_min=19., hp_T_max=23.,
        soc_min_fraction=.1, soc_max_fraction=.95, season='summer', eta_charge=.95, eta_discharge=.95,
        ev_eta_charge=.95, ev_eta_discharge=.95, battery_cost=.005, ev_cost=.005, hp_cost=0., p_cost=p_cost, q_cost=1e-4,
        trade_fee=.001, ev_terminal_price=.3, cyclic_soc=True, ev_cyclic_soc=False, ev_v2g=True,
        agent_bus=[1, 2, 3, 4], line_limit_mva=1.)


GRID = dict(name='line', root=0, bus_count=5, branches=[(0, 1), (1, 2), (2, 3), (3, 4)],
            r_ohm=np.full(4, .05), x_ohm=np.full(4, .02),
            p_load_mw=np.zeros(5), q_load_mvar=np.zeros(5), voltage_kv=np.full(5, .4),
            voltage_min=np.full(5, .9), voltage_max=np.full(5, 1.1), root_voltage=1.)


def game(d, grid=None):
    return ConicGame(build_game(d, grid=grid, state_regularization=0., input_regularization=0.))


def jbar(G):
    return G.model_costs(G.weighted(np.ones(N), no_trade=True))


def test_pool_clears_and_costs_add_up():
    G = game(data())
    z = G.weighted(np.ones(N))
    q = z[G.trade_cols].reshape(N, T)
    assert np.abs(q).max() > 0.1 and np.abs(q.sum(0)).max() < 1e-7
    np.testing.assert_allclose(sum(cost_components(G.case, z[:G.n_u]).values()), G.model_costs(z), atol=1e-7)
    assert abs(cost_components(G.case, z[:G.n_u])['market'].sum()) < 1e-7      # payments cancel


@pytest.mark.parametrize('name', ['SW', 'SW_IR', 'NBS', 'MM', 'LMM'])
def test_pool_equals_all_to_all_with_regularisation(name):
    full = list(itertools.combinations(range(N), 2))
    J = []
    for G in (game(data()), game(dict(data('bilateral', edges=full), trade_cost_on='net'))):
        z, _ = G.polish(G.rule(name, jbar(G))[0])
        assert G.verify(z)['is_GNE']
        J.append(G.model_costs(z))
    np.testing.assert_allclose(J[0], J[1], atol=2e-4)


def test_pool_equals_complete_graph_without_regularisation():
    full = list(itertools.combinations(range(N), 2))
    a, b = game(data(p_cost=0.)), game(data('bilateral', 0., full))
    assert a.model_costs(a.weighted(np.ones(N))).sum() == pytest.approx(
        b.model_costs(b.weighted(np.ones(N))).sum(), abs=1e-6)


def test_nbs_newton_equals_cone_solution():
    G = game(data())
    J = jbar(G)
    z, w, _, info = G.nbs_newton(J, G.rule('MM', J)[0])
    assert info['iterations'] < 15 and abs(G.certificate('NBS', z, w, J)) < 1e-5
    np.testing.assert_allclose(G.model_costs(z), G.model_costs(G.rule('NBS', J)[0]), atol=1e-4)


def test_ks_and_scaled_rules():
    G = game(data())
    J = jbar(G)
    best = [G.ideal(J, i) for i in range(N)]
    star = np.array([b[0] for b in best])
    assert all(-1e-6 < b[1] - b[0] < 1e-5 for b in best)
    a = 1 / np.maximum(star, 1e-3)
    z, w, _, _ = G.rule('MM', J, a=a)
    z, _ = G.polish(z)
    ks = (a * (J - G.model_costs(z))).min()
    assert G.verify(z)['is_GNE'] and 0 < ks <= 1 + 1e-6
    assert -1e-6 < G.certificate('MM', z, w, J, a=a) < 1e-5
    for r in ('SW', 'NBS', 'MM', 'SW_IR'):                       # nobody beats KS on its own criterion
        assert (a * (J - G.model_costs(G.rule(r, J)[0]))).min() <= ks + 5e-3
    z, w, _, _ = G.rule('MM', np.zeros(N))                       # Hall Table 1: min max J_i
    z, _ = G.polish(z)
    assert G.verify(z)['is_GNE'] and -1e-6 < G.certificate('MM', z, w, np.zeros(N)) < 1e-4
    assert G.model_costs(z).max() <= G.model_costs(G.weighted(np.ones(N))).max() + 1e-5


def test_no_trade_is_a_gne():
    G = game(data())
    assert G.verify(G.weighted(np.ones(N), no_trade=True))['is_GNE']


@pytest.mark.parametrize('name', ['SW', 'SW_IR', 'NBS', 'MM', 'LMM'])
def test_rules_are_certified_gnes(name):
    G = game(data())
    J = jbar(G)
    z, w, _, _ = G.rule(name, J)
    z, _ = G.polish(z)
    assert G.verify(z)['is_GNE']
    assert -1e-6 < G.certificate(name, z, w, J) < 1e-4
    if name != 'SW':
        assert (J - G.model_costs(z)).min() > -1e-6


def test_each_rule_is_best_on_its_own_criterion():
    G = game(data())
    J = jbar(G)
    U = {n: J - G.model_costs(G.rule(n, J)[0]) for n in ('SW', 'SW_IR', 'NBS', 'MM')}
    for r in ('SW', 'NBS', 'MM'):
        assert all(fairness_value(r, U[r]) >= fairness_value(r, U[o]) - 5e-3 for o in U)


def test_feeder_multipliers_only_when_binding():
    d = data()
    G = game(d)
    free = G.weighted(np.ones(N))
    r = feeder_results(injections(G.case, free[:G.n_u]), GRID, d['agent_bus'], 1.)
    G1 = game(d, GRID)
    z, _, mult, _ = G1.rule('SW', jbar(G1))
    assert r['within_limits'] and not mult                       # not binding: same optimum
    np.testing.assert_allclose(G1.model_costs(z), G.model_costs(free), atol=1e-5)
    d['line_limit_mva'] = 0.8 * r['max_loading'] * 1.            # now tighter than the free optimum
    G2 = game(d, GRID)
    z, _, mult, _ = G2.rule('SW', jbar(G2))
    r2 = feeder_results(injections(G2.case, z[:G2.n_u]), GRID, d['agent_bus'], d['line_limit_mva'])
    assert mult and mult[0][0].startswith('flow') and r2['max_loading'] == pytest.approx(1, abs=1e-6)
    assert G2.model_costs(z).sum() > G.model_costs(free).sum()


def test_reactive_power_only_moves_when_the_feeder_binds():
    d = data()
    G = game(d)
    z = G.weighted(np.ones(N))
    P, Q = injections(G.case, z[:G.n_u])
    np.testing.assert_allclose(Q, -np.asarray(d['demand']) * np.tan(np.arccos(.95)), atol=1e-4)
    grid = dict(GRID, voltage_min=np.full(5, feeder_results((P, Q), GRID, d['agent_bus'], 1.)['v_min'] + 2e-3))
    G2 = game(d, grid)
    P2, Q2 = injections(G2.case, G2.weighted(np.ones(N))[:G2.n_u])
    assert np.abs(Q2 - Q).max() > 1e-2


def test_feeder_agrees_with_network_py():
    import network
    grid = network.load_network('lv5')
    from p2p.setup import load_grid
    rng = np.random.default_rng(0)
    bus, P, Q = [5, 40, 90], rng.normal(0, 20, (3, 5)), rng.normal(0, 8, (3, 5))
    load = network.load_network
    network.load_network = lambda topology=None: load('lv5')
    try:
        ref = network.evaluate_feeder(P, bus, 5, grid['line_limit_mva'], Q)
    finally:
        network.load_network = load
    r = feeder_results((P, Q), load_grid('lv5'), bus, grid['line_limit_mva'])
    assert r['max_mva'] == pytest.approx(max(ref['apparent_mva'].values()), abs=1e-9)
    v = [x for k, x in ref['voltage_pu'].items() if not k.startswith('(0,')]
    assert (r['v_min'], r['v_max']) == pytest.approx((min(v), max(v)), abs=1e-9)


def test_profiles_follow_the_local_clock():
    import scenarios as S
    clock = S._profile_clock()
    for day in ('2016-01-14', '2016-06-14', '2016-10-14'):
        rows = S._day_rows(day)
        assert (clock.index[np.searchsorted(clock.values, rows)] == S._clock(day)).all()
    assert len(S._day_rows('2016-03-27')) == len(S._day_rows('2016-10-30')) == 96
    # 00:00 local = 23:00 UTC (winter) / 22:00 UTC (summer) of the day before
    assert S._utc_rows('2016-01-14')[0] == 13 * 96 - 4 and S._utc_rows('2016-06-14')[0] == 165 * 96 - 8
