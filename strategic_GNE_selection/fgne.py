"""Fair GNE selection on the full (unreduced) bilateral P2P game.

Target: Hall, Nax & Bolognani (2026), problem (10):  x^f-GNE in argmin f(x*) s.t. x* in S^GNE,
for f in {SW, MM (Hall Table 1), MM on loss (ours), NBS}.

Method (Lemma 1 of the method note): with decoupled costs J_i(x_i) and f non-decreasing in every
J_i, a Pareto-efficient minimiser of f over the joint feasible set K is a GNE and therefore solves
(10). Every reported point is additionally checked against Hall Def. 1 by exact best responses.

The game is solved in sparse, non-condensed form: decisions u and the owned states x are both
variables, with the dynamics as equality constraints. Decision layout of u matches the condensed
`StrategicGame` (agent-major, time-major within an agent), so `evaluated_costs` applies unchanged.
"""
from __future__ import annotations

import math
import time

import os

import numpy as np
import scipy.sparse as sp


def _gp():
    import gurobipy as gp
    return gp


_ENV = None


def _env():
    global _ENV
    if _ENV is None:
        gp = _gp()
        params = {'OutputFlag': 0}
        if os.environ.get('P2P_GRB_THREADS'):          # batch_fgne.py --workers
            params['Threads'] = int(os.environ['P2P_GRB_THREADS'])
        _ENV = gp.Env(params=params)
    return _ENV


class SparseGame:
    """Sparse QP form of a p2p.setup GameBundle (states kept as variables)."""

    def __init__(self, case, *, cost_scale=None):
        g = case.game
        self.case, self.N, self.T = case, case.N, case.T
        N, T, nx, nu = case.N, case.T, g.nx, list(g.nu)
        own = {k: i for (i, _), k in case.state_index.items()}
        if sorted(own) != list(range(nx)):
            raise ValueError('Every state must have exactly one owner')
        self.states = [[a for a in range(nx) if own[a] == i] for i in range(N)]
        # ---- variable layout: u (as condensed), then owned states x[1..T] per agent
        self.uoff = np.cumsum([0] + [T * n for n in nu])[:-1]
        self.n_u = int(sum(T * n for n in nu))
        xoff, pos = [], self.n_u
        for i in range(N):
            xoff.append(pos)
            pos += T * len(self.states[i])
        self.xoff, self.n = xoff, pos
        self.cols = [np.r_[np.arange(self.uoff[i], self.uoff[i] + T * nu[i]),
                           np.arange(xoff[i], xoff[i] + T * len(self.states[i]))].astype(int)
                     for i in range(N)]

        def ucol(i, t, k):
            return int(self.uoff[i] + t * nu[i] + k)

        def xcol(a, t):  # state a at time t = 1..T
            i = own[a]
            return int(xoff[i] + (t - 1) * len(self.states[i]) + self.states[i].index(a))

        self.ucol, self.xcol = ucol, xcol
        x0 = np.asarray(case.x0, float)
        # ---- dynamics (equalities)
        Ei, Ej, Ev, be = [], [], [], []
        row = 0
        for t in range(T):
            for a in range(nx):
                i = own[a]
                Ei.append(row); Ej.append(xcol(a, t + 1)); Ev.append(1.0)
                rhs = float(g.c[t][a])
                for b in range(nx):
                    v = float(g.A[t][a, b])
                    if v == 0:
                        continue
                    if own[b] != i:
                        raise ValueError('Dynamics couple players; sparse form assumes block structure')
                    if t == 0:
                        rhs += v * x0[b]
                    else:
                        Ei.append(row); Ej.append(xcol(b, t)); Ev.append(-v)
                for j in range(N):
                    Bj = g.B[t][j][a, :]
                    if np.any(Bj != 0) and j != i:
                        raise ValueError('Input of one player drives another player\'s state')
                    for k in np.flatnonzero(Bj):
                        Ei.append(row); Ej.append(ucol(j, t, k)); Ev.append(-float(Bj[k]))
                be.append(rhs)
                row += 1
        self.Aeq = sp.csr_matrix((Ev, (Ei, Ej)), shape=(row, self.n))
        self.beq = np.asarray(be)
        # ---- inequalities: local, state, shared
        Ii, Ij, Iv, bi, kind = [], [], [], [], []
        row = 0
        for t in range(T):
            for i in range(N):
                C, b = np.asarray(g.C_loc[t][i]), np.asarray(g.b_loc[t][i])
                for r in range(len(b)):
                    for k in np.flatnonzero(C[r]):
                        Ii.append(row); Ij.append(ucol(i, t, k)); Iv.append(float(C[r, k]))
                    bi.append(float(b[r])); kind.append('local'); row += 1
            C, b = np.asarray(g.C_x[t]), np.asarray(g.b_x[t])
            for r in range(len(b)):
                for a in np.flatnonzero(C[r]):
                    Ii.append(row); Ij.append(xcol(a, t + 1)); Iv.append(float(C[r, a]))
                bi.append(float(b[r])); kind.append('state'); row += 1
            for r in range(len(g.b_u[t])):
                for i in range(N):
                    Cr = np.asarray(g.C_u[t][i])[r]
                    for k in np.flatnonzero(Cr):
                        Ii.append(row); Ij.append(ucol(i, t, k)); Iv.append(float(Cr[k]))
                bi.append(float(g.b_u[t][r])); kind.append('shared'); row += 1
        self.Ain = sp.csr_matrix((Iv, (Ii, Ij)), shape=(row, self.n))
        self.bin = np.asarray(bi)
        # ---- player costs: 1/2 z'P_i z + c_i'z (+ offset k_i to EUR)
        self.P, self.c = [], []
        for i in range(N):
            Pi_r, Pi_c, Pi_v = [], [], []
            ci = np.zeros(self.n)
            for t in range(T):
                for j in range(N):
                    if j != i and np.any(np.asarray(g.R[t][i][j]) != 0):
                        raise ValueError('Cross-player input cost: costs are not decoupled')
                Rii = np.asarray(g.R[t][i][i])
                for k, l in zip(*np.nonzero(Rii)):
                    Pi_r.append(ucol(i, t, k)); Pi_c.append(ucol(i, t, l)); Pi_v.append(float(Rii[k, l]))
                rt = np.asarray(g.r[t][i])
                for k in np.flatnonzero(rt):
                    ci[ucol(i, t, k)] += float(rt[k])
            for t in range(1, T + 1):
                Qt = np.asarray(g.Q[t - 1][i]) if t < T else np.asarray(g.P[i])
                qt = np.asarray(g.q[t - 1][i]) if t < T else np.asarray(g.p[i])
                for a, b in zip(*np.nonzero(Qt)):
                    if own[a] != i or own[b] != i:
                        raise ValueError('State cost on another player\'s state')
                    Pi_r.append(xcol(a, t)); Pi_c.append(xcol(b, t)); Pi_v.append(float(Qt[a, b]))
                for a in np.flatnonzero(qt):
                    if own[a] != i:
                        raise ValueError('State cost on another player\'s state')
                    ci[xcol(a, t)] += float(qt[a])
            Pi = sp.csr_matrix((Pi_v, (Pi_r, Pi_c)), shape=(self.n, self.n))
            self.P.append(((Pi + Pi.T) * 0.5).tocsr())
            self.c.append(ci)
        z0 = self.lift(np.zeros(self.n_u))
        self.k = self.physical_costs(z0) - self.model_costs(z0, offset=False)
        self.trade_pairs = self._trade_pairs()

    # ---------- basic maps
    def lift(self, u):
        """Full z from decisions u (states rolled out with the game dynamics)."""
        from p2p.setup import rollout_states
        u = np.asarray(u, float).ravel()
        x = rollout_states(self.case, u)
        z = np.zeros(self.n)
        z[:self.n_u] = u
        for i in range(self.N):
            for t in range(1, self.T + 1):
                for a in self.states[i]:
                    z[self.xcol(a, t)] = x[t, a]
        return z

    def model_costs(self, z, *, offset=True):
        z = np.asarray(z, float)
        J = np.array([0.5 * z @ (self.P[i] @ z) + self.c[i] @ z for i in range(self.N)])
        return J + self.k if offset else J

    def physical_costs(self, z):          # whole horizon = the cost the players minimise
        from p2p.setup import evaluated_costs
        return np.asarray(evaluated_costs(self.case, np.asarray(z)[:self.n_u], first_day=False), float)

    def feasibility(self, z):
        z = np.asarray(z, float)
        e = np.abs(self.Aeq @ z - self.beq).max(initial=0.0)
        v = np.maximum(self.Ain @ z - self.bin, 0).max(initial=0.0)
        return float(max(e, v))

    def _trade_pairs(self):
        edges = [tuple(sorted(map(int, e))) for e in self.case.data['edges']]
        out = []
        for a, b in edges:
            ka = self.case.controls[a][f'trade_{b}']
            kb = self.case.controls[b][f'trade_{a}']
            out.append((np.array([self.ucol(a, t, ka) for t in range(self.T)]),
                        np.array([self.ucol(b, t, kb) for t in range(self.T)])))
        return out

    def trades(self, z):
        return np.vstack([np.asarray(z)[ia] for ia, _ in self.trade_pairs])

    # ---------- models
    def _model(self, name):
        gp = _gp()
        m = gp.Model(name, env=_env())
        z = m.addMVar(self.n, lb=-gp.GRB.INFINITY, name='z')
        m.addMConstr(self.Aeq, z, '=', self.beq)
        m.addMConstr(self.Ain, z, '<', self.bin)
        return m, z

    @staticmethod
    def _check(m, tag):
        gp = _gp()
        if m.Status != gp.GRB.OPTIMAL:
            raise RuntimeError(f'{tag}: Gurobi status {m.Status}')

    def _fix_trades(self, m, z, q):
        for k, (ia, ib) in enumerate(self.trade_pairs):
            m.addConstr(z[ia] == q[k])
            m.addConstr(z[ib] == -q[k])

    QP_METHOD = 1   # dual simplex: vertex-accurate optimum, needed for exact optimal faces

    def weighted(self, w, *, fixed_trades=None):
        """argmin_{z in K} sum_i w_i J_i (exact QP). w > 0: a normalized equilibrium."""
        w = np.asarray(w, float)
        if np.any(w < 0):
            raise ValueError('weights must be non-negative')
        m, z = self._model('weighted')
        m.Params.Method = self.QP_METHOD
        if fixed_trades is not None:
            self._fix_trades(m, z, fixed_trades)
        Pw = sum(w[i] * self.P[i] for i in range(self.N))
        cw = sum(w[i] * self.c[i] for i in range(self.N))
        m.setObjective(0.5 * (z @ Pw @ z) + cw @ z)
        m.optimize()
        gp = _gp()
        if m.Status != gp.GRB.OPTIMAL and fixed_trades is None and w.max() > 0:
            # K does not depend on w, so a non-optimal status is numerical (seen with very
            # uneven dual weights): retry with weights scaled to max 1, presolve off and
            # NumericFocus, then barrier with crossover (still a vertex solution).
            ws = w / w.max()
            Pw = sum(ws[i] * self.P[i] for i in range(self.N))
            cw = sum(ws[i] * self.c[i] for i in range(self.N))
            for method in (self.QP_METHOD, 2):
                m, z = self._model('weighted_retry')
                m.Params.Method, m.Params.NumericFocus, m.Params.Presolve = method, 3, 0
                m.setObjective(0.5 * (z @ Pw @ z) + cw @ z)
                m.optimize()
                if m.Status == gp.GRB.OPTIMAL:
                    break
        self._check(m, 'weighted QP')
        zs = np.asarray(z.X, float)
        return zs

    # ---------- Lemma 2: optimal face of a weighted problem
    def face_lp(self, w, zstar, objective, *, extra=None, tol=1e-8, sense='min'):
        """Optimise an affine function of the player costs over the optimal face of weights w.

        On the face P_w z = P_w z*, c_w'z = c_w'z*, every J_i is affine (Lemma 2):
        J_i(z) = J_i(z*) + (P_i z* + c_i)'(z - z*). `objective(gp, Jaff, model)` returns the
        expression to optimise, Jaff being a list of affine Gurobi expressions of the costs.
        """
        gp = _gp()
        w = np.asarray(w, float)
        w = w / w[w > 0].min()      # tolerance on sum w_i J_i is then <= tol EUR for every player
        Pw = sum(w[i] * self.P[i] for i in range(self.N)).tocsr()
        cw = sum(w[i] * self.c[i] for i in range(self.N))
        rows = np.flatnonzero(np.diff(Pw.indptr))
        Pr = Pw[rows]
        target = Pr @ zstar
        for scale in (1, 10, 100):
            m, z = self._model('face')
            t = tol * scale
            m.addMConstr(Pr, z, '<', target + t)
            m.addMConstr(Pr, z, '>', target - t)
            cv = float(cw @ zstar)
            m.addConstr(cw @ z <= cv + t)
            J0 = self.model_costs(zstar)
            Jaff = [float(J0[i]) + (self.P[i] @ zstar + self.c[i]) @ z
                    - float((self.P[i] @ zstar + self.c[i]) @ zstar) for i in range(self.N)]
            obj = objective(gp, Jaff, m)
            m.setObjective(obj, gp.GRB.MINIMIZE if sense == 'min' else gp.GRB.MAXIMIZE)
            m.optimize()
            if m.Status == gp.GRB.OPTIMAL:
                return np.asarray(z.X, float), float(m.ObjVal)
        raise RuntimeError(f'face LP failed, status {m.Status}')

    def cost_range_on_face(self, w, zstar):
        """Lemma 2 certificate: range of each J_i over the optimal face."""
        out = []
        for i in range(self.N):
            _, lo = self.face_lp(w, zstar, lambda gp, J, m, i=i: J[i], sense='min')
            _, hi = self.face_lp(w, zstar, lambda gp, J, m, i=i: J[i], sense='max')
            out.append((lo, hi))
        return np.array(out)

    # ---------- Hall Def. 1: exact best responses
    def best_response(self, z, i):
        gp = _gp()
        z = np.asarray(z, float)
        cols = self.cols[i]
        mask = np.zeros(self.n, bool); mask[cols] = True
        res = []
        m = gp.Model('br', env=_env())
        y = m.addMVar(len(cols), lb=-gp.GRB.INFINITY)
        for A, b, s in ((self.Aeq, self.beq, '='), (self.Ain, self.bin, '<')):
            Ai = A[:, cols]
            rhs = b - A[:, ~mask] @ z[~mask]
            keep = np.flatnonzero(np.diff(Ai.tocsr().indptr))
            m.addMConstr(Ai.tocsr()[keep], y, s, rhs[keep])
        Pi = self.P[i][cols][:, cols]
        m.setObjective(0.5 * (y @ Pi @ y) + self.c[i][cols] @ y)
        m.optimize(); self._check(m, f'best response {i}')
        v = z.copy(); v[cols] = np.asarray(y.X, float)
        return v

    def verify(self, z, *, feas_tol=1e-6, gap_abs=1e-5, gap_rel=1e-7):
        z = np.asarray(z, float)
        feas = self.feasibility(z)
        J = self.model_costs(z)
        Jp = self.physical_costs(z)
        worst, ok = 0.0, feas <= feas_tol
        for i in range(self.N):
            v = self.best_response(z, i)
            gain_m = J[i] - self.model_costs(v)[i]
            gain_p = Jp[i] - self.physical_costs(v)[i]
            tol = gap_abs + gap_rel * max(1.0, abs(Jp[i]))
            worst = max(worst, gain_m, gain_p)
            ok &= bool(gain_m <= tol and gain_p <= tol)
        return dict(is_GNE=bool(ok), max_violation=feas, max_br_gain_eur=float(worst),
                    model_minus_physical=float(np.abs(J - Jp).max()))

    def polish(self, z, *, rounds=20, tol=1e-9, feas_tol=1e-6):
        """Best-response polish. Replacing player i's decisions by its exact best response leaves every
        other J_j unchanged (decoupled costs). From a feasible z each accepted step is therefore a
        Pareto improvement, so any f non-decreasing in the costs cannot get worse (Lemma 1, step i).
        From a slightly infeasible z (e.g. a barrier iterate) best responses are also accepted when
        z is infeasible, which restores feasibility player by player. Stops when z is feasible and
        no player gains more than `tol`."""
        z = np.asarray(z, float).copy()
        J0 = self.model_costs(z)
        for r in range(rounds):
            changed = False
            for i in range(self.N):
                try:
                    v = self.best_response(z, i)
                except RuntimeError:
                    continue
                if (self.feasibility(z) > feas_tol
                        or self.model_costs(z)[i] - self.model_costs(v)[i] > tol):
                    z, changed = v, True
            if not changed:
                break
        return z, dict(rounds=r + 1, max_improvement_eur=float((J0 - self.model_costs(z)).max()),
                       feasible=bool(self.feasibility(z) <= feas_tol))


# ======================= f-GNE computations =======================

def mm_dual_bound(G, a, cvec, *, iters=200, tol=1e-9, verbose=False):
    """Certified lower bound for MM* = min_{z in K} max_i a_i (J_i - c_i).

    Lagrangian dual: MM* = max_{lam in simplex} d(lam), d(lam) = min_z sum_i lam_i a_i (J_i - c_i)
    (convex problem, Slater holds via the epigraph variable). Any lam gives d(lam) <= MM*.
    Proximal bundle method over the simplex; each oracle is an exact QP.
    """
    gp = _gp()
    N = G.N
    a, cvec = np.asarray(a, float), np.asarray(cvec, float)

    def oracle(lam):
        z = G.weighted(lam * a)
        J = G.model_costs(z)
        return z, float((lam * a * (J - cvec)).sum()), a * (J - cvec)

    lam = np.full(N, 1.0 / N)
    z, d, g = oracle(lam)
    cuts = [(lam.copy(), d, g)]
    best = dict(d=d, lam=lam.copy(), z=z)
    mu = max(1.0, float(np.linalg.norm(g)))
    for k in range(iters):
        m = gp.Model('mm_master', env=_env())
        L = m.addMVar(N, lb=0.0, ub=1.0)
        th = m.addVar(lb=-gp.GRB.INFINITY)
        m.addConstr(L.sum() == 1)
        for lk, dk, gk in cuts:
            m.addConstr(th <= dk + gk @ (L - lk))
        dl = L - best['lam']
        m.setObjective(th - 0.5 * mu * (dl @ dl), gp.GRB.MAXIMIZE)
        m.optimize()
        lam_new, pred = np.asarray(L.X, float), float(th.X) - best['d']
        if verbose:
            print(f'  dual it {k}: d {best["d"]:.9f} predicted increase {pred:.1e} mu {mu:.1e}')
        if pred <= tol * (1 + abs(best['d'])):
            break
        z, d, g = oracle(lam_new)
        cuts.append((lam_new.copy(), d, g))
        if d > best['d'] and d - best['d'] >= 0.1 * pred:
            best = dict(d=d, lam=lam_new.copy(), z=z)
            mu = max(1e-6, 0.7 * mu)
        else:
            mu = min(1e10, 2.0 * mu)
    return dict(bound=best['d'], lam=best['lam'], z=best['z'], iterations=k + 1,
                predicted_increase=pred)


def mm_primal_slp(G, a, cvec, z0, *, lower_bound=-np.inf, delta=1.0, iters=60, tol=1e-7):
    """Sequential LP with a trust region for min_{z in K} max_i a_i (J_i(z) - c_i).

    Every LP keeps all constraints of K exactly and uses the tangent of each convex J_i at the
    current point. A step is accepted only if the true MM value decreases, so every accepted point
    is exactly feasible and the value is monotone; on this convex problem the method converges to
    the optimum. Stops when value - lower_bound <= tol (certified) or the trust region collapses.
    """
    gp = _gp()
    N = G.N

    def value(z):
        return float((a * (G.model_costs(z) - cvec)).max())

    z, val, feasible = np.asarray(z0, float), np.inf, False
    hist = []
    for k in range(iters):
        J = G.model_costs(z)
        grads = [G.P[i] @ z + G.c[i] for i in range(N)]
        m, x = G._model('mm_slp')
        t = m.addVar(lb=-gp.GRB.INFINITY)
        for i in range(N):
            m.addConstr(a[i] * (float(J[i]) + grads[i] @ (x - z) - cvec[i]) <= t)
        m.addConstr(x <= z + delta)
        m.addConstr(x >= z - delta)
        m.setObjective(t, gp.GRB.MINIMIZE)
        m.optimize()
        if m.Status != gp.GRB.OPTIMAL:
            delta *= 2 if not feasible else 0.5
            continue
        xn = np.asarray(x.X, float)
        vn = value(xn)
        if not feasible or vn < val - 1e-12:
            z, val, feasible = xn, vn, True
            delta = min(delta * 1.5, 1e3)
        else:
            delta *= 0.3
        hist.append((k, val, delta))
        if val - lower_bound <= tol * (1 + abs(lower_bound)) or delta < 1e-9:
            break
    return z, val, hist


def solve_mm(G, a, cvec, *, eps=1e-6, verbose=False):
    """min_z max_i a_i (J_i - c_i)  (Hall MM: c = 0; loss MM: c = J(x_bar)).

    Lower bound: Lagrangian dual (mm_dual_bound). Primal: SLP with trust region (exactly feasible),
    started from the barrier solution of the epigraph form if available, else from the dual's
    weighted solution; then best-response polish (Pareto improvements only, MM never worse).
    Certified gap = MM value of the returned GNE - dual bound.
    """
    gp = _gp()
    t0 = time.time()
    a, cvec = np.asarray(a, float), np.asarray(cvec, float)
    N = G.N
    dual = mm_dual_bound(G, a, cvec, verbose=verbose)
    start, source = dual['z'], 'dual weights'
    try:
        m, z = G._model('mm_barrier')
        t = m.addVar(lb=-gp.GRB.INFINITY)
        J = [0.5 * (z @ G.P[i] @ z) + G.c[i] @ z + float(G.k[i]) for i in range(N)]
        for i in range(N):
            m.addConstr(a[i] * (J[i] - cvec[i]) <= t)
        m.setObjective(t + eps * gp.quicksum(a[i] * J[i] for i in range(N)), gp.GRB.MINIMIZE)
        m.optimize()
        if m.SolCount:
            start, source = np.asarray(z.X, float), 'barrier'
    except Exception as exc:  # noqa: BLE001
        if verbose:
            print('  barrier failed:', exc)
    zs, val, hist = mm_primal_slp(G, a, cvec, start, lower_bound=dual['bound'])
    zp, pol = G.polish(zs)
    if not pol['feasible'] and source != 'dual weights':
        # fall back to the exactly feasible weighted solution of the dual as SLP start
        source = 'dual weights'
        zs, val, hist = mm_primal_slp(G, a, cvec, dual['z'], lower_bound=dual['bound'])
        zp, pol = G.polish(zs)
    if not pol['feasible']:
        raise RuntimeError(f'MM point infeasible after polish (violation {G.feasibility(zp):.1e})')
    v = float((a * (G.model_costs(zp) - cvec)).max())
    if verbose:
        print(f'  MM start {source}: SLP {len(hist)} its -> {val:.9f}, polished {v:.9f}, bound {dual["bound"]:.9f}')
    return dict(z=zp, J=G.model_costs(zp), source=source + '+SLP', slp_iterations=len(hist),
                mm_value=v, mm_lower_bound=dual['bound'], mm_gap=v - dual['bound'],
                lam=dual['lam'], iterations=dual['iterations'], seconds=time.time() - t0)


def solve_nbs(G, a, Jbar, *, z_start=None, iters=300, tol=1e-7, verbose=False):
    """max sum_i log(a_i (Jbar_i - J_i)) over K, via its convex dual
    D(lam) = sum(lam_i c_i - 1 - log lam_i) - min_z sum lam_i a_i J_i,  c = a*Jbar,  lam > 0.
    Weak duality gives the certificate D(lam) - sum log gains(z_lam). Smooth descent on y = log lam
    (L-BFGS-B, exact gradients from the QP oracle); Frank-Wolfe on the optimal face if needed.
    """
    from scipy.optimize import minimize
    a, Jbar = np.asarray(a, float), np.asarray(Jbar, float)
    c = a * Jbar
    cache = {}

    def oracle(y):
        key = tuple(np.round(y, 12))
        if key not in cache:
            lam = np.exp(y)
            z = G.weighted(lam * a)
            J = a * G.model_costs(z)
            D = float((lam * c - 1 - np.log(lam)).sum() - (lam * J).sum())
            grad = (c - 1 / lam - J) * lam
            cache[key] = (D, grad, z, J)
        return cache[key]

    if z_start is not None:
        g0 = c - a * G.model_costs(z_start)
    else:
        g0 = np.ones(G.N)
    y0 = -np.log(np.maximum(g0, 1e-3 * max(1e-9, np.abs(g0).max())))
    t0 = time.time()
    res = minimize(lambda y: oracle(y)[0], y0, jac=lambda y: oracle(y)[1], method='L-BFGS-B',
                   options=dict(maxiter=iters, ftol=1e-14, gtol=1e-10))
    y = res.x
    D, _, z, J = oracle(y)
    gains = c - J
    primal = float(np.log(gains).sum()) if np.all(gains > 0) else -np.inf
    method = 'dual'
    if not np.isfinite(primal) or D - primal > tol * (1 + abs(D)):
        z, primal = _nbs_face_fw(G, np.exp(y) * a, z, a, c, verbose=verbose)
        method = 'dual+face-FW'
    J = G.model_costs(z)
    return dict(z=z, J=J, lam=np.exp(y), dual=D, primal=primal, gap=D - primal, method=method,
                iterations=int(res.nit), seconds=time.time() - t0)


def _nbs_face_fw(G, w, zstar, a, c, iters=60, verbose=False):
    """Frank-Wolfe for max sum log(c_i - a_i J_i) on the optimal face of w (J affine there)."""
    gp = _gp()
    z = zstar.copy()
    grad_J = [G.P[i] @ zstar + G.c[i] for i in range(G.N)]
    for k in range(iters):
        gains = c - a * G.model_costs(z)
        if np.any(gains <= 0):
            break
        coef = a / gains          # d/dJ_i of -sum log = a_i / gain_i

        def obj(gp, Jaff, m, coef=coef):
            return gp.quicksum(float(coef[i]) * Jaff[i] for i in range(G.N))
        v, _ = G.face_lp(w, zstar, obj)
        d = v - z
        dJ = np.array([grad_J[i] @ d for i in range(G.N)]) * a
        fw_gap = float(-(coef * (G.model_costs(v) - G.model_costs(z))).sum())
        if fw_gap <= 1e-10:
            break
        lo, hi = 0.0, 1.0
        for _ in range(60):  # maximise sum log(gains - alpha dJ) on [0,1]
            mid = 0.5 * (lo + hi)
            if np.any(gains - mid * dJ <= 0) or (-dJ / (gains - mid * dJ)).sum() < 0:
                hi = mid
            else:
                lo = mid
        z = z + lo * d
    gains = c - a * G.model_costs(z)
    return z, float(np.log(gains).sum()) if np.all(gains > 0) else -np.inf


def solve_sw_ir(G, Jbar, *, weights=None, tol=1e-9, iters=200, verbose=False):
    """Most efficient GNE in which nobody loses: min sum_i J_i  s.t.  J_i <= Jbar_i  over K.

    f = sum J + indicator(J <= Jbar) is non-decreasing in every J_i, and a minimiser is Pareto
    efficient (a Pareto improvement keeps J <= Jbar and lowers the sum), so by Lemma 1 it is a
    GNE. Always feasible (no trade meets every constraint with equality).

    Same scheme as solve_nbs: Lagrangian dual over mu >= 0,
        d(mu) = min_z sum_i (1 + mu_i) J_i - mu' Jbar      (one weighted QP per evaluation),
    maximised by L-BFGS-B with gradient J(z_mu) - Jbar; then the exact LP on the optimal face of
    the weights 1 + mu (J affine there, Lemma 2): min sum J s.t. J_i <= Jbar_i. The result is a
    normalized equilibrium with weights 1 + mu (mu_i > 0: prosumer i held at its no-trade cost).
    Certificate: gap = sum J(z) - (d(mu) ) >= 0.

    `weights` c >= 0 replaces the sum by sum_i c_i J_i (default all ones). With c = e_i this
    gives prosumer i's ideal individually rational cost (ideal_utilities).
    """
    from scipy.optimize import minimize
    t0 = time.time()
    Jbar = np.asarray(Jbar, float)
    ones = np.ones(G.N) if weights is None else np.asarray(weights, float)
    z_sw = G.weighted(ones)
    if np.all(G.model_costs(z_sw) <= Jbar + tol):
        J = G.model_costs(z_sw)
        return dict(z=z_sw, mu=np.zeros(G.N), dual=float(ones @ J), gap=0.0, method='SW is IR',
                    iterations=0, seconds=time.time() - t0)
    cache = {}

    def oracle(mu):
        key = tuple(np.round(mu, 12))
        if key not in cache:
            z = G.weighted(ones + mu)
            J = G.model_costs(z)
            cache[key] = (float(((ones + mu) * J).sum() - mu @ Jbar), J - Jbar, z)
        return cache[key]

    res = minimize(lambda m: -oracle(m)[0], np.zeros(G.N), jac=lambda m: -oracle(m)[1],
                   method='L-BFGS-B', bounds=[(0, None)] * G.N,
                   options=dict(maxiter=iters, ftol=1e-15, gtol=1e-12))
    mu = np.maximum(res.x, 0)
    d, _, zmu = oracle(mu)

    def face_obj(gp, Jaff, m):
        for i in range(G.N):
            m.addConstr(Jaff[i] <= float(Jbar[i]) + tol)
        return gp.quicksum(float(ones[i]) * Jaff[i] for i in range(G.N))
    try:
        z, _ = G.face_lp(ones + mu, zmu, face_obj)
        method = 'dual+face-LP'
    except RuntimeError:
        z, method = zmu, 'dual only (face LP infeasible)'
    J = G.model_costs(z)
    if verbose:
        print(f'  SW-IR: sum J {J.sum():.6f}, dual {d:.6f}, active {(mu > 1e-9).sum()}, {method}')
    return dict(z=z, mu=mu, dual=d, gap=float(ones @ J - d), method=method,
                iterations=int(res.nit), seconds=time.time() - t0)


def ideal_utilities(G, Jbar, *, verbose=False):
    """u_i* = max_{u in U+} u_i: prosumer i's best gain over the individually rational part of K
    (everyone else at least at its no-trade cost). One solve_sw_ir with weights e_i per prosumer.
    Returns (ustar, details)."""
    Jbar = np.asarray(Jbar, float)
    ustar, det = np.zeros(G.N), []
    for i in range(G.N):
        e = np.zeros(G.N); e[i] = 1.0
        r = solve_sw_ir(G, Jbar, weights=e)
        J = G.model_costs(r['z'])
        ustar[i] = Jbar[i] - J[i]
        det.append(dict(method=r['method'], gap=r['gap'], max_ir_violation=float((J - Jbar).max())))
        if verbose:
            print(f'  u*_{i} = {ustar[i]:.4f}  ({r["method"]}, gap {r["gap"]:.1e})')
    return ustar, det


def solve_ks(G, Jbar, ustar, *, floor=1e-3, verbose=False):
    """Kalai-Smorodinsky-type selection: max_z min_i u_i(z) / u_i*  over K,
    u_i = Jbar_i - J_i (disagreement point = no trade), u* from ideal_utilities.

    Equals solve_mm with a_i = 1/u_i*, c = Jbar (the objective is non-decreasing in every J_i, so
    the polished minimiser is a GNE by Lemma 1). Ideal utilities below `floor` EUR are raised to
    `floor`, which keeps those prosumers individually rational instead of dividing by ~0.
    ks_value = min_i u_i/u_i* of the returned point (1 = everyone at their ideal).
    """
    Jbar, ustar = np.asarray(Jbar, float), np.asarray(ustar, float)
    a = 1.0 / np.maximum(ustar, floor)
    r = solve_mm(G, a, Jbar, verbose=verbose)
    u = Jbar - r['J']
    r.update(ks_value=float((u * a).min()), ks_bound=-r['mm_lower_bound'], a=a,
             floored=int((ustar < floor).sum()))
    return r


def frontier(G, *, n=25, wmin=1e-2, wmax=1e2):
    """Exact 2-D efficient frontier of (J_1, sum_{j>1} J_j): weights (w1, 1, ..., 1), and the
    two extreme points of each optimal face (Lemma 2)."""
    pts = []
    for w1 in np.geomspace(wmin, wmax, n):
        w = np.ones(G.N); w[0] = w1
        z = G.weighted(w)
        for sense in ('min', 'max'):
            zz, _ = G.face_lp(w, z, lambda gp, J, m: J[0], sense=sense)
            J = G.model_costs(zz)
            pts.append((w1, J[0], J[1:].sum()))
    return np.array(pts)


def hit_and_run_trades(G, q_start, *, samples=20, seed=42, verify=True):
    """Resource-directed GNE sampling (Nabetani et al. Thm 3.5-3.6): hit-and-run over the feasible
    trade-schedule polytope; devices re-optimised for each fixed schedule; each point verified."""
    gp = _gp()
    rng = np.random.default_rng(seed)
    q = np.asarray(q_start, float).copy()
    out = []
    for s in range(samples):
        d = rng.normal(size=q.shape); d /= np.linalg.norm(d)
        bounds = []
        for sense in (gp.GRB.MINIMIZE, gp.GRB.MAXIMIZE):
            m, z = G._model('chord')
            al = m.addVar(lb=-gp.GRB.INFINITY)
            for k, (ia, ib) in enumerate(G.trade_pairs):
                for t in range(G.T):
                    m.addConstr(z[int(ia[t])] - float(d[k, t]) * al == float(q[k, t]))
                    m.addConstr(z[int(ib[t])] + float(d[k, t]) * al == -float(q[k, t]))
            m.setObjective(al, sense); m.optimize()
            bounds.append(al.X if m.Status == gp.GRB.OPTIMAL else 0.0)
        alpha = rng.uniform(*bounds)
        q = q + alpha * d
        z = G.weighted(np.ones(G.N), fixed_trades=q)
        rec = dict(sample=s, J=G.model_costs(z), z=z)
        if verify:
            rec['verification'] = G.verify(z)
        out.append(rec)
    return out
