"""Fairness rules as convex cone programs (Clarabel, open source, no licence).

J_i is convex quadratic with diagonal Hessian and depends only on x_i; the joint set K is polyhedral.
With u_i = Jbar_i - J_i:

    SW      max  sum u_i                                      QP
    SW_IR   max  sum u_i     s.t. u_i >= 0                    SOCP
    NBS     max  sum log u_i                                  damped Newton (SOCP steps); exponential cones
    MM      max  min u_i                  + EPS * sum u_i     SOCP
    LMM     max  mean of the lowest N//4  + EPS * sum u_i     SOCP   (N = 4: LMM = MM)
    MM, a   max  min a_i u_i              + eps * sum u_i     SOCP   (KS: a_i = 1 / ideal gain)

EPS breaks ties towards efficiency, so every rule has strictly positive weights. All rules are
non-decreasing in every u_i, so the optimum is a GNE (Lemma 1, fgne.py); polish() and verify() check
it with exact best responses. The dual values give the weights and the constraint multipliers.
"""
from __future__ import annotations

import time

import clarabel
import numpy as np
import scipy.sparse as sp

from fgne import SparseGame

EPS = 1e-3
OK = ('Solved', 'AlmostSolved')


def tie_break(a=None):
    """Weight of sum u_i in MM / LMM; with weights a in the unit of a_i u_i."""
    return EPS if a is None else EPS * len(a) / float(np.sum(1.0 / np.asarray(a, float)))


def _solve(P, q, A, b, cones, tag, ok=OK):
    # Retries only after a failure: same tolerances and constraints, other scaling / linear algebra.
    # A retry must end with 'Solved'; a weaker accepted status is used only if no retry gets there.
    weak = None
    for attempt, (reg, equil) in enumerate(((None, None), (1e-8, 50), (1e-7, 10), (1e-7, 50), (1e-6, 50), (1e-9, 50), (1e-8, 0))):
        st = clarabel.DefaultSettings()
        st.verbose = False
        st.max_iter = 200
        st.max_threads = 1                   # parallelism is over days (batch_runs.py)
        for k in ('tol_gap_abs', 'tol_gap_rel', 'tol_feas'):
            setattr(st, k, 1e-9)
        if reg is not None:
            st.static_regularization_constant, st.equilibrate_max_iter = reg, max(equil, 1)
            st.equilibrate_enable = equil > 0
        s = clarabel.DefaultSolver(sp.triu(P, format='csc'), q, sp.csc_matrix(A), b, cones, st).solve()
        if str(s.status) in ok and np.isfinite(s.x).all():
            if not attempt:
                break
            if str(s.status) == 'Solved':
                print(f'    {tag}: Solved at retry {attempt}, tolerance unchanged', flush=True)
                break
            weak = weak or s
    else:
        if weak is None:
            raise RuntimeError(f'{tag}: {s.status}')
        s = weak
        print(f'    {tag}: only {s.status} after all retries', flush=True)
    return np.array(s.x), np.array(s.z), dict(status=str(s.status), iterations=int(s.iterations),
                                              gap=float(abs(s.obj_val - s.obj_val_dual)))


def _split_equalities(A, b):
    """Rows a'z <= b that come with -a'z <= -b are one equality (no strict interior otherwise)."""
    A = sp.csr_matrix(A); A.sort_indices()
    seen, eq, drop = {}, [], set()
    for r in range(A.shape[0]):
        lo, hi = A.indptr[r], A.indptr[r + 1]
        idx, val = A.indices[lo:hi].tobytes(), np.round(A.data[lo:hi], 12) + 0.0
        k = seen.get((idx, (-val + 0.0).tobytes(), round(-float(b[r]), 9) + 0.0))
        if k is not None and k not in drop:
            eq.append(k); drop.update((k, r))
        else:
            seen[idx, val.tobytes(), round(float(b[r]), 9) + 0.0] = r
    return np.array(sorted(eq), int), np.array([r for r in range(A.shape[0]) if r not in drop], int)


class ConicGame(SparseGame):
    """SparseGame whose optimisation and best responses use Clarabel."""

    def __init__(self, case):
        super().__init__(case)
        self.eq_rows, self.in_rows = _split_equalities(self.Ain, self.bin)
        self.E = sp.vstack([self.Aeq, self.Ain[self.eq_rows]]).tocsr()
        self.e = np.r_[self.beq, self.bin[self.eq_rows]]
        self.I, self.i = self.Ain[self.in_rows].tocsr(), self.bin[self.in_rows]
        # unit row norm: feeder rows have coefficients down to 1e-8 (MW, p.u.^2 per kW)
        big = abs(self.I).max(axis=1).toarray().ravel()
        self.rownorm = np.where(big > 0, big, 1.0)
        self.I, self.i = sp.diags(1 / self.rownorm) @ self.I, self.i / self.rownorm
        self.root = []                       # sqrt of the diagonal Hessians
        for Pi in self.P:
            d = Pi.diagonal()
            if abs(Pi - sp.diags(d)).sum() > 1e-14 or d.min() < 0:
                raise ValueError('cost Hessian is not diagonal and convex')
            k = np.flatnonzero(d)
            self.root.append(sp.csr_matrix((np.sqrt(d[k]), (np.arange(len(k)), k)), shape=(len(k), self.n)))
        self.trade_cols = np.array([self.ucol(i, t, case.controls[i][a]) for i in range(self.N)
                                    for a, _ in case.trade_names[i] for t in range(self.T)])
        self._br = {}

    # ---------- QPs
    def weighted(self, w, *, no_trade=False, info=False):
        w = np.asarray(w, float)
        P = sum(w[i] * self.P[i] for i in range(self.N))
        c = sum(w[i] * self.c[i] for i in range(self.N))
        A, b, ne = [self.E], [self.e], len(self.e)
        if no_trade:
            k = len(self.trade_cols)
            A.append(sp.csr_matrix((np.ones(k), (np.arange(k), self.trade_cols)), shape=(k, self.n)))
            b.append(np.zeros(k)); ne += k
        x, y, inf = _solve(P, c, sp.vstack(A + [self.I]), np.r_[tuple(b) + (self.i,)],
                           [clarabel.ZeroConeT(ne), clarabel.NonnegativeConeT(len(self.i))], 'QP')
        return (x, self._multipliers(y[ne:]), inf) if info else x

    def best_response(self, z, i):
        if i not in self._br:
            cols = self.cols[i]
            rest = np.setdiff1d(np.arange(self.n), cols)
            blocks = []
            for M in (self.E, self.I):
                own = M[:, cols].tocsr()
                keep = np.flatnonzero(np.diff(own.indptr))
                blocks.append((own[keep], M[keep][:, rest], keep))
            self._br[i] = (cols, rest, blocks, self.P[i][cols][:, cols], self.c[i][cols])
        cols, rest, ((Ee, Er, ke), (Ie, Ir, ki)), P, c = self._br[i]
        z = np.asarray(z, float)
        be, bi = self.e[ke] - Er @ z[rest], self.i[ki] - Ir @ z[rest]
        x, _, _ = _solve(P, c, sp.vstack([Ee, Ie]), np.r_[be, bi],
                         [clarabel.ZeroConeT(len(be)), clarabel.NonnegativeConeT(len(bi))], f'BR {i}')
        v = z.copy(); v[cols] = x
        return v

    # ---------- fairness rules
    def rule(self, name, Jbar, scale=None, a=None, c=None):
        """(z, weights, multipliers, info). Variables: z, r (r_i >= 1/2 z'P_i z), extra.

        A solver stop with 'InsufficientProgress' is accepted here: certificate() bounds the error
        of the returned point without using the cone solver's status. `scale`: expected gains for
        NBS (log(u_i / scale_i) is better conditioned). `a`: MM on a_i u_i. `c`: SW_IR maximises
        sum c_i u_i (c = unit vector: ideal gain of one prosumer)."""
        t0 = time.time()
        N, n = self.N, self.n
        Jbar = np.asarray(Jbar, float)
        if name == 'SW':
            z, mult, inf = self.weighted(np.ones(N), info=True)
            return z, np.ones(N), mult, dict(inf, seconds=time.time() - t0)
        k = max(1, N // 4) if name == 'LMM' else 1
        ne = {'SW_IR': 0, 'NBS': N, 'MM': 1, 'LMM': 1 + N}[name]
        nv = n + N + ne
        C = sp.csr_matrix(np.array(self.c))                      # J_i = r_i + c_i'z + k_i
        Eye = sp.identity(N, format='csr')
        room = Jbar - self.k                                     # u_i = room_i - r_i - c_i'z

        def row(zp=None, rp=None, xp=None, m=N):
            return sp.hstack([sp.csr_matrix((m, d)) if M is None else M
                              for M, d in ((zp, n), (rp, N), (xp, ne))], format='csr')
        A, b, cones = [], [], []

        def add(M, rhs, cone):
            A.append(M); b.append(np.asarray(rhs, float)); cones.append(cone)
        add(row(self.E, m=len(self.e)), self.e, clarabel.ZeroConeT(len(self.e)))
        add(row(self.I, m=len(self.i)), self.i, clarabel.NonnegativeConeT(len(self.i)))
        obj = np.zeros(nv)
        if name == 'SW_IR':
            eps = np.ones(N) if c is None else np.asarray(c, float)
        else:
            eps = np.full(N, 0.0 if name == 'NBS' else tie_break(a))
        obj[:n], obj[n:n + N] = np.asarray(C.T @ eps).ravel(), eps       # minimise - eps' u
        if name == 'SW_IR':
            add(row(C, Eye), room, clarabel.NonnegativeConeT(N))
        elif name in ('MM', 'LMM'):                              # t - s_i <= a_i u_i, divided by a_i
            tcol = sp.csr_matrix((np.ones(N) if a is None else 1.0 / np.asarray(a, float)).reshape(N, 1))
            X = tcol if name == 'MM' else sp.hstack([tcol, -Eye])
            add(row(C, Eye, X), room, clarabel.NonnegativeConeT(N))
            obj[n + N] = -1.0
            if name == 'LMM':
                add(row(xp=sp.hstack([sp.csr_matrix((N, 1)), -Eye])), np.zeros(N), clarabel.NonnegativeConeT(N))
                obj[n + N + 1:] = 1.0 / k
        else:                                                    # (y_i, 1, u_i) in exp cone
            obj[n + N:] = -1.0
            C_ = C.tocsr()
            sc = np.ones(N) if scale is None else np.maximum(np.asarray(scale, float), 1e-4)
            for i in range(N):
                e = sp.csr_matrix(([1.0], ([0], [i])), shape=(1, N))
                add(sp.vstack([row(xp=-e, m=1), sp.csr_matrix((1, nv)), row(C_[i] / sc[i], e / sc[i], m=1)]),
                    [0.0, 1.0, room[i] / sc[i]], clarabel.ExponentialConeT())
        for i in range(N):                                       # |(Dz, r - 1/2)| <= r + 1/2
            D = self.root[i]
            e = sp.csr_matrix(([1.0], ([0], [i])), shape=(1, N))
            add(sp.vstack([row(rp=-e, m=1), row(-D, m=D.shape[0]), row(rp=-e, m=1)]),
                np.r_[0.5, np.zeros(D.shape[0]), -0.5], clarabel.SecondOrderConeT(D.shape[0] + 2))
        x, y, inf = _solve(sp.csc_matrix((nv, nv)), obj, sp.vstack(A), np.concatenate(b), cones, name,
                           ok=OK + ('InsufficientProgress',))
        me, mi = len(self.e), len(self.i)
        if name == 'NBS':
            w = 1.0 / np.maximum(Jbar - self.model_costs(x[:n]), 1e-9)
        else:
            w = eps + y[me + mi:me + mi + N]
        return x[:n], w, self._multipliers(y[me:me + mi]), dict(inf, seconds=time.time() - t0)

    def nbs_newton(self, Jbar, z, iters=25, tol=1e-6):
        """NBS by damped Newton steps on sum log u_i from a point z with u > 0.

        Step: max sum v_i - (v_i - 1)^2 / 2 with v_i = u_i / u_i(z) over K, one SOCP without exponential
        cones. Damping 1 / (1 + |v - 1|); u is concave in z, so every step stays at u > 0."""
        t0, N, n = time.time(), self.N, self.n
        Jbar, z = np.asarray(Jbar, float), np.asarray(z, float)
        C, Eye = sp.csr_matrix(np.array(self.c)), sp.identity(N, format='csr')
        room, nv, zero = Jbar - self.k, n + 2 * N, sp.csr_matrix
        P = sp.diags(np.r_[np.zeros(n + N), np.ones(N)], format='csc')
        q = np.r_[np.zeros(n + N), np.full(N, -2.0)]
        me, mi = len(self.e), len(self.i)
        soc, socb, cones = [], [], []
        for i in range(N):
            D, e = self.root[i], sp.csr_matrix(([1.0], ([0], [i])), shape=(1, N))
            k = D.shape[0]
            soc.append(sp.vstack([sp.hstack([zero((1, n)), -e, zero((1, N))]),
                                  sp.hstack([-D, zero((k, 2 * N))]),
                                  sp.hstack([zero((1, n)), -e, zero((1, N))])]))
            socb.append(np.r_[0.5, np.zeros(k), -0.5]); cones.append(clarabel.SecondOrderConeT(k + 2))
        cones = [clarabel.ZeroConeT(me), clarabel.NonnegativeConeT(mi + N)] + cones
        for it in range(iters):
            u = Jbar - self.model_costs(z)
            if u.min() <= 0:
                raise RuntimeError('NBS Newton: start with u <= 0')
            A = sp.vstack([sp.hstack([self.E, zero((me, 2 * N))]), sp.hstack([self.I, zero((mi, 2 * N))]),
                           sp.hstack([sp.diags(1 / u) @ C, sp.diags(1 / u), Eye])] + soc)
            x, y, _ = _solve(P, q, A, np.concatenate([self.e, self.i, room / u] + socb), cones, 'NBS Newton',
                             ok=OK + ('InsufficientProgress',))
            step = float(np.linalg.norm(x[n + N:] - 1))
            z = z + (x[:n] - z) / (1 + step if step > 0.1 else 1.0)
            if step < tol:
                break
        u = Jbar - self.model_costs(z)
        return z, 1 / np.maximum(u, 1e-9), self._multipliers(y[me:me + mi]), dict(
            status='Newton', iterations=it + 1, gap=None, last_step=step, seconds=time.time() - t0)

    def nbs_dual(self, Jbar, u0):
        """NBS fallback: min over w > 0 of  max_K sum w_i u_i - sum log w_i - N  (one QP per step)."""
        from scipy.optimize import minimize
        t0, last = time.time(), {}

        def f(y):
            w = np.exp(y)
            z, mult, _ = self.weighted(w, info=True)
            u = np.asarray(Jbar) - self.model_costs(z)
            last.update(z=z, w=w, mult=mult)
            return float(w @ u - y.sum() - self.N), w * u - 1
        r = minimize(f, -np.log(np.maximum(u0, 1e-4)), jac=True, method='L-BFGS-B',
                     options=dict(maxiter=300, ftol=1e-15, gtol=1e-9))
        f(r.x)
        return last['z'], last['w'], last['mult'], dict(status='dual L-BFGS', iterations=int(r.nit), gap=None,
                                                        seconds=time.time() - t0)

    def ideal(self, Jbar, i):
        """Best gain of prosumer i over all points with u >= 0: (gain, upper bound, z)."""
        c = np.zeros(self.N); c[i] = 1.0
        z, w, _, _ = self.rule('SW_IR', Jbar, c=c)
        z, _ = self.polish(z, rounds=3)
        u = np.asarray(Jbar) - self.model_costs(z)
        w = np.maximum(w, c)
        return float(u[i]), float(w @ (np.asarray(Jbar) - self.model_costs(self.weighted(w)))), z

    def certificate(self, name, z, w, Jbar, a=None):
        """Upper bound on (best attainable - attained) value of the rule at z [EUR; NBS: log units].

        For any weights w >= 0:  max_K sum w_i u_i  bounds the rule from above (Lagrangian /
        supergradient). Costs one QP and is independent of how z was found."""
        u = np.asarray(Jbar) - self.model_costs(z)
        w = np.asarray(w, float)
        if name == 'NBS':
            if u.min() <= 0:
                return float('inf')
            w, value = 1.0 / u, float(self.N)
        elif name in ('MM', 'LMM'):
            k = max(1, self.N // 4) if name == 'LMM' else 1
            a = np.ones(self.N) if a is None else np.asarray(a, float)
            eps = tie_break(a)
            lam = np.clip(w - eps, 0, None) / a
            for _ in range(50):                                  # onto {sum = 1, lam <= 1/k}
                lam = np.minimum(lam / lam.sum(), 1.0 / k)
            if abs(lam.sum() - 1) > 1e-9:
                return float('inf')
            w, value = lam * a + eps, fairness_value(name, a * u) + eps * u.sum()
        elif name == 'SW':
            value = float(w @ u)
        else:
            w, value = np.maximum(w, 1.0), float(u.sum())        # SW_IR: 1 + mu, mu >= 0
        ub = np.asarray(Jbar) - self.model_costs(self.weighted(w))
        return float(w @ ub - value)

    # ---------- feeder multipliers
    def _multipliers(self, y, tol=1e-6):
        """Feeder rows with multiplier > tol: [label, step, multiplier]. EUR per MW (flow) or per
        p.u.^2 (voltage), in units of the rule's objective (divide by the weight for EUR of i)."""
        if self.case.grid is None:
            return []
        if not hasattr(self, '_shared'):
            self._shared, pos = {}, 0
            g, lab = self.case.game, self.case.shared_labels
            for t in range(self.T):
                pos += sum(len(g.b_loc[t][i]) for i in range(self.N)) + len(g.b_x[t])
                for l in lab:
                    self._shared[pos] = (l, t); pos += 1
        out = []
        for r, v in zip(self.in_rows, np.asarray(y) / self.rownorm):
            l = self._shared.get(int(r))
            if l and v > tol and l[0].startswith(('flow', 'voltage')):
                out.append([l[0], l[1], float(v)])
        return sorted(out, key=lambda a: -a[2])


def fairness_value(name, u):
    """Value of rule `name` at gains u (EUR; NBS: sum of logs)."""
    u = np.sort(np.asarray(u, float))
    if name in ('SW', 'SW_IR'):
        return float(u.sum())
    if name == 'NBS':
        return float(np.log(u).sum()) if u[0] > 0 else -np.inf
    return float(u[:max(1, len(u) // 4) if name == 'LMM' else 1].mean())
