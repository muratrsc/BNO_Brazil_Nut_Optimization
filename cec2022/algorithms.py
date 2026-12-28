"""
Competitor algorithms for the CEC 2022 comparison, all driven by the same
evaluation-budget counter (`Budget`). Parameters follow the original papers:

    PSO      Shi & Eberhart (1998): w 0.9 -> 0.4, c1 = c2 = 2, Vmax = 0.2 (U - L), N = 50
    DE       Storn & Price (1997): DE/rand/1/bin, F = 0.5, CR = 0.9, N = 50
    L-SHADE  Tanabe & Fukunaga (2014): N 18D -> 4, H = 6, r_arc = 2.6, p = 0.11
    CMA-ES   Hansen (pycma), IPOP restarts (Auger & Hansen 2005), sigma0 = 0.3 (U - L)
    GWO      Mirjalili et al. (2014): a 2 -> 0, N = 50
    GSA      Rashedi et al. (2009): G0 = 100, alpha = 20, Kbest 100% -> 2%, N = 50
    BNO      this work (../bno.py), parameters of Table S8 (D = 10 set)
"""
from __future__ import annotations
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from bno import BNO  # noqa: E402


class Budget:
    """Evaluates populations, never exceeds max_nfe, tracks the best-so-far value."""

    def __init__(self, f, max_nfe):
        self.f, self.max_nfe = f, max_nfe
        self.nfe, self.best = 0, np.inf
        self.trace_nfe, self.trace_best = [], []

    @property
    def exhausted(self):
        return self.nfe >= self.max_nfe

    @property
    def progress(self):
        return self.nfe / self.max_nfe

    def __call__(self, X):
        X = np.atleast_2d(X)
        n = max(0, min(len(X), self.max_nfe - self.nfe))
        F = np.full(len(X), np.inf)
        if n:
            F[:n] = self.f(X[:n])
            self.nfe += n
            b = F[:n].min()
            if b < self.best:
                self.best = b
                self.trace_nfe.append(self.nfe)
                self.trace_best.append(b)
        return F


# ------------------------------------------------------------------- BNO --
class _BNOBudget(BNO):
    def __init__(self, budget, **kw):
        super().__init__(obj_func=None, max_nfe=budget.max_nfe, T=None, **kw)
        self.budget = budget

    def _evaluate(self, X):
        F = self.budget(X)
        self.nfe = self.budget.nfe
        return F


BNO_PARAMS = dict(N=120, V0=1.2, gamma=3.0, eta=0.25, alpha=0.60, k=0.20, beta=2.0)


def bno(budget, D, lb, ub, rng, **kw):
    _BNOBudget(budget, dim=D, lb=lb, ub=ub, seed=int(rng.integers(2**31)),
               **{**BNO_PARAMS, **kw}).optimize()


# ------------------------------------------------------------------- PSO --
def pso(budget, D, lb, ub, rng, N=50, c1=2.0, c2=2.0):
    vmax = 0.2 * (ub - lb)
    X = rng.uniform(lb, ub, (N, D))
    V = rng.uniform(-vmax, vmax, (N, D))
    F = budget(X)
    P, PF = X.copy(), F.copy()
    g = P[np.argmin(PF)].copy()
    while not budget.exhausted:
        w = 0.9 - 0.5 * budget.progress
        V = w * V + c1 * rng.random((N, D)) * (P - X) + c2 * rng.random((N, D)) * (g - X)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        F = budget(X)
        imp = F < PF
        P[imp], PF[imp] = X[imp], F[imp]
        g = P[np.argmin(PF)].copy()


# -------------------------------------------------------------------- DE --
def _distinct(rng, N, k, exclude=None):
    """k mutually distinct indices per row, all different from row index."""
    idx = np.empty((N, k), dtype=int)
    for i in range(N):
        pool = np.delete(np.arange(N), i)
        idx[i] = rng.choice(pool, k, replace=False)
    return idx


def de(budget, D, lb, ub, rng, N=50, Fm=0.5, CR=0.9):
    X = rng.uniform(lb, ub, (N, D))
    F = budget(X)
    while not budget.exhausted:
        r = _distinct(rng, N, 3)
        V = np.clip(X[r[:, 0]] + Fm * (X[r[:, 1]] - X[r[:, 2]]), lb, ub)
        mask = rng.random((N, D)) < CR
        mask[np.arange(N), rng.integers(0, D, N)] = True
        U = np.where(mask, V, X)
        FU = budget(U)
        acc = FU <= F
        X[acc], F[acc] = U[acc], FU[acc]


# --------------------------------------------------------------- L-SHADE --
def lshade(budget, D, lb, ub, rng, H=6, r_arc=2.6, p=0.11, N_min=4, N_init=None):
    N_init = int(round(18 * D)) if N_init is None else N_init
    N = N_init
    X = rng.uniform(lb, ub, (N, D))
    F = budget(X)
    MF, MCR = np.full(H, 0.5), np.full(H, 0.5)
    k = 0
    A = np.empty((0, D))
    while not budget.exhausted:
        r = rng.integers(0, H, N)
        CR = np.where(MCR[r] < 0, 0.0, np.clip(rng.normal(MCR[r], 0.1), 0, 1))
        Fi = MF[r] + 0.1 * rng.standard_cauchy(N)
        while np.any(Fi <= 0):
            bad = Fi <= 0
            Fi[bad] = MF[r][bad] + 0.1 * rng.standard_cauchy(bad.sum())
        Fi = np.minimum(Fi, 1.0)

        order = np.argsort(F)
        n_p = max(2, int(round(p * N)))
        pbest = X[order[rng.integers(0, n_p, N)]]
        XA = np.vstack([X, A])
        r1 = np.empty(N, int)
        r2 = np.empty(N, int)
        for i in range(N):
            r1[i] = rng.choice(np.delete(np.arange(N), i))
            while True:
                r2[i] = rng.integers(0, len(XA))
                if r2[i] != i and r2[i] != r1[i]:
                    break
        V = X + Fi[:, None] * (pbest - X) + Fi[:, None] * (X[r1] - XA[r2])
        V = np.where(V < lb, (lb + X) / 2, V)
        V = np.where(V > ub, (ub + X) / 2, V)
        mask = rng.random((N, D)) < CR[:, None]
        mask[np.arange(N), rng.integers(0, D, N)] = True
        U = np.where(mask, V, X)
        FU = budget(U)

        better = FU < F
        if np.any(better):
            A = np.vstack([A, X[better]])
            SF, SCR = Fi[better], CR[better]
            dF = np.abs(F[better] - FU[better])
            w = dF / dF.sum()
            MF[k] = np.sum(w * SF ** 2) / np.sum(w * SF)
            if MCR[k] < 0 or SCR.max() == 0:
                MCR[k] = -1.0
            else:
                MCR[k] = np.sum(w * SCR ** 2) / np.sum(w * SCR)
            k = (k + 1) % H
        acc = FU <= F
        X[acc], F[acc] = U[acc], FU[acc]

        N_new = int(round((N_min - N_init) * budget.progress + N_init))
        if N_new < N:
            keep = np.argsort(F)[:max(N_new, N_min)]
            X, F, N = X[keep], F[keep], len(keep)
        A_max = int(round(r_arc * N))
        if len(A) > A_max:
            A = A[rng.choice(len(A), A_max, replace=False)]


# ---------------------------------------------------------------- CMA-ES --
def cmaes(budget, D, lb, ub, rng):
    import cma
    lam = 4 + int(3 * np.log(D))
    while not budget.exhausted:
        opts = {"bounds": [lb, ub], "popsize": lam, "verbose": -9,
                "seed": int(rng.integers(1, 2**31)),
                "maxfevals": budget.max_nfe - budget.nfe}
        es = cma.CMAEvolutionStrategy(rng.uniform(lb, ub, D), 0.3 * (ub - lb), opts)
        while not es.stop() and not budget.exhausted:
            Xs = es.ask()
            F = budget(np.array(Xs))
            if not np.all(np.isfinite(F)):
                break
            es.tell(Xs, F.tolist())
        lam *= 2   # IPOP restart


# ------------------------------------------------------------------- GWO --
def gwo(budget, D, lb, ub, rng, N=50):
    X = rng.uniform(lb, ub, (N, D))
    F = budget(X)
    order = np.argsort(F)
    lead, leadF = X[order[:3]].copy(), F[order[:3]].copy()
    while not budget.exhausted:
        a = 2.0 - 2.0 * budget.progress
        Xn = np.zeros_like(X)
        for j in range(3):
            A = 2 * a * rng.random((N, D)) - a
            C = 2 * rng.random((N, D))
            Xn += lead[j] - A * np.abs(C * lead[j] - X)
        X = np.clip(Xn / 3, lb, ub)
        F = budget(X)
        allX, allF = np.vstack([lead, X]), np.concatenate([leadF, F])
        order = np.argsort(allF)[:3]
        lead, leadF = allX[order].copy(), allF[order].copy()


# ------------------------------------------------------------------- GSA --
def gsa(budget, D, lb, ub, rng, N=50, G0=100.0, alpha=20.0, final_per=2.0):
    X = rng.uniform(lb, ub, (N, D))
    V = np.zeros((N, D))
    eps = np.finfo(float).eps
    while not budget.exhausted:
        F = budget(X)
        if not np.all(np.isfinite(F)):
            break
        best, worst = F.min(), F.max()
        m = np.ones(N) if best == worst else (F - worst) / (best - worst)
        M = m / m.sum()
        G = G0 * np.exp(-alpha * budget.progress)
        kbest = int(round(N * (final_per + (1 - budget.progress) * (100 - final_per)) / 100))
        kb = np.argsort(F)[:max(kbest, 1)]
        diff = X[kb][None, :, :] - X[:, None, :]                 # (N, k, D)
        R = np.sqrt(np.sum(diff ** 2, axis=2))                   # (N, k)
        acc = np.sum(rng.random((N, len(kb), 1)) * G * (M[kb] / (R + eps))[:, :, None] * diff, axis=1)
        V = rng.random((N, D)) * V + acc
        X = np.clip(X + V, lb, ub)


ALGORITHMS = {"BNO": bno, "PSO": pso, "DE": de, "L-SHADE": lshade,
              "CMA-ES": cmaes, "GWO": gwo, "GSA": gsa}
