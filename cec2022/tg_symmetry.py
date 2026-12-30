"""
Proposition 4 for update rules other than BNO: dilation symmetry and exponential contraction (Section 5).

  part 1 "symmetry": the domain is fixed, [-100, 100]^D, the minimiser is the origin and the initial population is a
      uniform sample multiplied by s = 2^-7 or by a s = 2^-17 (for PSO also the velocities). Both runs use the same
      random numbers. If the rule commutes with dilations, ln T_g of the two runs differs by exactly 2 ln a in every
      iteration (a is a power of two, so the scaling is exact in floating-point arithmetic). Reported: the largest
      deviation from 2 ln a over 150 iterations, median and maximum over 30 runs.
  part 2 "decay": the exponential law of Equation (17), fitted as in tg_dynamics.py, for the same rules started
      uniformly in the domain, with a randomly shifted minimiser; 30 runs, 10^4 D evaluations.

T_g is the normalised covariance trace of the 24 best members for all algorithms. "GA-" is the GA without its
mutation, whose step length is fixed by the domain.

    python tg_symmetry.py symmetry     # results/tg_symmetry.csv     (half a minute with 3 workers)
    python tg_symmetry.py decay        # results/tg_decay_other.csv  (about two minutes)
"""
from __future__ import annotations
import csv
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import kurtosis

import entropy_generality as G
from algorithms import BNO_PARAMS, Budget, _BNOBudget
from tg_dynamics import HERE, N_RUNS, Quadratic, fit_group

N, M, T_SYM, A = 120, 24, 150, 2.0 ** -10


class Stop(Exception):
    pass


class ScaledBudget(Budget):
    """multiplies the initial population by s (in place) before its first evaluation"""
    s = 1.0

    def __call__(self, X):
        if self.nfe == 0 and self.s != 1.0:
            X *= self.s
        return super().__call__(X)


class ScaledVelocity:
    """random generator whose second call of uniform (the initial velocities of PSO) is multiplied by s"""

    def __init__(self, rng, s):
        self._rng, self._s, self._n = rng, s, 0

    def uniform(self, *a):
        self._n += 1
        return self._rng.uniform(*a) * (self._s if self._n == 2 else 1.0)

    def __getattr__(self, key):
        return getattr(self._rng, key)


def trajectory(alg, prob, D, k, run, s=1.0, t_max=None):
    """T_g and the median excess kurtosis of the survivors after every iteration"""
    warnings.filterwarnings("ignore")
    G.D = D
    budget = ScaledBudget(prob, 10_000 * D)
    budget.s = s
    rng = np.random.default_rng([D, run, 23])
    out = []

    def rec(X, ren):
        surf = np.argsort(prob(X))[:M]
        C = X[surf] - X[surf].mean(axis=0)
        Y = X[np.setdiff1d(np.arange(N), ren)]
        ku = float(np.nanmedian(kurtosis(Y, axis=0))) if t_max is None else 0.0
        out.append([len(out), budget.nfe, np.sum(C ** 2) / (M * D * (prob.UB - prob.LB) ** 2), ku])
        if t_max is not None and len(out) > t_max:
            raise Stop

    E = int(round(k * N))
    try:
        if alg == "BNO":
            h = {}
            h["o"] = _BNOBudget(budget, dim=D, lb=prob.LB, ub=prob.UB, seed=int(rng.integers(2 ** 31)), intruder=False,
                                callback=lambda t, nfe, X, F: rec(X, h["o"].renewed), **{**BNO_PARAMS, "k": k})
            h["o"].optimize()
        elif alg == "DE":
            G.run_de(budget, rec, prob.LB, prob.UB, rng, E)
        elif alg == "PSO":
            G.run_pso(budget, rec, prob.LB, prob.UB, ScaledVelocity(rng, s), E)
        else:
            G.run_ga(budget, rec, prob.LB, prob.UB, rng, E, mutation=alg == "GA")
    except Stop:
        pass
    return np.array(out, float)


def problem(kind, D, run, centred):
    p = Quadratic(D, kind, 100.0, run)
    if centred:
        p.c = np.zeros(D)
    return p


def job(task):
    part, alg, kind, D, k, run = task
    if part == "sym":
        p = problem(kind, D, run, True)
        a, b = (trajectory(alg, p, D, k, run, s, T_SYM)[:, 2] for s in (2.0 ** -7, 2.0 ** -7 * A))
        return task, float(np.max(np.abs(np.log(b) - np.log(a) - 2 * np.log(A))))
    return task, trajectory(alg, problem(kind, D, run, False), D, k, run)


SYM = [(a, kind, 10, k) for kind in ("sphere", "ellipsoid")
       for a, k in (("BNO", 0.0), ("BNO", 0.2), ("DE", 0.0), ("DE", 0.2), ("GA-", 0.0), ("GA", 0.0), ("PSO", 0.0))]
DEC = [("BNO", "sphere", 10, 0.0), ("DE", "sphere", 5, 0.0), ("DE", "sphere", 10, 0.0), ("DE", "sphere", 20, 0.0),
       ("DE", "ellipsoid", 10, 0.0), ("DE", "sphere", 10, 0.2), ("GA-", "sphere", 10, 0.0),
       ("GA-", "ellipsoid", 10, 0.0), ("GA", "sphere", 10, 0.0), ("PSO", "sphere", 10, 0.0)]


def write(name, rows):
    with open(os.path.join(HERE, "results", name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({a: (f"{b:.5g}" if isinstance(b, float) else b) for a, b in r.items()})
    for r in rows:
        print(" ".join(f"{a}={b:.4g}" if isinstance(b, float) else f"{a}={b}" for a, b in r.items()), flush=True)


def run(part, groups, workers):
    res = {}
    with Pool(workers) as pool:
        for t, v in pool.imap_unordered(job, [(part,) + g + (r,) for g in groups for r in range(N_RUNS)], chunksize=2):
            res.setdefault(t[1:-1], {})[t[-1]] = v
    return {g: [res[g][r] for r in range(N_RUNS)] for g in groups}


def main(part, workers=3):
    rows = []
    if part in ("symmetry", "all"):
        for g, d in run("sym", SYM, workers).items():
            rows.append(dict(algorithm=g[0], kind=g[1], D=g[2], k=g[3], dev_median=float(np.median(d)), dev_max=max(d)))
        write("tg_symmetry.csv", rows)
    if part in ("decay", "all"):
        rows = []
        for g, recs in run("dec", DEC, workers).items():
            f = fit_group(recs) or {}
            T = min(map(len, recs))
            med = np.median([np.log(np.maximum(r[:T, 2], 1e-300)) for r in recs], axis=0)
            rows.append(dict(algorithm=g[0], kind=g[1], D=g[2], k=g[3], iterations=T, total_drop=float(med[0] - med[-1]),
                             **{x: f.get(x) for x in ("tau_it", "R2", "R2_haff", "lnT_drop", "kurt", "t0", "t1")}))
        write("tg_decay_other.csv", rows)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all", int(sys.argv[2]) if len(sys.argv) > 2 else 3)
