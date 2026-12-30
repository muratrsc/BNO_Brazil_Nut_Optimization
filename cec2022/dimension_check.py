"""
Dimension and population size: the coincidence threshold of Proposition 3 and the mixture model for D = 10-50 and
N = 60-240 (Sections 4.4 and S3.5).

  part 1 "threshold": Gaussian populations with independent coordinates, equal spread sigma and random grid phase.
      The probability that two points share a bin of width w is, exactly,
          p1(s) = erf(1/(2s)) - (2s / sqrt(pi)) (1 - exp(-1/(4 s^2))),   s = sigma / w,
      so that E[C] = n(n-1)/2 p1(s)^D; the density approximation of Proposition 3 is p1 = 1/(2 sqrt(pi) s).
      Reported: the spread at which E[C] = 1 in both versions, and Monte Carlo values of E[C] and Pr(H_joint < 1).
  part 2 "runs": BNO and DE. D = 10, 20: CEC 2022, twelve functions; D = 30: CEC 2017, ten functions; D = 50 (no CEC
      data in this package): six shifted and rotated classical functions; N = 120, and N = 60, 240 at D = 10; 5 runs, 10^4 D evaluations (at least 2 10^5), B = 50. H_joint is evaluated after every
      iteration of the runs without renewal; reported is the spread (inverse of Eq. (9), in bins) at which it first
      falls below 0.99. The error of the mixture model is recorded once per 1 % of the budget, k = 0 and 0.2.

    python dimension_check.py threshold | runs | summary
"""
from __future__ import annotations
import csv
import os
import sys
import warnings
from math import comb, log, pi, sqrt
from multiprocessing import Pool

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.join(HERE, "..", "cec2017"))
import entropy_analysis3 as A3
import entropy_generality as G
from algorithms import BNO_PARAMS, Budget, _BNOBudget
from cec2017_vec import CEC2017
from cec2022_vec import CEC2022

TMP = os.path.join(HERE, "results", "dimension_tmp")
B, N_RUNS = 50, 5
F17 = (1, 3, 5, 7, 10, 12, 16, 20, 22, 26)      # unimodal, multimodal, hybrid and composition functions of CEC 2017
SETTINGS = [(10, 120), (20, 120), (30, 120), (50, 120), (10, 60), (10, 240)]


class Rotated:
    """shifted and rotated classical functions on [-100, 100]^D for dimensions without CEC data"""
    LB, UB = -100.0, 100.0

    def __init__(self, fid, D):
        rng = np.random.default_rng([fid, D, 77])
        self.fid, self.o = fid, rng.uniform(-60, 60, D)
        self.Q = np.linalg.qr(rng.standard_normal((D, D)))[0]

    def __call__(self, X):
        Y = (np.atleast_2d(X) - self.o) @ self.Q.T
        n, f = Y.shape[1], self.fid
        if f == 1:                                                                    # sphere
            return np.sum(Y ** 2, axis=1)
        if f == 2:                                                                    # ellipsoid, condition number 1e3
            return Y ** 2 @ 10.0 ** (3 * np.arange(n) / (n - 1))
        if f == 3:                                                                    # Rosenbrock
            Z = Y * 0.02048 + 1
            return np.sum(100 * (Z[:, 1:] - Z[:, :-1] ** 2) ** 2 + (Z[:, :-1] - 1) ** 2, axis=1)
        if f == 4:                                                                    # Rastrigin
            Z = Y * 0.0512
            return np.sum(Z ** 2 - 10 * np.cos(2 * pi * Z) + 10, axis=1)
        if f == 5:                                                                    # Ackley
            Z = Y * 0.32
            return (-20 * np.exp(-0.2 * np.sqrt(np.mean(Z ** 2, axis=1))) - np.exp(np.mean(np.cos(2 * pi * Z), axis=1)) + 20 + np.e)
        Z = Y * 6.0                                                                   # Griewank
        return np.sum(Z ** 2, axis=1) / 4000 - np.prod(np.cos(Z / np.sqrt(np.arange(1, n + 1))), axis=1) + 1


def functions(D):
    return tuple(range(1, 13)) if D <= 20 else F17 if D == 30 else tuple(range(1, 7))


def p1(s):
    return erf(1 / (2 * s)) - 2 * s / sqrt(pi) * (1 - np.exp(-1 / (4 * s * s)))


def s_exact(n, D, c=1.0):
    """spread (in bins) at which the expected number of coincident pairs is c"""
    return brentq(lambda s: comb(n, 2) * p1(s) ** D - c, 1e-3, 10)


def s_density(n, D):
    return comb(n, 2) ** (1 / D) / (2 * sqrt(pi))


def pairs_at(N, level=0.99):
    """number of coincident pairs that lowers H_joint to the given level (every pair costs 2 ln 2 / (N ln N))"""
    return (1 - level) * N * log(N) / (2 * log(2))


def joint_counts(X01):
    idx = np.floor(X01 * B).astype(np.int64)
    key = idx @ KEY[:idx.shape[1]]
    return np.unique(key, return_counts=True)[1]


KEY = np.random.default_rng(5).integers(1, 2 ** 55, 200)


def threshold():
    rng = np.random.default_rng(3)
    rows = []
    for n in (60, 120, 240):
        for D in (10, 20, 30, 50):
            s, C, below = s_exact(n, D), [], []
            for _ in range(3000):
                X = np.floor(s * rng.standard_normal((n, D)) + rng.random(D)).astype(np.int64)
                k = np.unique(X @ KEY[:D], return_counts=True)[1]
                C.append(np.sum(k * (k - 1) // 2))
            C = np.array(C)
            rows.append(dict(n=n, D=D, s_density=s_density(n, D), s_exact=s, EC_mc=C.mean(),
                             EC_se=C.std() / sqrt(len(C)), Pr_mc=np.mean(C > 0)))
    write("joint_threshold.csv", rows)


def look(N, E):
    """table of g_{B,E} for population size N (entropy_analysis3._lookup)"""
    f = os.path.join(HERE, "results", f"entropy3_lookup_N{N}_E{E}_B{B}.npz")
    if N == 120:
        f = os.path.join(HERE, "results", f"entropy3_lookup_E{E}_B{B}.npz")
    if not os.path.exists(f):
        A3.N = N
        ls, g = A3._lookup(E, B)
        A3.N = 120
        np.savez(f, ls=ls, g=g)
    z = np.load(f)
    return z["ls"], z["g"]


def run_one(task):
    alg, D, N, k, fid, run = task
    path = os.path.join(TMP, f"{alg}_D{D}_N{N}_k{k:.1f}_F{fid}_r{run}.npz")
    if os.path.exists(path):
        return
    warnings.filterwarnings("ignore")
    prob = CEC2022(fid, D) if D <= 20 else CEC2017(fid, D) if D == 30 else Rotated(fid, D)
    budget = Budget(prob, max(200_000, 10_000 * D))
    rng = np.random.default_rng([fid, D, N, run, int(alg == "DE")])
    E = int(round(k * N))
    ls, g = look(N, E)
    G.D, G.N = D, N
    st = dict(next=0.0, drop=None)
    rec = []

    def entropy(X):
        idx = np.minimum((X * B).astype(int), B - 1) + B * np.arange(D)
        p = np.bincount(idx.ravel(), minlength=B * D) / N
        return -np.sum(p[p > 0] * np.log(p[p > 0])) / (D * log(B))

    def cb(X, ren):
        if budget.nfe >= budget.max_nfe:
            return
        due = budget.progress >= st["next"]
        if not due and (E or st["drop"] is not None):
            return
        X01 = (X - prob.LB) / (prob.UB - prob.LB)
        S = X01[np.setdiff1d(np.arange(N), ren)].std(axis=0)
        if not E and st["drop"] is None:
            c = joint_counts(X01)
            if 1 - np.sum(c * np.log(c)) / (N * log(N)) < 0.99:
                H = entropy(X01)
                st["drop"] = [H, 10 ** np.interp(H, g, ls) * B, np.exp(np.mean(np.log(np.maximum(S, 1e-12)))) * B, budget.progress]
        if due:
            st["next"] = np.floor(budget.progress * 100 + 1) / 100
            rec.append([budget.progress, entropy(X01), np.mean(np.interp(np.log10(np.maximum(S, 1e-9)), ls, g))])

    if alg == "BNO":
        h = {}
        h["o"] = _BNOBudget(budget, dim=D, lb=prob.LB, ub=prob.UB, seed=int(rng.integers(2 ** 31)),
                            callback=lambda t, nfe, X, F: cb(X, h["o"].renewed), **{**BNO_PARAMS, "N": N, "k": k})
        h["o"].optimize()
    else:
        G.run_de(budget, cb, prob.LB, prob.UB, rng, E)
    np.savez(path, rec=np.array(rec), drop=np.array(st["drop"] or [np.nan] * 4, float))


def tasks():
    return [(alg, D, N, k, f, r) for r in range(N_RUNS) for D, N in SETTINGS for alg in ("BNO", "DE") for k in (0.0, 0.2)
            for f in functions(D)]


def runs(workers=3):
    os.makedirs(TMP, exist_ok=True)
    for D, N in SETTINGS:
        for E in (0, N // 5):
            look(N, E)
    with Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_one, tasks()), 1):
            if i % 200 == 0:
                print(i, len(tasks()), flush=True)


def write(name, rows):
    with open(os.path.join(HERE, "results", name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({a: (f"{b:.5g}" if isinstance(b, float) else b) for a, b in r.items()})
    for r in rows:
        print(" ".join(f"{a}={b:.4g}" if isinstance(b, float) else f"{a}={b}" for a, b in r.items()), flush=True)


def summary():
    rows = []
    for alg in ("BNO", "DE"):
        for D, N in SETTINGS:
            fs = functions(D)
            z = {k: [np.load(os.path.join(TMP, f"{alg}_D{D}_N{N}_k{k:.1f}_F{f}_r{r}.npz")) for f in fs for r in range(N_RUNS)]
                 for k in (0.0, 0.2)}
            d = np.array([x["drop"] for x in z[0.0]])
            ok = np.isfinite(d[:, 0])
            q = np.quantile(d[ok, 1], (0.25, 0.5, 0.75)) if ok.any() else [np.nan] * 3
            row = dict(algorithm=alg, D=D, N=N, s_density=s_density(N, D), s_exact=s_exact(N, D),
                       s_exact_099=s_exact(N, D, pairs_at(N)), runs=len(d), dropped=int(ok.sum()), s_q25=float(q[0]),
                       s_median=float(q[1]), s_q75=float(q[2]), sgeo_median=float(np.median(d[ok, 2])), H_at_drop=float(np.median(d[ok, 0])))
            for k in (0.0, 0.2):
                R = np.vstack([x["rec"] for x in z[k]])
                row[f"MAE_k{k:.1f}"] = float(np.mean(np.abs(R[:, 1] - R[:, 2])))
                row[f"r_k{k:.1f}"] = float(np.corrcoef(R[:, 1], R[:, 2])[0, 1])
            rows.append(row)
    write("dimension_check.csv", rows)


if __name__ == "__main__":
    dict(threshold=threshold, runs=runs, summary=summary)[sys.argv[1]](*map(int, sys.argv[2:]))
