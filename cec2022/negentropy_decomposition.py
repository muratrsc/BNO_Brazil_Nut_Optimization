"""
Why is the error of the mixture model smaller than the asymptotic value -J / ln B of Proposition 1 (Section 4.3)?

For k = 0 the error (measured minus predicted, in nats) of one coordinate is split into
    e = -J + (J - J_w) + b + r
  J    negentropy of the marginal, nearest-neighbour estimate as in entropy_analysis3.py (resolution: distances between points)
  J_w  negentropy at the resolution of the bins: the same estimator applied after adding uniform noise of width w, i.e. the
       negentropy that is left when the density is averaged over one bin width (mean of 8 noise samples)
  b    difference of the plug-in biases of the Gaussian and of the actual population, (K_G - K) / (2N), with K the number of
       occupied bins and K_G its expected value for the Gaussian
  r    remainder
The estimators of J and J_w are centred: their mean for Gaussian samples of the same size and spread is subtracted.
BNO, DE, PSO, GA; CEC 2022, D = 10, N = 120, k = 0, 10 runs, one record per 1 % of the budget. Records with H > 0.05 and
H < 0.85 as in negentropy_check.py.

    python negentropy_decomposition.py runs | summary
"""
from __future__ import annotations
import csv
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np

import entropy_generality as G
from algorithms import Budget
from cec2022_vec import CEC2022

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "results", "decomposition_tmp")
N, D, N_RUNS, KNN, DITHER = 120, 10, 10, 4, 8
BINS = (25, 50, 100)
C1 = 0.5 * np.log(2 * np.pi * np.e)
LS = np.r_[-9, np.linspace(-5, 0, 41)]                      # log10 of the spread in units of the domain


def h_knn(Z):
    """one-dimensional nearest-neighbour entropy of the columns of Z (last axis: coordinates; sample axis: -2), nats"""
    from scipy.special import digamma
    Z = np.sort(Z, axis=-2)
    n = Z.shape[-2]
    pad = np.full(Z.shape[:-2] + (KNN,) + Z.shape[-1:], np.inf)
    P = np.concatenate([-pad, Z, pad], axis=-2)
    at = lambda i: P[..., KNN + i:KNN + i + n, :]
    eps = np.full(Z.shape, np.inf)
    for j in range(KNN + 1):
        eps = np.minimum(eps, np.maximum(at(j) - at(0), at(0) - at(j - KNN)))
    return digamma(n) - digamma(KNN) + np.log(2) + np.mean(np.log(np.maximum(eps, 1e-300)), axis=-2)


def plug_in(Z, B):
    """plug-in entropy (nats) and number of occupied bins of every column"""
    idx = np.minimum((np.clip(Z, 0, 1 - 1e-12) * B).astype(int), B - 1)
    shape = Z.shape[:-2] + Z.shape[-1:]
    m = int(np.prod(shape))
    flat = np.moveaxis(idx, -2, -1).reshape(m, -1) + B * np.arange(m)[:, None]
    p = np.bincount(flat.ravel(), minlength=B * m).reshape(m, B) / Z.shape[-2]
    H = -np.sum(p * np.log(np.where(p > 0, p, 1)), axis=1)
    return H.reshape(shape), np.count_nonzero(p, axis=1).reshape(shape)


def raw(Z, rng):
    """estimates for every coordinate: sd, J, and for every B: H, K, minus the entropy at bin resolution
    (J_w is its difference from the value of a Gaussian with the same spread, so that it is zero for a collapsed coordinate)"""
    sd = Z.std(axis=-2)
    out = [sd, C1 + np.log(np.maximum(sd, 1e-300)) - h_knn(Z)]
    for B in BINS:
        H, K = plug_in(Z, B)
        J = 0
        for _ in range(DITHER):
            J = J - h_knn(Z + rng.uniform(-0.5 / B, 0.5 / B, Z.shape)) / DITHER
        out += [H, K, J]
    return np.array(out)


def tables():
    """means of the same quantities for Gaussian samples, as functions of log10 of the sample standard deviation"""
    f = os.path.join(HERE, "results", "decomposition_tables.npz")
    if not os.path.exists(f):
        rng = np.random.default_rng(17)
        T = []
        for l in LS:
            c = rng.uniform(0.2, 0.8, (100, 1, D))
            T.append(raw(np.clip(c + 10 ** l * rng.standard_normal((100, N, D)), 0, 1 - 1e-12), rng).mean(axis=(1, 2)))
        np.savez(f, T=np.array(T))
    return np.load(f)["T"]


def run_one(task):
    alg, fid, run = task
    path = os.path.join(TMP, f"{alg}_F{fid}_r{run}.npz")
    if os.path.exists(path):
        return
    warnings.filterwarnings("ignore")
    T = tables()
    prob = CEC2022(fid, D)
    budget = Budget(prob, 200_000)
    rng = np.random.default_rng([fid, D, run] if alg == "BNO" else [fid, D, run, G.ALGS.index(alg)])
    noise = np.random.default_rng([fid, run, 5])
    st, rec = [0.0], []

    def cb(X, ren):
        if budget.progress < st[0] or budget.exhausted:
            return
        st[0] = np.floor(budget.progress * 100 + 1) / 100
        q = raw((X - prob.LB) / (prob.UB - prob.LB), noise)
        l = np.log10(np.maximum(q[0], 1e-9))
        ref = np.array([np.interp(l, LS, T[:, i]) for i in range(len(q))])
        row = [np.mean(q[1]) - T[1:20, 1].mean()]       # J is scale invariant: reference without clipping at the bounds
        for i in range(len(BINS)):
            H, K, J = q[2 + 3 * i:5 + 3 * i]
            H0, K0, J0 = ref[2 + 3 * i:5 + 3 * i]
            row += [np.mean(H), np.mean(H - H0), np.mean(J - J0), np.mean(K0 - K) / (2 * N)]
        rec.append(row)

    G.D, G.N = D, N
    G.RUN[alg](budget, cb, prob.LB, prob.UB, rng, 0)
    np.savez(path, rec=np.array(rec))


def runs(workers=3):
    os.makedirs(TMP, exist_ok=True)
    tables()
    with Pool(workers) as pool:
        list(pool.imap_unordered(run_one, [(a, f, r) for r in range(N_RUNS) for a in G.ALGS for f in range(1, 13)]))


def write(name, rows):
    with open(os.path.join(HERE, "results", name), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({a: (f"{b:.4g}" if isinstance(b, float) else b) for a, b in r.items()})
    for r in rows:
        print(" ".join(f"{a}={b:.3g}" if isinstance(b, float) else f"{a}={b}" for a, b in r.items()), flush=True)


def summary():
    from scipy.stats import spearmanr
    rows, table = [], []
    data = {a: np.vstack([np.load(os.path.join(TMP, f"{a}_F{f}_r{r}.npz"))["rec"] for f in range(1, 13) for r in range(N_RUNS)])
            for a in G.ALGS}
    data["all"] = np.vstack(list(data.values()))
    for a, R in data.items():
        for i, B in enumerate(BINS):
            J, H, e, Jw, b = R[:, 0], *R[:, 1 + 4 * i:5 + 4 * i].T
            m = (H / np.log(B) > 0.05) & (H / np.log(B) < 0.85)
            J, e, Jw, b = J[m], e[m], Jw[m], b[m]
            q = J < 0.6
            fit = lambda x, y: float(np.polyfit(x, y, 1)[0])
            rows.append(dict(algorithm=a, B=B, records=int(m.sum()), slope_J=fit(J[q], e[q]), slope_J_all=fit(J, e), slope_Jw=fit(Jw, e),
                             slope_total=fit(b - Jw, e), r_J=float(np.corrcoef(J, e)[0, 1]), r_Jw=float(np.corrcoef(Jw, e)[0, 1]),
                             r_total=float(np.corrcoef(b - Jw, e)[0, 1]), rho_J=float(spearmanr(J, e)[0]), rho_Jw=float(spearmanr(Jw, e)[0]),
                             mean_abs_e=float(np.mean(np.abs(e))), mean_abs_rest=float(np.mean(np.abs(e + Jw - b)))))
            for lo, hi in ((-9, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.8), (0.8, 2), (2, 8), (8, np.inf)):
                g = (J >= lo) & (J < hi)
                if g.sum() > 20:
                    table.append(dict(algorithm=a, B=B, J_from=lo, J_to=hi, records=int(g.sum()), J=float(J[g].mean()), J_w=float(Jw[g].mean()),
                                      bias=float(b[g].mean()), predicted=float((b - Jw)[g].mean()), error=float(e[g].mean())))
    write("negentropy_decomposition.csv", rows)
    write("negentropy_decomposition_bins.csv", table)


if __name__ == "__main__":
    dict(runs=runs, summary=summary)[sys.argv[1]](*map(int, sys.argv[2:]))
