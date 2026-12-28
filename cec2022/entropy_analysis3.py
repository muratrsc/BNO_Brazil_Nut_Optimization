"""
Information-theoretic analysis of the BNO population (CEC 2022, D = 10, all twelve functions, 30 runs,
renewal ratio k = 0.2 (default) and k = 0; seeds as in entropy_analysis2.py).

Recorded after every iteration (after renewal), on the normalised domain [0, 1]^D:
  H_B      plug-in coordinate-wise histogram entropy, B in {25, 50, 100}, normalised by ln B (Eq. 3)
  HMM_B    the same with the Miller-Madow correction (K - 1)/(2N) per coordinate (K occupied bins)
  Hj_B     joint histogram entropy on the B^D grid, normalised by ln N (Eq. 4)
  Hp_B     prediction of H_B from the per-coordinate standard deviations of the surviving grains (no fitted
           parameter): survivors ~ N(c, sigma_j^2) clipped, renewed grains uniform (mixture model of Section 3.2)
  hKL      Kozachenko-Leonenko k-nearest-neighbour differential entropy per coordinate (k = 4), all grains
  hKLs     the same for the surviving grains
  hG       Gaussian differential entropy per coordinate of the survivors, 0.5 ln det(2 pi e S_lambda) / D,
           S_lambda = S + 1e-6 tr(S)/D I (ridge-regularised covariance)
  TCG      Gaussian total correlation of the survivors, -0.5 ln det R (R: regularised correlation matrix), nats
  TCk      total correlation from kNN estimates, sum_j h_j - h_joint (1-D and D-dim KL estimators), nats
  Jm       mean marginal negentropy of the survivors, mean_j [0.5 ln(2 pi e s_j^2) - h_j] (non-Gaussianity), nats
  ncl      number of single-linkage clusters of the survivors at distance 0.01 sqrt(D) (multimodality)
  div      distance-based diversity

    python entropy_analysis3.py            # runs -> results/entropy3_runs.npz (resumable per task file)
    python entropy_analysis3.py --summary  # results/entropy3_theory.csv, entropy3_summary.csv
"""
from __future__ import annotations
import argparse
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree
from scipy.special import digamma, gammaln

from algorithms import BNO_PARAMS, Budget, _BNOBudget
from cec2022_vec import CEC2022

D, MAX_NFE, N_RUNS = 10, 200_000, 30
N = BNO_PARAMS["N"]
BINS = (25, 50, 100)
KS = (0.0, 0.20)
FIDS = tuple(range(1, 13))
GRID = np.linspace(0, 1, 101)
KNN = 4
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "results", "entropy3_tmp")
KEYS = ["H25", "H50", "H100", "HMM25", "HMM50", "HMM100", "Hj25", "Hj50", "Hj100",
        "Hp25", "Hp50", "Hp100", "hKL", "hKLs", "hG", "TCG", "TCk", "Jm", "ncl", "div", "err"]


# ------------------------------------------------------------------ lookup table of the mixture model --
def _lookup(E, B, M=4000, seed=11):
    """expected one-coordinate entropy of (N-E) clipped Gaussian survivors (sd s) + E uniform grains, as a
    function of log10 s (normalised domain)."""
    rng = np.random.default_rng(seed)
    ls = np.linspace(-9, 0, 181)
    out = np.empty(ls.size)
    for i, l in enumerate(ls):
        c = rng.uniform(0.2, 0.8, (M, 1))
        Xs = np.clip(c + 10 ** l * rng.standard_normal((M, N - E)), 0, 1 - 1e-12)
        X = np.hstack([Xs, rng.uniform(0, 1, (M, E))]) if E else Xs
        idx = np.minimum((X * B).astype(int), B - 1) + B * np.arange(M)[:, None]
        cnt = np.bincount(idx.ravel(), minlength=M * B).reshape(M, B)
        p = cnt / N
        out[i] = np.mean(-np.sum(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0), axis=1)) / np.log(B)
    return ls, out


LOOK = {}


def predict(sd, E, B):
    if (E, B) not in LOOK:
        f = os.path.join(HERE, "results", f"entropy3_lookup_E{E}_B{B}.npz")
        if not os.path.exists(f):
            ls, g = _lookup(E, B)
            np.savez(f, ls=ls, g=g)
        z = np.load(f)
        LOOK[(E, B)] = (z["ls"], z["g"])
    ls, g = LOOK[(E, B)]
    return float(np.mean(np.interp(np.log10(np.maximum(sd, 1e-9)), ls, g)))


# ------------------------------------------------------------------------------------- estimators --
def hist_entropies(Z, B):
    idx = np.minimum((Z * B).astype(int), B - 1)
    n = len(Z)
    H = HMM = 0.0
    for j in range(Z.shape[1]):
        c = np.bincount(idx[:, j], minlength=B)
        p = c[c > 0] / n
        h = -np.sum(p * np.log(p))
        H += h / np.log(B)
        HMM += (h + (np.count_nonzero(c) - 1) / (2 * n)) / np.log(B)
    _, cnt = np.unique(idx, axis=0, return_counts=True)
    p = cnt / n
    return H / Z.shape[1], HMM / Z.shape[1], -np.sum(p * np.log(p)) / np.log(n)


def h_knn(Z, k=KNN):
    """Kozachenko-Leonenko estimator (nats) of the differential entropy of the rows of Z."""
    n, d = Z.shape
    eps = cKDTree(Z).query(Z, k + 1)[0][:, k]
    logV = d / 2 * np.log(np.pi) - gammaln(d / 2 + 1)
    return digamma(n) - digamma(k) + logV + d * np.mean(np.log(np.maximum(eps, 1e-300)))


def h_knn_1d(z, k=KNN):
    n = len(z)
    zs = np.sort(z)
    # the k nearest neighbours of a point of a sorted sample form a window of k + 1 consecutive points
    pad = np.r_[np.full(k, -np.inf), zs, np.full(k, np.inf)]
    i = np.arange(n) + k
    eps = np.full(n, np.inf)
    for j in range(k + 1):
        eps = np.minimum(eps, np.maximum(pad[i + j] - pad[i], pad[i] - pad[i - k + j]))
    return digamma(n) - digamma(k) + np.log(2) + np.mean(np.log(np.maximum(eps, 1e-300)))


def measures(Z, surv, E):
    out = {}
    for B in BINS:
        out[f"H{B}"], out[f"HMM{B}"], out[f"Hj{B}"] = hist_entropies(Z, B)
    Zs = Z[surv]
    sd = Zs.std(axis=0)
    for B in BINS:
        out[f"Hp{B}"] = predict(sd, E, B)
    d = Z.shape[1]
    out["hKL"] = h_knn(Z) / d
    hks = h_knn(Zs)
    out["hKLs"] = hks / d
    S = np.cov(Zs.T, bias=True)
    lam = 1e-6 * np.trace(S) / d + 1e-300
    Sl = S + lam * np.eye(d)
    sign, logdet = np.linalg.slogdet(2 * np.pi * np.e * Sl)
    out["hG"] = 0.5 * logdet / d
    dg = np.sqrt(np.diag(Sl))
    out["TCG"] = -0.5 * np.linalg.slogdet(Sl / np.outer(dg, dg))[1]
    h1 = np.array([h_knn_1d(Zs[:, j]) for j in range(d)])
    out["TCk"] = h1.sum() - hks
    out["Jm"] = float(np.mean(0.5 * np.log(2 * np.pi * np.e * np.maximum(sd, 1e-300) ** 2) - h1))
    out["ncl"] = len(np.unique(fcluster(linkage(Zs, "single"), 0.01 * np.sqrt(d), "distance")))
    return out


# ------------------------------------------------------------------------------------------- runs --
def run_one(task):
    fid, k, run = task
    path = os.path.join(TMP, f"F{fid}_k{k:.2f}_r{run}.npz")
    if os.path.exists(path):
        return task
    warnings.filterwarnings("ignore")
    prob = CEC2022(fid, D)
    budget = Budget(prob, MAX_NFE)
    rng = np.random.default_rng([fid, D, run])
    rec = []
    holder = {}

    nxt = [0.0]

    def cb(t, nfe, X, F):
        if nfe / MAX_NFE < nxt[0] or nfe >= MAX_NFE:      # record once per 1 % of the budget
            return
        nxt[0] = np.floor(nfe / MAX_NFE * 100 + 1) / 100
        Z =(X - prob.LB) / (prob.UB - prob.LB)
        ren = holder["opt"].renewed
        surv = np.setdiff1d(np.arange(len(X)), ren)
        m = measures(Z, surv, len(ren))
        m["div"] = np.mean(np.linalg.norm(X - X.mean(axis=0), axis=1)) / (np.sqrt(D) * (prob.UB - prob.LB))
        m["err"] = budget.best - prob.bias
        rec.append([nfe] + [m[key] for key in KEYS])

    opt = _BNOBudget(budget, dim=D, lb=prob.LB, ub=prob.UB, seed=int(rng.integers(2**31)),
                     callback=cb, **{**BNO_PARAMS, "k": k})
    holder["opt"] = opt
    opt.optimize()
    rec = np.array(rec, float)
    if len(rec) > 1 and rec[-1, 0] >= MAX_NFE:      # last iteration cut by the budget
        rec = rec[:-1]
    np.savez_compressed(path, rec=rec)
    return task


def summary():
    from scipy.stats import pearsonr, spearmanr
    rows, srows = [], []
    data = {}
    for f in FIDS:
        for k in KS:
            recs = [np.load(os.path.join(TMP, f"F{f}_k{k:.2f}_r{r}.npz"))["rec"] for r in range(N_RUNS)]
            for i, key in enumerate(KEYS, 1):
                data[f"F{f}_k{k:.2f}_{key}"] = np.array([np.interp(GRID, rc[:, 0] / MAX_NFE, rc[:, i]) for rc in recs])
            allr = np.vstack(recs)
            col = {key: allr[:, i] for i, key in enumerate(KEYS, 1)}
            row = dict(function=f"F{f}", k=k, records=len(allr))
            for B in BINS:
                e = col[f"H{B}"] - col[f"Hp{B}"]
                row[f"MAE_B{B}"] = np.mean(np.abs(e))
                row[f"r_B{B}"] = pearsonr(col[f"H{B}"], col[f"Hp{B}"])[0] if np.std(col[f"H{B}"]) > 0 else np.nan
            e50 = np.abs(col["H50"] - col["Hp50"])
            act = col["Hp50"] > (0.30 if k > 0 else 0.05)          # active regime (above the collapsed level)
            row["MAE_B50_active"] = np.mean(e50[act]) if act.any() else np.nan
            row["rho_err_Jm"] = spearmanr(e50[act], col["Jm"][act])[0] if act.sum() > 10 else np.nan
            row["median_Jm_active"] = np.median(col["Jm"][act]) if act.any() else np.nan
            rows.append(row)
            # estimator summary at fixed moments of the budget (medians over runs)
            for g in (0.05, 0.10, 0.25, 0.50):
                gi = int(round(g * 100))
                s = dict(function=f"F{f}", k=k, budget=g)
                for key in KEYS:
                    s[key] = float(np.median(data[f"F{f}_k{k:.2f}_{key}"][:, gi]))
                srows.append(s)
    np.savez_compressed(os.path.join(HERE, "results", "entropy3_D10.npz"), grid=GRID, **data)
    import csv
    for name, rr in (("entropy3_theory.csv", rows), ("entropy3_summary.csv", srows)):
        with open(os.path.join(HERE, "results", name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            for r in rr:
                w.writerow({a: (f"{b:.5g}" if isinstance(b, float) else b) for a, b in r.items()})
    print(open(os.path.join(HERE, "results", "entropy3_theory.csv")).read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary(); return
    os.makedirs(TMP, exist_ok=True)
    if a.test:
        t0 = time.time(); run_one((4, 0.2, 0)); print(f"{time.time() - t0:.1f} s"); return
    tasks = [(f, k, r) for k in KS for f in FIDS for r in range(N_RUNS)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_one, tasks), 1):
            if i % 40 == 0:
                print(f"{i}/{len(tasks)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("=== ALL DONE", flush=True)


if __name__ == "__main__":
    main()
