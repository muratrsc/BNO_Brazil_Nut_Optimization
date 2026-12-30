"""
Generality test of the entropy model of Section 3.2 on population algorithms other than BNO.

The mixture model (Eq. 9) predicts the coordinate-wise plug-in histogram entropy of a population of N
points from the per-coordinate standard deviations of its non-renewed members and the number E of
uniformly renewed members. Nothing in it refers to BNO. Here it is applied, unchanged (same lookup
tables, same N = 120, same estimators), to three algorithms with different update mechanisms:

    DE   DE/rand/1/bin, F = 0.5, CR = 0.9 (differential mutation, greedy one-to-one selection)
    PSO  inertia-weight PSO, w 0.9 -> 0.4, c1 = c2 = 2, Vmax = 0.2 (U - L) (velocity dynamics)
    GA   generational real-coded GA: binary tournament, BLX-0.5 crossover, Gaussian mutation
         (rate 1/D, sd 0.1 (U - L)(1 - progress)), one elite (selection-recombination dynamics)

each with k = 0 and with "random immigrants" k = 0.2: after every generation the E = kN currently worst
members are replaced by uniform points (Grefenstette 1992). For PSO the renewed particles get zero
velocity and their position as personal best. CEC 2022, D = 10, 12 functions, 30 runs, 200 000
evaluations, N = 120; the population is recorded once per 1 % of the budget, after renewal.

    python entropy_generality.py            # runs -> results/generality_tmp/*.npz (resumable)
    python entropy_generality.py --summary  # results/generality_theory.csv, generality_pooled.csv

BNO is run through the same recorder, with the seeds of entropy_analysis3.py, as the reference.
"""
from __future__ import annotations
import argparse
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np

from algorithms import Budget
from cec2022_vec import CEC2022
from entropy_analysis3 import BINS, KEYS as KEYS3, measures
from scipy.stats import kurtosis
from algorithms import BNO_PARAMS, _BNOBudget

KEYS = KEYS3 + ["kurt", "atb"]     # median excess kurtosis of the survivors' marginals; share of coordinates on a bound

D, MAX_NFE, N_RUNS, N = 10, 200_000, 30, 120
KS = (0.0, 0.20)
FIDS = tuple(range(1, 13))
ALGS = ("BNO", "DE", "PSO", "GA")
HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "results", "generality_tmp")


class Recorder:
    def __init__(self, prob, budget):
        self.prob, self.budget, self.nxt, self.rec = prob, budget, 0.0, []

    def __call__(self, X, ren):
        nfe = self.budget.nfe
        if nfe / MAX_NFE < self.nxt or nfe >= MAX_NFE:
            return
        self.nxt = np.floor(nfe / MAX_NFE * 100 + 1) / 100
        p = self.prob
        Z = (X - p.LB) / (p.UB - p.LB)
        surv = np.setdiff1d(np.arange(len(X)), ren)
        m = measures(Z, surv, len(ren))
        m["div"] = np.mean(np.linalg.norm(X - X.mean(axis=0), axis=1)) / (np.sqrt(D) * (p.UB - p.LB))
        m["err"] = self.budget.best - p.bias
        Zs = Z[surv]
        with np.errstate(all="ignore"):
            ku = kurtosis(Zs, axis=0)
        m["kurt"] = float(np.nanmedian(ku)) if np.isfinite(ku).any() else np.nan
        m["atb"] = float(np.mean((Zs <= 1e-9) | (Zs >= 1 - 1e-9)))
        self.rec.append([nfe] + [m[key] for key in KEYS])


def immigrants(budget, X, F, E, lb, ub, rng):
    """replace the E worst members by uniform points; returns their indices"""
    if E == 0:
        return np.empty(0, int)
    ren = np.argsort(F)[-E:]
    X[ren] = rng.uniform(lb, ub, (E, X.shape[1]))
    F[ren] = budget(X[ren])
    return ren


def run_de(budget, rec, lb, ub, rng, E, Fm=0.5, CR=0.9):
    X = rng.uniform(lb, ub, (N, D))
    F = budget(X)
    rec(X, np.empty(0, int))
    while not budget.exhausted:
        R = rng.random((N, N))
        np.fill_diagonal(R, np.inf)
        r = np.argsort(R, axis=1)[:, :3]
        V = np.clip(X[r[:, 0]] + Fm * (X[r[:, 1]] - X[r[:, 2]]), lb, ub)
        mask = rng.random((N, D)) < CR
        mask[np.arange(N), rng.integers(0, D, N)] = True
        U = np.where(mask, V, X)
        FU = budget(U)
        acc = FU <= F
        X[acc], F[acc] = U[acc], FU[acc]
        rec(X, immigrants(budget, X, F, E, lb, ub, rng))


def run_pso(budget, rec, lb, ub, rng, E, c1=2.0, c2=2.0):
    vmax = 0.2 * (ub - lb)
    X = rng.uniform(lb, ub, (N, D))
    V = rng.uniform(-vmax, vmax, (N, D))
    F = budget(X)
    P, PF = X.copy(), F.copy()
    rec(X, np.empty(0, int))
    while not budget.exhausted:
        g = P[np.argmin(PF)]
        w = 0.9 - 0.5 * budget.progress
        V = np.clip(w * V + c1 * rng.random((N, D)) * (P - X) + c2 * rng.random((N, D)) * (g - X), -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        F = budget(X)
        imp = F < PF
        P[imp], PF[imp] = X[imp], F[imp]
        ren = immigrants(budget, X, F, E, lb, ub, rng)
        if len(ren):
            V[ren] = 0.0
            P[ren], PF[ren] = X[ren], F[ren]
        rec(X, ren)


def run_ga(budget, rec, lb, ub, rng, E, alpha=0.5, mutation=True):
    X = rng.uniform(lb, ub, (N, D))
    F = budget(X)
    rec(X, np.empty(0, int))
    while not budget.exhausted:
        a, b = rng.integers(0, N, (2, N))
        par = np.where(F[a] < F[b], a, b)                          # binary tournament
        P1, P2 = X[par[0::2]], X[par[1::2]]
        lo, hi = np.minimum(P1, P2), np.maximum(P1, P2)
        ext = alpha * (hi - lo)
        C = rng.uniform(lo - ext, hi + ext, (2,) + P1.shape).reshape(N, D)   # BLX-alpha, two children per pair
        mut = (rng.random((N, D)) < 1.0 / D) & mutation
        C = np.clip(C + mut * rng.standard_normal((N, D)) * 0.1 * (ub - lb) * (1 - budget.progress), lb, ub)
        elite, eF = X[np.argmin(F)].copy(), F.min()
        X = C
        F = budget(X)
        w = np.argmax(F)
        X[w], F[w] = elite, eF                                      # elitism
        rec(X, immigrants(budget, X, F, E, lb, ub, rng))


def run_bno(budget, rec, lb, ub, rng, E):
    holder = {}
    opt = _BNOBudget(budget, dim=D, lb=lb, ub=ub, seed=int(rng.integers(2**31)),
                     callback=lambda t, nfe, X, F: rec(X, holder["opt"].renewed),
                     **{**BNO_PARAMS, "k": E / N})
    holder["opt"] = opt
    opt.optimize()


RUN = {"BNO": run_bno, "DE": run_de, "PSO": run_pso, "GA": run_ga}


def run_one(task):
    alg, fid, k, run = task
    path = os.path.join(TMP, f"{alg}_F{fid}_k{k:.2f}_r{run}.npz")
    if os.path.exists(path):
        return task
    warnings.filterwarnings("ignore")
    prob = CEC2022(fid, D)
    budget = Budget(prob, MAX_NFE)
    # BNO: the seeds of the main experiment (entropy_analysis3.py); others: one stream per algorithm
    rng = np.random.default_rng([fid, D, run] if alg == "BNO" else [fid, D, run, ALGS.index(alg)])
    rec = Recorder(prob, budget)
    RUN[alg](budget, rec, prob.LB, prob.UB, rng, int(round(k * N)))
    r = np.array(rec.rec, float)
    if len(r) > 1 and r[-1, 0] >= MAX_NFE:
        r = r[:-1]
    np.savez_compressed(path, rec=r)
    return task


def summary():
    """per algorithm and k, pooled over the 12 functions (3000 records per function):
    MAE of the prediction (B = 25, 50, 100), Pearson r (B = 50), share of large errors (|e| > 0.02, B = 50) with
    measured < predicted, and in the active regime (predicted H above the renewal plateau) the median excess kurtosis
    and the median share of coordinates on a bound of the survivors, and the Spearman correlation of the error with
    the kurtosis; per function: MAE (B = 50)."""
    import csv
    from scipy.stats import pearsonr, spearmanr
    c = {key: i for i, key in enumerate(KEYS, 1)}
    rows, frows = [], []
    for alg in ALGS:
        for k in KS:
            recs = {f: np.vstack([np.load(os.path.join(TMP, f"{alg}_F{f}_k{k:.2f}_r{r}.npz"))["rec"]
                                  for r in range(N_RUNS)]) for f in FIDS}
            R = np.vstack([recs[f] for f in FIDS])
            e = R[:, c["H50"]] - R[:, c["Hp50"]]
            act = R[:, c["Hp50"]] > (0.35 if k > 0 else 0.15)
            ku = R[:, c["kurt"]]
            ok = act & np.isfinite(ku)
            row = dict(algorithm=alg, k=k, records=len(R))
            for B in BINS:
                row[f"MAE_B{B}"] = np.mean(np.abs(R[:, c[f"H{B}"]] - R[:, c[f"Hp{B}"]]))
            row["r_B50"] = pearsonr(R[:, c["H50"]], R[:, c["Hp50"]])[0]
            big = np.abs(e) > 0.02
            row["share_large"] = np.mean(big)
            row["large_below"] = np.mean(e[big] < 0) if big.any() else np.nan
            row["MAE_B50_active"] = np.mean(np.abs(e[act]))
            row["kurt_active"] = np.median(ku[ok])
            row["atb_active"] = np.median(R[act, c["atb"]])
            row["atb_mean_active"] = np.mean(R[act, c["atb"]])
            row["rho_err_kurt"] = spearmanr(e[ok], ku[ok])[0]
            g = ok & (np.abs(ku) < 1)
            row["share_gauss"] = np.mean(g[ok])                 # active records with |excess kurtosis| < 1
            row["MAE_B50_gauss"] = np.mean(np.abs(e[g]))
            row["MAE_B50_nongauss"] = np.mean(np.abs(e[ok & ~g]))
            rows.append(row)
            for f in FIDS:
                ef = recs[f][:, c["H50"]] - recs[f][:, c["Hp50"]]
                frows.append(dict(algorithm=alg, k=k, function=f"F{f}", MAE_B50=np.mean(np.abs(ef)),
                                  r_B50=pearsonr(recs[f][:, c["H50"]], recs[f][:, c["Hp50"]])[0]))
    for name, rr in (("generality_pooled.csv", rows), ("generality_theory.csv", frows)):
        with open(os.path.join(HERE, "results", name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rr[0]))
            w.writeheader()
            for r in rr:
                w.writerow({a: (f"{b:.5g}" if isinstance(b, float) else b) for a, b in r.items()})
    for r in rows:
        print(" ".join(f"{a}={b:.4g}" if isinstance(b, float) else f"{a}={b}" for a, b in r.items()))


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
        for alg in ALGS:
            t0 = time.time(); run_one((alg, 4, 0.2, 99)); print(alg, f"{time.time() - t0:.1f} s")
        return
    tasks = [(alg, f, k, r) for alg in ALGS for k in KS for f in FIDS for r in range(N_RUNS)]
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_one, tasks), 1):
            if i % 60 == 0:
                print(f"{i}/{len(tasks)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("=== ALL DONE", flush=True)


if __name__ == "__main__":
    main()
