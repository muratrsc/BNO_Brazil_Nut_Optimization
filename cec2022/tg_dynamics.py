"""
Equation of motion of the granular temperature T_g = tr(Sigma) / [D (U - L)^2] of the surface layer (Section 5.7).

Proposition 4 of the paper: on an objective that is positively homogeneous about its minimiser, the BNO dynamics
commutes with dilations about the minimiser (exactly with the intruder step switched off, and as long as the
renewed grains are the worst grains and the survivors do not touch the bounds), so that the scaled bed
Y_t / sqrt(T_g(t)) is a time-homogeneous Markov chain and ln T_g(t) is an additive functional of it:
    E[ln T_g(t)] = ln T_g(0) - t / tau        (exponential cooling, rate independent of the scale)
    Var[ln T_g(t)] ~ 2 D_T t                  (log-normal fluctuations)
This script records T_g after every iteration.

  part "model": sphere f = |x - c|^2 and a rotated ellipsoid (condition number 1e3), shifted minimiser c,
                domain [-100, 100]^D, D in {5, 10, 20, 40} (N = 120) and N in {60, 240} (D = 10), k in {0, 0.2},
                plus a dilation check (domain [-1, 1]^D) and runs with the intruder step switched off; 30 runs,
                budget 10^4 D evaluations
  part "cec":   CEC 2022, D = 10, all twelve functions, k = 0.2, seeds of the main experiment, 30 runs

    python tg_dynamics.py              # runs -> results/tg_tmp/*.npz
    python tg_dynamics.py --summary    # results/tg_model.csv, tg_cec.csv
"""
from __future__ import annotations
import argparse
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import kurtosis

from algorithms import BNO_PARAMS, Budget, _BNOBudget
from cec2022_vec import CEC2022

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.path.join(HERE, "results", "tg_tmp")
N_RUNS = 30
FLOOR = 1e-26          # analysis window ends where T_g reaches the resolution of double precision positions


class Quadratic:
    """f(x) = (x - c)^T Q^T diag(a) Q (x - c), vectorised over rows; homogeneous of degree 2 about c."""

    def __init__(self, D, kind, scale, seed):
        rng = np.random.default_rng([seed, D, 7])
        self.LB, self.UB = -scale, scale
        self.c = rng.uniform(-0.6 * scale, 0.6 * scale, D)
        self.a = np.ones(D) if kind == "sphere" else 10.0 ** (3 * np.arange(D) / max(D - 1, 1))
        self.Q = np.eye(D) if kind == "sphere" else np.linalg.qr(rng.standard_normal((D, D)))[0]
        self.bias = 0.0

    def __call__(self, X):
        Y = (np.atleast_2d(X) - self.c) @ self.Q.T
        return np.sum(self.a * Y ** 2, axis=1)


def tasks_model():
    out = []
    for kind in ("sphere", "ellipsoid"):
        for D in (5, 10, 20, 40):
            for k in (0.0, 0.2):
                out.append(("model", kind, D, 120, k, 100.0, True))
    for N in (60, 240):
        for k in (0.0, 0.2):
            out.append(("model", "sphere", 10, N, k, 100.0, True))
    for k in (0.0, 0.2):
        out.append(("model", "sphere", 10, 120, k, 1.0, True))      # dilation check
        out.append(("model", "sphere", 10, 120, k, 100.0, False))   # intruder step off
    return [t + (r,) for t in out for r in range(N_RUNS)]


# mechanism study on the sphere, D = 10, N = 120 (kind = variant): operators switched off and surface fractions
VARIANTS = {"eta0": dict(eta=0.0), "noconv": dict(convection=False), "iso": dict(fabric=False),
            "noratchet": dict(ratchet_steps=0), "surf0.10": dict(surface=0.10), "surf0.25": dict(surface=0.25),
            "surf0.40": dict(surface=0.40)}
MECH = [("eta0", 0.0), ("eta0", 0.2), ("noconv", 0.0), ("noconv", 0.2), ("iso", 0.0), ("noratchet", 0.0),
        ("surf0.10", 0.0), ("surf0.25", 0.0), ("surf0.40", 0.0)]


def tasks_mech():
    return [("mech", v, 10, 120, k, 100.0, True, r) for v, k in MECH for r in range(N_RUNS)]


def tasks_cec():
    return [("cec", f"F{f}", 10, 120, 0.2, 0.0, True, r) for f in range(1, 13) for r in range(N_RUNS)]


def name(task):
    part, kind, D, N, k, scale, intr, run = task
    return f"{part}_{kind}_D{D}_N{N}_k{k:.2f}_s{scale:g}_i{int(intr)}_r{run}.npz"


def run_one(task):
    path = os.path.join(TMP, name(task))
    if os.path.exists(path):
        return task
    warnings.filterwarnings("ignore")
    part, kind, D, N, k, scale, intr, run = task
    if part == "cec":
        prob = CEC2022(int(kind[1:]), D)
        rng = np.random.default_rng([int(kind[1:]), D, run])           # seeds of the main experiment
        max_nfe = 200_000
    else:
        prob = Quadratic(D, "sphere" if part == "mech" else kind, scale, run)
        rng = np.random.default_rng([D, N, run, 11])
        max_nfe = 10_000 * D
    budget = Budget(prob, max_nfe)
    extra = VARIANTS[kind] if part == "mech" else {}
    m = max(2, int(extra.get("surface", 0.2) * N))
    rec = []
    holder = {}

    def cb(t, nfe, X, F):
        surf = np.argsort(F)[:m]
        C = X[surf] - X[surf].mean(axis=0)
        Tg = np.sum(C ** 2) / (m * D * (prob.UB - prob.LB) ** 2)
        surv = np.setdiff1d(np.arange(N), holder["opt"].renewed)
        Ys = X[surv]
        Ys = (Ys - Ys.mean(axis=0)) / (Ys.std(axis=0) + 1e-300)
        with np.errstate(all="ignore"):
            ku = float(np.nanmedian(kurtosis(Ys, axis=0)))
        rec.append([t, nfe, Tg, ku, budget.best - prob.bias])

    params = {**BNO_PARAMS, "N": N, "k": k, **extra}
    opt = _BNOBudget(budget, dim=D, lb=prob.LB, ub=prob.UB, seed=int(rng.integers(2**31)), callback=cb,
                     intruder=intr, **params)
    holder["opt"] = opt
    opt.optimize()
    np.savez_compressed(path, rec=np.array(rec, float))
    return task


# ------------------------------------------------------------------------------------------- analysis --
def load(task_prefix):
    recs = []
    for r in range(N_RUNS):
        recs.append(np.load(os.path.join(TMP, task_prefix + f"_r{r}.npz"))["rec"])
    return recs


def fit_group(recs, t0_frac=0.1):
    """Exponential-cooling fit over the window [t0, t1]: t0 after the initial transient, t1 where the median
    T_g reaches FLOOR or the shortest run ends. Returns rate per iteration and per 1000 evaluations, R^2 of the
    linear fit of the median ln T_g, the diffusion coefficient D_T from the linear growth of the between-run
    variance of ln T_g and its R^2, the median excess kurtosis of the scaled survivors, and the window."""
    T = min(len(r) for r in recs)
    lnT = np.array([np.log(np.maximum(r[:T, 2], 1e-300)) for r in recs])
    nfe = np.median(np.array([r[:T, 1] for r in recs]), axis=0)
    med = np.median(lnT, axis=0)
    # end of the window: FLOOR, or three decades above the final plateau of the median (precision limit of
    # the objective, e.g. an error of exactly zero), whichever comes first
    below = np.where(med < max(np.log(FLOOR), med.min() + np.log(1e3)))[0]
    t1 = below[0] if below.size else T
    t0 = max(1, int(t0_frac * t1))
    if t1 - t0 < 10:
        return None
    t = np.arange(t0, t1)
    A = np.vstack([t, np.ones_like(t)]).T
    sl, ic = np.linalg.lstsq(A, med[t0:t1], rcond=None)[0]
    res = med[t0:t1] - (sl * t + ic)
    r2 = 1 - res.var() / med[t0:t1].var()
    var = lnT[:, t0:t1].var(axis=0, ddof=1)
    vs, vi = np.linalg.lstsq(A, var, rcond=None)[0]
    vres = var - (vs * t + vi)
    vr2 = 1 - vres.var() / var.var() if var.var() > 0 else np.nan
    evals_per_it = (nfe[t1 - 1] - nfe[t0]) / (t1 - 1 - t0)
    ku = np.median(np.array([r[t0:t1, 3] for r in recs]))
    # Haff-type algebraic law ln T = a - 2 ln(1 + t / t_c) fitted on the same window, for comparison
    best_haff = np.inf
    for tc in np.logspace(-1, 4, 200):
        x = -2 * np.log1p(t / tc)
        a = np.mean(med[t0:t1] - x)
        best_haff = min(best_haff, np.mean((med[t0:t1] - a - x) ** 2))
    r2_haff = 1 - best_haff / med[t0:t1].var()
    return dict(rate_it=-sl, rate_kevals=-sl / evals_per_it * 1000, tau_it=-1 / sl, R2=r2,
                D_T=vs / 2, R2_var=vr2, kurt=ku, t0=t0, t1=t1, evals_per_it=evals_per_it, R2_haff=r2_haff,
                lnT_drop=med[t0] - med[t1 - 1])


def summary():
    import csv
    rows = []
    seen = []
    for task in tasks_model():
        key = name(task).rsplit("_r", 1)[0]
        if key in seen:
            continue
        seen.append(key)
        part, kind, D, N, k, scale, intr, _ = task
        res = fit_group(load(key))
        rows.append(dict(kind=kind, D=D, N=N, k=k, scale=scale, intruder=int(intr), **(res or {})))
    for v, k in MECH:
        key = name(("mech", v, 10, 120, k, 100.0, True, 0)).rsplit("_r", 1)[0]
        res = fit_group(load(key))
        rows.append(dict(kind="sphere:" + v, D=10, N=120, k=k, scale=100.0, intruder=1, **(res or {})))
    crow = []
    for f in range(1, 13):
        key = name(("cec", f"F{f}", 10, 120, 0.2, 0.0, True, 0)).rsplit("_r", 1)[0]
        recs = load(key)
        res = fit_group(recs)
        crow.append(dict(function=f"F{f}", **(res or {})))
    for fn, rr in (("tg_model.csv", rows), ("tg_cec.csv", crow)):
        keys = []
        for r in rr:
            keys += [x for x in r if x not in keys]
        with open(os.path.join(HERE, "results", fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            for r in rr:
                w.writerow({a: (f"{b:.5g}" if isinstance(b, float) else b) for a, b in r.items()})
    for r in rows + crow:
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
        for t in (("model", "sphere", 40, 120, 0.2, 100.0, True, 99), ("cec", "F1", 10, 120, 0.2, 0.0, True, 99)):
            t0 = time.time(); run_one(t); print(t, f"{time.time() - t0:.1f} s")
        return
    tasks = tasks_model() + tasks_mech() + tasks_cec()
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(run_one, tasks), 1):
            if i % 60 == 0:
                print(f"{i}/{len(tasks)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("=== ALL DONE", flush=True)


if __name__ == "__main__":
    main()
