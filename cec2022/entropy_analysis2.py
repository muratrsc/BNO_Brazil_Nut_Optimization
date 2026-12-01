"""
Population entropy of BNO, revised analysis (CEC 2022, D = 10, 30 runs).

Measures recorded at the end of every iteration (after renewal):
  H      coordinate-wise histogram entropy, (1/D) sum_j -sum_b p_jb ln p_jb / ln B   (B = 50 bins per coordinate)
  Hjoint joint histogram entropy on the same grid (B^D cells), -sum_c p_c ln p_c / ln N
  Div    mean_i ||x_i - centroid|| / (sqrt(D)(U - L))

Renewal model. If the N - E surviving grains share one cell and the E = floor(kN) renewed grains are
uniform on the domain, the bin counts of one coordinate are (N - E) + Bin(E, 1/B) for the survivors' bin
and Bin(E, 1/B) for each other bin, so the expected coordinate entropy follows exactly from linearity of
expectation (expected_H). Its supremum (all renewed grains in distinct bins) is sup_H. On the joint grid
collisions have probability O(E^2 / B^D) and the joint entropy equals sup_H with ln N in place of ln B.

Experiments:
  main  F1, F4, F7, F12 with the default k = 0.20 (same seeds as entropy_analysis.py)
  sweep F1, F12 with k in {0, 0.05, 0.10, 0.30} (k = 0.20 taken from main)

    python entropy_analysis2.py   # results/entropy2_D10.npz, entropy2_D10.png, entropy_k_D10.png, entropy_k_D10.csv
"""
from __future__ import annotations
import csv
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
from scipy.stats import binom, spearmanr

from algorithms import BNO_PARAMS, Budget, _BNOBudget
from cec2022_vec import CEC2022

D, MAX_NFE, N_RUNS, BINS = 10, 200_000, 30, 50
N = BNO_PARAMS["N"]
FIDS = tuple(range(1, 13))           # all functions recorded at k = 0.2
PLOT_FIDS = (1, 4, 7, 12)
NAMES = {1: "F1 (unimodal)", 4: "F4 (multimodal)", 7: "F7 (hybrid)", 12: "F12 (composition)"}
K_SWEEP = (0.0, 0.05, 0.10, 0.20, 0.30)
SWEEP_FIDS = (1, 12)
GRID = np.linspace(0, 1, 101)
PLATEAU = (GRID >= 0.50) & (GRID <= 0.95)
HERE = os.path.dirname(os.path.abspath(__file__))


def n_renewed(k):
    return int(np.floor(k * N))


def _h(c):
    c = np.asarray(c, float)
    p = c / N
    return np.where(c > 0, -p * np.log(np.where(c > 0, p, 1.0)), 0.0)


def expected_H(E, B=BINS):
    if E == 0:
        return 0.0
    x = np.arange(E + 1)
    pk = binom.pmf(x, E, 1 / B)
    return (np.sum(pk * _h(N - E + x)) + (B - 1) * np.sum(pk * _h(x))) / np.log(B)


def sd_H(E, B=BINS, reps=20000, seed=1):
    """standard deviation of the coordinate entropy of one coordinate and of the D-average (Monte Carlo)"""
    if E == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    s = np.empty(reps)
    for r in range(reps):
        c = np.bincount(rng.integers(0, B, E), minlength=B).astype(float)
        c[0] += N - E
        p = c[c > 0] / N
        s[r] = -(p * np.log(p)).sum() / np.log(B)
    return s.std(), s.std() / np.sqrt(D)


def sup_H(E, base):
    if E == 0:
        return 0.0
    q = E / N
    return (-(1 - q) * np.log(1 - q) + q * np.log(N)) / np.log(base)


def entropies(X, lb, ub):
    idx = np.clip(((X - lb) / (ub - lb) * BINS).astype(int), 0, BINS - 1)
    H = 0.0
    for j in range(X.shape[1]):
        c = np.bincount(idx[:, j], minlength=BINS)
        p = c[c > 0] / c.sum()
        H += -np.sum(p * np.log(p)) / np.log(BINS)
    _, cnt = np.unique(idx, axis=0, return_counts=True)
    p = cnt / cnt.sum()
    return H / X.shape[1], -np.sum(p * np.log(p)) / np.log(len(X))


def run_one(task):
    fid, k, run = task
    warnings.filterwarnings("ignore")
    prob = CEC2022(fid, D)
    budget = Budget(prob, MAX_NFE)
    rng = np.random.default_rng([fid, D, run])
    rec = []

    holder = {}
    m_surf = max(2, int(0.2 * BNO_PARAMS["N"]))     # surface layer of the percolation step (s = 0.2)

    def cb(t, nfe, X, F):
        div = np.mean(np.linalg.norm(X - X.mean(axis=0), axis=1)) / (np.sqrt(D) * (prob.UB - prob.LB))
        H, Hj = entropies(X, prob.LB, prob.UB)
        # granular temperature: trace of the fabric covariance of the surface layer (per coordinate, /(U-L)^2)
        surf = np.argsort(F)[:m_surf]
        C = X[surf] - X[surf].mean(axis=0)
        temp = np.sum(C ** 2) / m_surf / D / (prob.UB - prob.LB) ** 2
        # segregation index: Spearman correlation between depth (rank) and distance to the best grain
        dist = np.linalg.norm(X - X[np.argmin(F)], axis=1)
        S_all = spearmanr(F, dist)[0]
        keep = np.setdiff1d(np.arange(len(F)), holder["opt"].renewed)
        S_surv = spearmanr(F[keep], dist[keep])[0]
        rec.append((nfe, H, Hj, div, budget.best - prob.bias, temp, S_all, S_surv))

    opt = _BNOBudget(budget, dim=D, lb=prob.LB, ub=prob.UB, seed=int(rng.integers(2**31)),
                     callback=cb, **{**BNO_PARAMS, "k": k})
    holder["opt"] = opt
    opt.optimize()
    rec = np.array(rec)
    if len(rec) > 1 and rec[-1, 0] >= MAX_NFE:   # last iteration is cut by the budget (unevaluated rows)
        rec = rec[:-1]
    x = rec[:, 0] / MAX_NFE
    return fid, k, run, [np.interp(GRID, x, np.nan_to_num(rec[:, c], nan=0.0)) for c in (1, 2, 3, 4, 5, 6, 7)]


def main():
    k0 = BNO_PARAMS["k"]
    tasks = [(f, k0, r) for f in FIDS for r in range(N_RUNS)]
    tasks += [(f, k, r) for f in SWEEP_FIDS for k in K_SWEEP if k != k0 for r in range(N_RUNS)]
    t0 = time.time()
    out = []
    with Pool(4) as pool:
        for i, o in enumerate(pool.imap_unordered(run_one, tasks), 1):
            out.append(o)
            if i % 30 == 0:
                print(f"{i}/{len(tasks)} {(time.time() - t0) / 60:.1f} min", flush=True)
    keys = ("H", "Hjoint", "div", "err", "temp", "S_all", "S_surv")
    data = {}
    for f in FIDS:
        for k in K_SWEEP:
            sel = sorted([o for o in out if o[0] == f and o[1] == k], key=lambda o: o[2])
            if sel:
                for i, name in enumerate(keys):
                    data[f"F{f}_k{k:.2f}_{name}"] = np.array([o[3][i] for o in sel])
    np.savez(os.path.join(HERE, "results", "entropy2_D10.npz"), grid=GRID, **data)

    # ---- theory vs measurement table (plateau = mean over 50-95 % of the budget, per run)
    rows = []
    for k in K_SWEEP:
        E = n_renewed(k)
        eh, (sd1, sdD) = expected_H(E), sd_H(E)
        row = {"k": k, "E": E, "sup_H": sup_H(E, BINS), "E[H]": eh, "sd(H) model": sdD,
               "Hjoint model": sup_H(E, N)}
        for f in SWEEP_FIDS:
            for name in ("H", "Hjoint"):
                pl = data[f"F{f}_k{k:.2f}_{name}"][:, PLATEAU].mean(axis=1)
                row[f"F{f} {name} mean"] = pl.mean()
                row[f"F{f} {name} sd"] = pl.std(ddof=1)
                row[f"F{f} {name} median"] = np.median(pl)
            pl = data[f"F{f}_k{k:.2f}_H"][:, PLATEAU].mean(axis=1)
            row[f"F{f} runs within 0.01"] = int(np.sum(np.abs(pl - eh) < 0.01))
            row[f"F{f} median final error"] = float(np.median(data[f"F{f}_k{k:.2f}_err"][:, -1]))
        rows.append(row)
    with open(os.path.join(HERE, "results", "entropy_k_D10.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()})
    for f in FIDS:
        pl = data[f"F{f}_k{k0:.2f}_H"][:, PLATEAU].mean(axis=1)
        plj = data[f"F{f}_k{k0:.2f}_Hjoint"][:, PLATEAU].mean(axis=1)
        print(f"F{f} k=0.20 plateau H {pl.mean():.4f}+-{pl.std(ddof=1):.4f} (median {np.median(pl):.4f}); "
              f"Hjoint {plj.mean():.4f}+-{plj.std(ddof=1):.4f} (median {np.median(plj):.4f})")

    import matplotlib.pyplot as plt
    E0 = n_renewed(k0)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for f in PLOT_FIDS:
        for ax, name in zip(axes, ("H", "Hjoint", "div")):
            y = np.median(data[f"F{f}_k{k0:.2f}_{name}"], axis=0)
            if name == "div":
                ax.semilogy(GRID * 100, np.maximum(y, 1e-12), label=NAMES[f], lw=1.6)
            else:
                ax.plot(GRID * 100, y, label=NAMES[f], lw=1.6)
    V = BNO_PARAMS["V0"] * (1 - GRID) ** BNO_PARAMS["gamma"]
    axes[0].plot(GRID * 100, V / V[0], "k--", lw=1, label="$V_t/V_0$")
    axes[0].axhline(expected_H(E0), color="grey", ls=":", lw=1.2, label=f"renewal model E[H] = {expected_H(E0):.3f}")
    axes[1].axhline(sup_H(E0, N), color="grey", ls=":", lw=1.2, label=f"renewal model = {sup_H(E0, N):.3f}")
    axes[0].set_ylabel("coordinate-wise entropy $H$")
    axes[1].set_ylabel("joint entropy $H_{\\mathrm{joint}}$")
    axes[2].set_ylabel("population diversity Div")
    for ax in axes:
        ax.set_xlabel("% of evaluation budget")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "entropy2_D10.png"), dpi=300)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    Es = np.arange(0, 41)
    ks = Es / N
    axes[0].plot(ks, [expected_H(E) for E in Es], "k-", lw=1.4, label="renewal model E[H]")
    axes[0].plot(ks, [sup_H(E, BINS) for E in Es], "k:", lw=1, label="supremum (distinct bins)")
    axes[1].plot(ks, [sup_H(E, N) for E in Es], "k-", lw=1.4, label="renewal model")
    for f, mk, col in zip(SWEEP_FIDS, ("o", "s"), ("C0", "C3")):
        for ax, name in zip(axes, ("H", "Hjoint")):
            pls = [data[f"F{f}_k{k:.2f}_{name}"][:, PLATEAU].mean(axis=1) for k in K_SWEEP]
            kk = np.array([n_renewed(k) / N for k in K_SWEEP]) + (0.003 if f == 12 else -0.003)
            ax.errorbar(kk, [np.median(p) for p in pls],
                        yerr=[[np.median(p) - np.percentile(p, 25) for p in pls],
                              [np.percentile(p, 75) - np.median(p) for p in pls]],
                        fmt=mk, color=col, ms=5, capsize=3, label=f"F{f} measured (median, IQR)")
    axes[0].set_ylabel("plateau of $H$")
    axes[1].set_ylabel("plateau of $H_{\\mathrm{joint}}$")
    for ax in axes:
        ax.set_xlabel("renewal ratio $k = E/N$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "entropy_k_D10.png"), dpi=300)
    # ---- granular temperature and segregation index
    seg_rows = []
    for f in FIDS:
        g = lambda name: data[f"F{f}_k{k0:.2f}_{name}"]
        Sv, Sa, T = g("S_surv"), g("S_all"), g("temp")
        seg_rows.append({"function": f"F{f}",
                         **{f"S_surv {p}%": float(np.median(Sv[:, p])) for p in (5, 10, 25, 50, 100)},
                         "S_surv plateau mean": float(Sv[:, PLATEAU].mean()),
                         "S_surv plateau sd(runs)": float(Sv[:, PLATEAU].mean(axis=1).std(ddof=1)),
                         "S_all plateau mean": float(Sa[:, PLATEAU].mean()),
                         "T(50%)/T(0)": float(np.median(T[:, 50] / T[:, 0])),
                         "T(100%)/T(0)": float(np.median(T[:, 100] / T[:, 0])),
                         "H plateau": float(g("H")[:, PLATEAU].mean()),
                         "median final error": float(np.median(g("err")[:, -1]))})
    with open(os.path.join(HERE, "results", "segregation_D10.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(seg_rows[0]))
        w.writeheader()
        w.writerows(seg_rows)
    for r in seg_rows:
        print({a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for f in PLOT_FIDS:
        T = data[f"F{f}_k{k0:.2f}_temp"]
        line, = axes[0].semilogy(GRID * 100, np.median(T / T[:, :1], axis=0), lw=1.6, label=NAMES[f])
        axes[1].plot(GRID * 100, np.median(data[f"F{f}_k{k0:.2f}_S_surv"], axis=0), lw=1.6, color=line.get_color(),
                     label=NAMES[f])
        axes[1].plot(GRID * 100, np.median(data[f"F{f}_k{k0:.2f}_S_all"], axis=0), lw=0.9, ls="--",
                     color=line.get_color())
    Vn = (1 - GRID) ** BNO_PARAMS["gamma"]
    axes[0].semilogy(GRID[:-1] * 100, Vn[:-1], "k--", lw=1, label="$V_t/V_0$")
    axes[0].set_ylabel("granular temperature $T_g(t)/T_g(0)$")
    axes[1].set_ylabel("segregation index $S$")
    axes[1].plot([], [], "k-", lw=1.6, label="surviving grains")
    axes[1].plot([], [], "k--", lw=0.9, label="all grains")
    for ax in axes:
        ax.set_xlabel("% of evaluation budget")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "segregation_D10.png"), dpi=300)
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    sys.exit(main())
