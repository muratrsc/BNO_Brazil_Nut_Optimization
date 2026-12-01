"""
Population entropy and diversity of BNO during the search (CEC 2022, D = 10, 30 runs).

H(t)  = (1/D) sum_j  -sum_b p_jb ln p_jb / ln B      (B = 50 equal bins on [-100, 100] per coordinate)
Div(t) = mean_i || x_i - centroid || / (sqrt(D) (U - L))
Both are recorded at the end of every iteration and interpolated on a grid of the evaluation budget.

    python entropy_analysis.py      # results/entropy_D10.npz, results/entropy_D10.png
"""
from __future__ import annotations
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np

from algorithms import BNO_PARAMS, Budget, _BNOBudget
from cec2022_vec import CEC2022

D, MAX_NFE, N_RUNS, BINS = 10, 200_000, 30, 50
FIDS = (1, 4, 7, 12)
NAMES = {1: "F1 (unimodal)", 4: "F4 (multimodal)", 7: "F7 (hybrid)", 12: "F12 (composition)"}
GRID = np.linspace(0, 1, 101)
HERE = os.path.dirname(os.path.abspath(__file__))


def entropy(X, lb, ub):
    H = 0.0
    for j in range(X.shape[1]):
        c, _ = np.histogram(X[:, j], bins=BINS, range=(lb, ub))
        p = c[c > 0] / c.sum()
        H += -np.sum(p * np.log(p)) / np.log(BINS)
    return H / X.shape[1]


def run_one(task):
    fid, run = task
    warnings.filterwarnings("ignore")
    prob = CEC2022(fid, D)
    budget = Budget(prob, MAX_NFE)
    rng = np.random.default_rng([fid, D, run])
    rec = []

    def cb(t, nfe, X, F):
        div = np.mean(np.linalg.norm(X - X.mean(axis=0), axis=1)) / (np.sqrt(D) * (prob.UB - prob.LB))
        rec.append((nfe, entropy(X, prob.LB, prob.UB), div, budget.best - prob.bias))

    _BNOBudget(budget, dim=D, lb=prob.LB, ub=prob.UB, seed=int(rng.integers(2**31)),
               callback=cb, **BNO_PARAMS).optimize()
    rec = np.array(rec)
    if len(rec) > 1 and rec[-1, 0] >= MAX_NFE:   # last iteration is cut by the budget (unevaluated rows)
        rec = rec[:-1]
    x = rec[:, 0] / MAX_NFE
    return fid, run, [np.interp(GRID, x, rec[:, k]) for k in (1, 2, 3)]


def main():
    tasks = [(f, r) for f in FIDS for r in range(N_RUNS)]
    with Pool(4) as pool:
        out = pool.map(run_one, tasks)
    data = {f"F{f}_{k}": np.array([o[2][i] for o in out if o[0] == f])
            for f in FIDS for i, k in enumerate(("H", "div", "err"))}
    np.savez(os.path.join(HERE, "results", "entropy_D10.npz"), grid=GRID, **data)
    for f in FIDS:
        H = np.median(data[f"F{f}_H"], axis=0)
        print(f"F{f}: H at 0/10/25/50/100% = " + " ".join(f"{H[i]:.3f}" for i in (0, 10, 25, 50, 100)))

    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    V = BNO_PARAMS["V0"] * (1 - GRID) ** BNO_PARAMS["gamma"]
    for f in FIDS:
        axes[0].plot(GRID * 100, np.median(data[f"F{f}_H"], axis=0), label=NAMES[f], lw=1.6)
        axes[1].semilogy(GRID * 100, np.maximum(np.median(data[f"F{f}_div"], axis=0), 1e-12),
                         label=NAMES[f], lw=1.6)
    axes[0].plot(GRID * 100, V / V[0], "k--", lw=1, label="$V_t/V_0$")
    # entropy floor of a collapsed bed plus kN renewed grains in distinct bins
    k, N = BNO_PARAMS["k"], BNO_PARAMS["N"]
    E = int(k * N)
    floor = (-(1 - E / N) * np.log(1 - E / N) + (E / N) * np.log(N)) / np.log(BINS)
    axes[0].axhline(floor, color="grey", ls=":", lw=1, label=f"renewal floor {floor:.2f}")
    print(f"predicted entropy floor {floor:.3f}")
    axes[0].set_ylabel("normalised population entropy $H$")
    axes[1].set_ylabel("population diversity Div")
    for ax in axes:
        ax.set_xlabel("% of evaluation budget")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "entropy_D10.png"), dpi=300)


if __name__ == "__main__":
    sys.exit(main())
