"""
Lennard-Jones cluster application: minimise the energy of N atoms,

    E(x) = 4 * sum_{i<j} (r_ij^-12 - r_ij^-6)     (reduced units, epsilon = sigma = 1),

over the 3N coordinates in the box [-N^(1/3), N^(1/3)]^(3N), with the same
algorithms and budget counter as the CEC 2022 study (budget 10 000 * 3N).
Reference energies are the putative global minima of the Cambridge Cluster
Database (http://doye.chem.ox.ac.uk/jon/structures/LJ/tables.150.html).

    python run_lj.py                # full experiment, results/lj_runs.jsonl (resumable)
    python run_lj.py --time-test    # one run per algorithm on LJ13
    python run_lj.py --summary      # tables from the finished runs
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import warnings
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cec2022"))
from algorithms import ALGORITHMS, Budget  # noqa: E402

# Cambridge Cluster Database, putative global minima (energy, point group)
E_STAR = {8: -19.821489, 10: -28.422532, 13: -44.326801, 15: -52.322627,
          19: -72.659782}
SIZES = list(E_STAR)
N_RUNS = 30
NFE_PER_DIM = 10_000
SUCCESS_TOL = 1e-4
OUT = os.path.join(HERE, "results", "lj_runs.jsonl")


class LennardJones:
    def __init__(self, n_atoms):
        self.n = n_atoms
        self.D = 3 * n_atoms
        self.UB = float(n_atoms ** (1 / 3))
        self.LB = -self.UB
        self.iu = np.triu_indices(n_atoms, 1)

    def __call__(self, X):
        P = np.atleast_2d(X).reshape(-1, self.n, 3)
        diff = P[:, :, None, :] - P[:, None, :, :]
        r2 = np.sum(diff ** 2, axis=3)[:, self.iu[0], self.iu[1]]
        inv6 = 1.0 / np.maximum(r2, 1e-12) ** 3
        return 4.0 * np.sum(inv6 * inv6 - inv6, axis=1)


def run_one(task):
    alg, n, run = task
    warnings.filterwarnings("ignore")
    prob = LennardJones(n)
    budget = Budget(prob, NFE_PER_DIM * prob.D)
    rng = np.random.default_rng([38, n, run])     # same seed for every algorithm
    t0 = time.perf_counter()
    ALGORITHMS[alg](budget, prob.D, prob.LB, prob.UB, rng)
    return dict(alg=alg, n=n, run=run, energy=float(budget.best),
                gap=float(budget.best - E_STAR[n]), nfe=budget.nfe,
                seconds=time.perf_counter() - t0)


def summary():
    from scipy.stats import ranksums
    rows = defaultdict(list)
    with open(OUT) as fh:
        for line in fh:
            r = json.loads(line)
            rows[(r["alg"], r["n"])].append(r)
    algs = ["BNO"] + [a for a in ALGORITHMS if a != "BNO"]
    print(f"{'N':>3s} {'E*':>11s} " + "".join(f"{a:>22s}" for a in algs))
    lines = ["n,E_star," + ",".join(f"{a} best,{a} mean,{a} std,{a} success" for a in algs)]
    for n in SIZES:
        cells, csv = [], [str(n), f"{E_STAR[n]}"]
        bno_gap = [r["gap"] for r in rows[("BNO", n)]]
        for a in algs:
            E = np.array([r["energy"] for r in rows[(a, n)]])
            G = np.array([r["gap"] for r in rows[(a, n)]])
            succ = int(np.sum(G < SUCCESS_TOL))
            sign = ""
            if a != "BNO" and len(G) and len(bno_gap):
                p = 1.0 if np.allclose(G, bno_gap) else ranksums(bno_gap, G).pvalue
                sign = "=" if p >= 0.05 else ("+" if np.median(bno_gap) < np.median(G) else "-")
            cells.append(f"{E.mean():10.4f} {succ:2d}/{len(E):<2d}{sign:>2s}")
            csv += [f"{E.min():.6f}", f"{E.mean():.6f}", f"{E.std(ddof=1):.6f}", f"{succ}/{len(E)}"]
        print(f"{n:3d} {E_STAR[n]:11.6f} " + "".join(f"{c:>22s}" for c in cells))
        lines.append(",".join(csv))
    with open(os.path.join(HERE, "results", "lj_summary.csv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("(mean energy, successes |E-E*|<1e-4, Wilcoxon rank-sum vs BNO: + BNO better, - worse)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-test", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.summary:
        return summary()
    if args.time_test:
        for alg in ALGORITHMS:
            r = run_one((alg, 13, 0))
            print(f"{alg:8s} LJ13 E={r['energy']:.6f} gap={r['gap']:.2e} {r['seconds']:.1f}s", flush=True)
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {(r["alg"], r["n"], r["run"]) for r in map(json.loads, fh)}
    tasks = [(a, n, r) for n in SIZES for r in range(N_RUNS) for a in ALGORITHMS if (a, n, r) not in done]
    print(f"{len(done)} runs already done, {len(tasks)} to go", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(OUT, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 50 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"{i}/{len(tasks)}  elapsed {el / 60:.1f} min  eta {el / i * (len(tasks) - i) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
