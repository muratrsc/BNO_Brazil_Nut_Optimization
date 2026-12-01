"""
Lennard-Jones clusters with local descent (memetic / "transformed landscape" protocol).

Every algorithm sees the same Baldwinian fitness (Wales & Doye 1997): a candidate x is
mapped to the energy of the local minimum reached by L-BFGS-B from x, E~(x) = E(LBFGS(x)).
The positions inside each algorithm are not changed. The budget counts every energy +
gradient call made inside the descents, so all methods pay the same price per descent.
All population-based methods use the same population size (POP) in this setting, and a
plain basin-hopping (Monte Carlo + minimisation) run is added as the standard reference.

    python run_lj_hybrid.py                # full experiment, results/lj_hybrid_runs.jsonl
    python run_lj_hybrid.py --time-test    # one run per algorithm on LJ13 and LJ19
    python run_lj_hybrid.py --summary      # tables from the finished runs
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
import warnings
from collections import defaultdict
from functools import partial
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cec2022"))
from algorithms import ALGORITHMS, Budget  # noqa: E402
from run_lj import E_STAR as E_EASY, LennardJones  # noqa: E402

# hard clusters (Cambridge Cluster Database): LJ26 Td, LJ30 C2v, LJ38 Oh (double funnel)
E_HARD = {26: -108.315616, 30: -128.286571, 38: -173.928427}
E_STAR = {**E_EASY, **E_HARD}
SIZES = list(E_STAR)
N_RUNS = 30
NFE_PER_DIM = 2_000          # energy+gradient calls per dimension
POP = 30
SUCCESS_TOL = 1e-4
OUT = os.path.join(HERE, "results", "lj_hybrid_runs.jsonl")


def energy_grad(x, n):
    P = x.reshape(n, 3)
    diff = P[:, None, :] - P[None, :, :]
    r2 = np.sum(diff ** 2, axis=2)
    np.fill_diagonal(r2, np.inf)
    s = 1.0 / np.maximum(r2, 1e-12)
    s3 = s ** 3
    E = 2.0 * np.sum(s3 * s3 - s3)                       # each pair counted twice
    dEdr2 = 4.0 * (-6.0 * s3 * s3 * s + 3.0 * s3 * s)
    g = 2.0 * np.sum(dEdr2[:, :, None] * diff, axis=1)
    return E, g.ravel()


class LocalBudget(Budget):
    """Budget whose fitness is the energy after an L-BFGS-B descent, paid per E+grad call."""

    def __init__(self, prob, max_nfe):
        super().__init__(prob, max_nfe)
        self.prob = prob
        self.bounds = [(prob.LB, prob.UB)] * prob.D

    def descend(self, x):
        left = self.max_nfe - self.nfe
        res = minimize(energy_grad, x, args=(self.prob.n,), jac=True, method="L-BFGS-B",
                       bounds=self.bounds,
                       options=dict(maxfun=left, maxiter=10_000, ftol=1e-13, gtol=1e-7))
        self.nfe += res.nfev
        return float(res.fun), res.x

    def __call__(self, X):
        X = np.atleast_2d(X)
        F = np.full(len(X), np.inf)
        for i, x in enumerate(X):
            if self.exhausted:
                break
            F[i], _ = self.descend(x)
            if F[i] < self.best:
                self.best = F[i]
                self.trace_nfe.append(self.nfe)
                self.trace_best.append(F[i])
        return F


def basin_hopping(budget, D, lb, ub, rng, step=0.36, T=0.8):
    """Wales-Doye basin hopping: random displacement of all atoms + descent + Metropolis."""
    E, x = budget.descend(rng.uniform(lb, ub, D))
    budget.best = min(budget.best, E)
    while not budget.exhausted:
        E_new, x_new = budget.descend(np.clip(x + rng.uniform(-step, step, D), lb, ub))
        if E_new < budget.best:
            budget.best = E_new
            budget.trace_nfe.append(budget.nfe)
            budget.trace_best.append(E_new)
        if E_new <= E or rng.random() < np.exp(-(E_new - E) / T):
            x, E = x_new, E_new


HYBRID = {
    "BNO": partial(ALGORITHMS["BNO"], N=POP),
    "PSO": partial(ALGORITHMS["PSO"], N=POP),
    "DE": partial(ALGORITHMS["DE"], N=POP),
    "L-SHADE": partial(ALGORITHMS["L-SHADE"], N_init=POP),
    "CMA-ES": ALGORITHMS["CMA-ES"],
    "GWO": partial(ALGORITHMS["GWO"], N=POP),
    "GSA": partial(ALGORITHMS["GSA"], N=POP),
    "BH": basin_hopping,
}


def run_one(task):
    alg, n, run = task
    warnings.filterwarnings("ignore")
    prob = LennardJones(n)
    budget = LocalBudget(prob, NFE_PER_DIM * prob.D)
    rng = np.random.default_rng([39, n, run])
    t0 = time.perf_counter()
    HYBRID[alg](budget, prob.D, prob.LB, prob.UB, rng)
    return dict(alg=alg, n=n, run=run, energy=float(budget.best),
                gap=float(budget.best - E_STAR[n]), nfe=budget.nfe,
                hit_nfe=next((int(t) for t, b in zip(budget.trace_nfe, budget.trace_best)
                              if b - E_STAR[n] < SUCCESS_TOL), None),
                seconds=time.perf_counter() - t0)


def summary():
    from scipy.stats import ranksums
    rows = defaultdict(list)
    with open(OUT) as fh:
        for line in fh:
            r = json.loads(line)
            rows[(r["alg"], r["n"])].append(r)
    algs = list(HYBRID)
    print(f"{'N':>3s} {'E*':>11s} " + "".join(f"{a:>22s}" for a in algs))
    lines = ["n,E_star," + ",".join(f"{a} best,{a} mean,{a} std,{a} success,{a} median hit nfe"
                                    for a in algs)]
    ranks = []
    sizes = sorted({n for _, n in rows})
    for n in sizes:
        cells, csv = [], [str(n), f"{E_STAR[n]}"]
        bno_gap = [r["gap"] for r in rows[("BNO", n)]]
        means = []
        for a in algs:
            E = np.array([r["energy"] for r in rows[(a, n)]])
            G = np.array([r["gap"] for r in rows[(a, n)]])
            hits = [r["hit_nfe"] for r in rows[(a, n)] if r["hit_nfe"] is not None]
            succ = int(np.sum(G < SUCCESS_TOL))
            sign = ""
            if a != "BNO":
                p = 1.0 if np.allclose(G, bno_gap) else ranksums(bno_gap, G).pvalue
                sign = "=" if p >= 0.05 else ("+" if np.mean(bno_gap) < np.mean(G) else "-")
            means.append(E.mean())
            cells.append(f"{E.mean():10.4f} {succ:2d}/{len(E):<2d}{sign:>2s}")
            csv += [f"{E.min():.6f}", f"{E.mean():.6f}", f"{E.std(ddof=1):.6f}", f"{succ}/{len(E)}",
                    f"{np.median(hits):.0f}" if hits else ""]
        from scipy.stats import rankdata
        ranks.append(rankdata(means))
        print(f"{n:3d} {E_STAR[n]:11.6f} " + "".join(f"{c:>22s}" for c in cells))
        lines.append(",".join(csv))
    print("avg rank        " + "".join(f"{r:22.2f}" for r in np.mean(ranks, axis=0)))
    with open(os.path.join(HERE, "results", "lj_hybrid_summary.csv"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("(mean energy, successes |E-E*|<1e-4, Wilcoxon rank-sum vs BNO: + BNO better, - worse)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-test", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--check-grad", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--sizes", type=int, nargs="+", default=SIZES)
    args = ap.parse_args()
    if args.summary:
        return summary()
    if args.check_grad:
        from scipy.optimize import check_grad
        rng = np.random.default_rng(0)
        for n in (2, 8, 13):
            x = rng.uniform(-n ** (1 / 3), n ** (1 / 3), 3 * n)
            E, _ = energy_grad(x, n)
            print(n, "E match:", np.isclose(E, LennardJones(n)(x)[0]),
                  "grad err:", check_grad(lambda v: energy_grad(v, n)[0], lambda v: energy_grad(v, n)[1], x))
        return
    if args.time_test:
        for n in (13, 19):
            for alg in HYBRID:
                r = run_one((alg, n, 0))
                print(f"LJ{n} {alg:8s} E={r['energy']:.6f} gap={r['gap']:.2e} hit={r['hit_nfe']} "
                      f"{r['seconds']:.1f}s", flush=True)
        return
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {(r["alg"], r["n"], r["run"]) for r in map(json.loads, fh)}
    tasks = [(a, n, r) for n in args.sizes for r in range(N_RUNS) for a in HYBRID if (a, n, r) not in done]
    print(f"{len(done)} runs already done, {len(tasks)} to go", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(OUT, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 50 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"{i}/{len(tasks)}  elapsed {el / 60:.1f} min  eta {el / i * (len(tasks) - i) / 60:.1f} min",
                      flush=True)


if __name__ == "__main__":
    main()
