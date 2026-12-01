"""
Runs every algorithm on CEC 2017 (F1, F3-F30, D = 10 and 30) with the official
budgets (10 000 D evaluations) and 30 independent runs (independent benchmark check).
Each finished run is appended as one JSON line to results/runs.jsonl, so an
interrupted experiment resumes where it stopped.

    python run_cec17.py                 # full experiment (4 worker processes)
    python run_cec17.py --dims 10       # only D = 10
    python run_cec17.py --time-test     # one run per algorithm, prints run times
"""
from __future__ import annotations
import argparse
import json
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np

import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cec2022"))
from algorithms import ALGORITHMS, Budget
from cec2017_vec import CEC2017 as CEC2022, FIDS

MAX_NFE = {10: 100_000, 30: 300_000}
N_RUNS = 30
GRID = np.linspace(0.0, 1.0, 51)        # convergence curve: best error at 0, 2, ..., 100 % of the budget
ERR_FLOOR = 1e-8                        # CEC convention: errors below 1e-8 count as 0
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "runs.jsonl")


def run_one(task):
    alg, fid, D, run = task
    warnings.filterwarnings("ignore")
    prob = CEC2022(fid, D)
    budget = Budget(prob, MAX_NFE[D])
    # one fixed seed per (function, dimension, run), shared by all algorithms
    rng = np.random.default_rng([fid, D, run])
    t0 = time.perf_counter()
    ALGORITHMS[alg](budget, D, prob.LB, prob.UB, rng)
    secs = time.perf_counter() - t0
    if not np.isfinite(budget.best):
        raise RuntimeError(f"non-finite best value: {alg} F{fid} D{D} run {run}")
    err = lambda v: float(v - prob.bias) if v - prob.bias >= ERR_FLOOR else 0.0
    tn, tb = np.array(budget.trace_nfe), np.array(budget.trace_best)
    pos = np.searchsorted(tn, GRID * budget.max_nfe, side="right") - 1
    curve = [err(tb[p]) if p >= 0 else None for p in pos]
    return dict(alg=alg, fid=fid, D=D, run=run, error=err(budget.best),
                nfe=budget.nfe, seconds=secs, curve=curve)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-test", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dims", type=int, nargs="+", default=[10, 30])
    args = ap.parse_args()

    if args.time_test:
        for D in (10, 30):
            for alg in ALGORITHMS:
                r = run_one((alg, 7, D, 0))
                print(f"D={D:2d} {alg:8s} F7  error={r['error']:.3e}  nfe={r['nfe']}  {r['seconds']:.1f}s", flush=True)
        return

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            for line in fh:
                r = json.loads(line)
                done.add((r["alg"], r["fid"], r["D"], r["run"]))
    tasks = [(a, f, D, r) for D in args.dims for f in FIDS for r in range(N_RUNS)
             for a in ALGORITHMS if (a, f, D, r) not in done]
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
