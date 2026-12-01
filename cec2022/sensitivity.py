"""
One-at-a-time parameter sensitivity of BNO on CEC 2022 (official functions, 30 runs).
Every setting changes one parameter of the default (BNO_PARAMS, R = 3, s = 0.2) and keeps the
seeds of run_cec.py, so the default setting is the main experiment (results/runs.jsonl).

    python sensitivity.py              # runs (results/sensitivity_runs.jsonl, resumable)
    python sensitivity.py --summary    # results/sensitivity_D10.csv, sensitivity_D20.csv
"""
from __future__ import annotations
import argparse
import json
import os
import time
import warnings
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from algorithms import ALGORITHMS, Budget, BNO_PARAMS
from cec2022_vec import CEC2022

MAX_NFE = {10: 200_000, 20: 1_000_000}
N_RUNS = 30
ERR_FLOOR = 1e-8
# parameter -> (keyword, default, tested values); D = 20 only for the population size
GRID = {
    "N": ("N", 120, [30, 60, 120, 240, 480]),
    "eta": ("eta", 0.25, [0.0, 0.1, 0.25, 0.5, 1.0]),
    "beta": ("beta", 2.0, [0.0, 1.0, 2.0, 4.0, 8.0]),
    "k": ("k", 0.20, [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]),
    "s": ("surface", 0.2, [0.1, 0.2, 0.3, 0.5]),
    "R": ("ratchet_steps", 3, [0, 1, 3, 6]),
    "alpha": ("alpha", 0.60, [0.3, 0.6, 1.2]),
    "gamma": ("gamma", 3.0, [1.0, 3.0, 6.0]),
}
DIMS = {p: (10, 20) if p == "N" else (10,) for p in GRID}
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "sensitivity_runs.jsonl")
MAIN = os.path.join(HERE, "results", "runs.jsonl")


def run_one(task):
    par, val, D, fid, run = task
    warnings.filterwarnings("ignore")
    prob = CEC2022(fid, D)
    budget = Budget(prob, MAX_NFE[D])
    rng = np.random.default_rng([fid, D, run])
    t0 = time.perf_counter()
    ALGORITHMS["BNO"](budget, D, prob.LB, prob.UB, rng, **{GRID[par][0]: val})
    e = budget.best - prob.bias
    return dict(par=par, val=val, D=D, fid=fid, run=run, error=float(e) if e >= ERR_FLOOR else 0.0,
                seconds=time.perf_counter() - t0)


def load():
    runs = defaultdict(list)
    with open(MAIN) as fh:                      # default setting = main experiment
        for r in map(json.loads, fh):
            if r["alg"] == "BNO":
                for par, (_, dflt, _) in GRID.items():
                    runs[(par, dflt, r["D"], r["fid"])].append((r["run"], r["error"]))
    if os.path.exists(OUT):
        with open(OUT) as fh:
            for r in map(json.loads, fh):
                runs[(r["par"], r["val"], r["D"], r["fid"])].append((r["run"], r["error"]))
    return {k: np.array([e for _, e in sorted(v)]) for k, v in runs.items()}


def summary():
    from scipy.stats import friedmanchisquare, rankdata, ranksums
    runs = load()
    for D in (10, 20):
        rows = ["parameter,value,default," + ",".join(f"F{f}" for f in range(1, 13)) +
                ",better,equal,worse,avg rank in group,Friedman p"]
        for par, (_, dflt, vals) in GRID.items():
            if D not in DIMS[par]:
                continue
            mean = np.array([[runs[(par, v, D, f)].mean() for v in vals] for f in range(1, 13)])
            rank = np.array([rankdata(r) for r in mean]).mean(axis=0)
            p = friedmanchisquare(*mean.T).pvalue if len(vals) > 2 else np.nan
            for j, v in enumerate(vals):
                bet = eq = wor = 0
                for f in range(1, 13):
                    a, b = runs[(par, dflt, D, f)], runs[(par, v, D, f)]
                    if v == dflt or np.allclose(a, b):
                        eq += 1; continue
                    pv = ranksums(a, b).pvalue
                    if pv >= 0.05:
                        eq += 1
                    elif np.median(b) < np.median(a) or (np.median(b) == np.median(a) and b.mean() < a.mean()):
                        bet += 1
                    else:
                        wor += 1
                rows.append(f"{par},{v},{int(v == dflt)}," + ",".join(f"{m:.4e}" for m in mean[:, j]) +
                            f",{bet},{eq},{wor},{rank[j]:.3f},{p:.4g}")
        path = os.path.join(HERE, "results", f"sensitivity_D{D}.csv")
        open(path, "w").write("\n".join(rows) + "\n")
        print("\n".join(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.summary:
        return summary()
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as fh:
            done = {(r["par"], r["val"], r["D"], r["fid"], r["run"]) for r in map(json.loads, fh)}
    tasks = [(par, v, D, f, r) for D in (10, 20) for par, (_, dflt, vals) in GRID.items() if D in DIMS[par]
             for v in vals if v != dflt for f in range(1, 13) for r in range(N_RUNS)
             if (par, v, D, f, r) not in done]
    # expensive tasks first so that the pool ends evenly
    tasks.sort(key=lambda t: -(MAX_NFE[t[2]] * (t[1] if t[0] == "N" else 120)))
    print(f"{len(done)} done, {len(tasks)} to go", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(OUT, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            if i % 200 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)} {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
