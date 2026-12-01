"""
Ablation study of BNO on CEC 2022 (D = 10, 200 000 evaluations, 30 runs).
Each variant switches off one mechanism; the seeds are those of run_cec.py, so the
'BNO' row reproduces the main experiment.

    python ablation.py              # runs (results/ablation_runs.jsonl, resumable)
    python ablation.py --summary    # results/ablation_D10.csv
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

from algorithms import ALGORITHMS, Budget
from cec2022_vec import CEC2022

D = 10
MAX_NFE = 200_000
N_RUNS = 30
ERR_FLOOR = 1e-8
VARIANTS = {
    "BNO": {},
    "no fabric (isotropic)": dict(fabric=False),
    "no ratchet": dict(ratchet_steps=0),
    "no effective mass": dict(beta=0.0),
    "no segregation drift": dict(eta=0.0),
    "no convection": dict(convection=False),
    "no intruder": dict(intruder=False),
    "no renewal": dict(k=0.0),
}
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "ablation_runs.jsonl")


def run_one(task):
    var, fid, run = task
    warnings.filterwarnings("ignore")
    prob = CEC2022(fid, D)
    budget = Budget(prob, MAX_NFE)
    rng = np.random.default_rng([fid, D, run])
    t0 = time.perf_counter()
    ALGORITHMS["BNO"](budget, D, prob.LB, prob.UB, rng, **VARIANTS[var])
    e = budget.best - prob.bias
    return dict(variant=var, fid=fid, run=run, error=float(e) if e >= ERR_FLOOR else 0.0,
                seconds=time.perf_counter() - t0)


def summary():
    from scipy.stats import friedmanchisquare, rankdata, ranksums
    runs = defaultdict(list)
    with open(OUT) as fh:
        for line in fh:
            r = json.loads(line)
            runs[(r["variant"], r["fid"])].append(r["error"])
    names = list(VARIANTS)
    fids = range(1, 13)
    mean = np.array([[np.mean(runs[(v, f)]) for v in names] for f in fids])
    rows = ["function," + ",".join(f"{v} mean,{v} sign" for v in names)]
    wtl = {v: [0, 0, 0] for v in names[1:]}
    for i, f in enumerate(fids):
        cells = [f"F{f}"]
        for j, v in enumerate(names):
            sign = ""
            if j:
                a, b = np.array(runs[("BNO", f)]), np.array(runs[(v, f)])
                p = 1.0 if np.allclose(a, b) else ranksums(a, b).pvalue
                sign = "=" if p >= 0.05 else ("+" if np.median(a) < np.median(b) or
                                              (np.median(a) == np.median(b) and a.mean() < b.mean()) else "-")
                wtl[v]["+=-".index(sign)] += 1
            cells += [f"{mean[i, j]:.4e}", sign]
        rows.append(",".join(cells))
    rank = np.array([rankdata(r) for r in mean]).mean(axis=0)
    stat, p = friedmanchisquare(*mean.T)
    rows.append("avg rank," + ",".join(f"{r:.3f}," for r in rank))
    rows.append("full BNO +/=/-  vs variant,," + ",".join(f"{w}/{t}/{l}," for w, t, l in wtl.values()))
    rows.append(f"# Friedman chi2 = {stat:.4f}, p = {p:.4g}")
    with open(os.path.join(HERE, "results", f"ablation_D{D}.csv"), "w") as fh:
        fh.write("\n".join(rows) + "\n")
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
            done = {(r["variant"], r["fid"], r["run"]) for r in map(json.loads, fh)}
    tasks = [(v, f, r) for f in range(1, 13) for r in range(N_RUNS) for v in VARIANTS
             if (v, f, r) not in done]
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
