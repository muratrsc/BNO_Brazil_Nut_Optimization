"""
Component study of the two distinctive operators of BNO (CEC 2022, D = 10 and 20, 30 runs, seeds of run_cec.py).

Variants
  BNO                      full algorithm (taken from results/runs.jsonl)
  isotropic                fabric-tensor percolation replaced by an isotropic step of the same total variance
  no convection            convection cells switched off
  isotropic, no convection both switched off (2 x 2 factorial with the three rows above)
  centroid percolation     percolation samples around the surface centroid (EDA/EMNA-style) instead of each grain
  sphere convection        convection replaced by a uniformly random direction at the same distance from x_best

Interaction of the two operators: aligned rank transform (ART) two-way ANOVA per function on log10(error + 1e-8)
(Wobbrock et al. 2011), interaction term only.

    python component_study.py               # runs (results/component_runs.jsonl, resumable)
    python component_study.py --summary     # results/component_D10.csv, component_D20.csv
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

MAX_NFE = {10: 200_000, 20: 1_000_000}
N_RUNS = 30
ERR_FLOOR = 1e-8
VARIANTS = {
    "BNO": {},
    "isotropic": dict(fabric=False),
    "no convection": dict(convection=False),
    "isotropic, no convection": dict(fabric=False, convection=False),
    "centroid percolation": dict(percolation_center="centroid"),
    "sphere convection": dict(convection_mode="sphere"),
}
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "component_runs.jsonl")


def run_one(task):
    var, fid, D, run = task
    warnings.filterwarnings("ignore")
    prob = CEC2022(fid, D)
    budget = Budget(prob, MAX_NFE[D])
    rng = np.random.default_rng([fid, D, run])
    t0 = time.perf_counter()
    ALGORITHMS["BNO"](budget, D, prob.LB, prob.UB, rng, **VARIANTS[var])
    e = budget.best - prob.bias
    return dict(variant=var, fid=fid, D=D, run=run, error=float(e) if e >= ERR_FLOOR else 0.0,
                seconds=time.perf_counter() - t0)


def load():
    runs = defaultdict(list)
    for line in open(os.path.join(HERE, "results", "runs.jsonl")):
        r = json.loads(line)
        if r["alg"] == "BNO":
            runs[("BNO", r["fid"], r["D"])].append((r["run"], r["error"]))
    for line in open(os.path.join(HERE, "results", "ablation_runs.jsonl")):     # D = 10 rows already run
        r = json.loads(line)
        name = {"no fabric (isotropic)": "isotropic", "no convection": "no convection"}.get(r["variant"])
        if name:
            runs[(name, r["fid"], 10)].append((r["run"], r["error"]))
    if os.path.exists(OUT):
        for line in open(OUT):
            r = json.loads(line)
            runs[(r["variant"], r["fid"], r["D"])].append((r["run"], r["error"]))
    return {k: np.array([e for _, e in sorted(v)]) for k, v in runs.items()}


def art_interaction(cells):
    """cells[a][b]: arrays (2 x 2 design). Returns F and p of the interaction in an ART ANOVA."""
    from scipy.stats import f as fdist, rankdata
    y = {(a, b): np.log10(np.asarray(cells[a][b]) + 1e-8) for a in (0, 1) for b in (0, 1)}
    G = np.mean(np.concatenate(list(y.values())))
    A = {a: np.mean(np.concatenate([y[(a, 0)], y[(a, 1)]])) for a in (0, 1)}
    B = {b: np.mean(np.concatenate([y[(0, b)], y[(1, b)]])) for b in (0, 1)}
    al = {c: y[c] - y[c].mean() + (y[c].mean() - A[c[0]] - B[c[1]] + G) for c in y}
    keys = list(y)
    r = rankdata(np.concatenate([al[c] for c in keys]))
    n = len(y[keys[0]])
    R = {c: r[i * n:(i + 1) * n] for i, c in enumerate(keys)}
    g = r.mean()
    rA = {a: np.mean(np.concatenate([R[(a, 0)], R[(a, 1)]])) for a in (0, 1)}
    rB = {b: np.mean(np.concatenate([R[(0, b)], R[(1, b)]])) for b in (0, 1)}
    ss_ab = n * sum((R[c].mean() - rA[c[0]] - rB[c[1]] + g) ** 2 for c in keys)
    ss_e = sum(((R[c] - R[c].mean()) ** 2).sum() for c in keys)
    df_e = 4 * (n - 1)
    if ss_e == 0:
        return 0.0, 1.0
    F = ss_ab / (ss_e / df_e)
    return F, fdist.sf(F, 1, df_e)


def summary():
    from scipy.stats import friedmanchisquare, rankdata, ranksums
    runs = load()
    names = list(VARIANTS)
    for D in (10, 20):
        fids = range(1, 13)
        if not all((v, f, D) in runs and len(runs[(v, f, D)]) == N_RUNS for v in names for f in fids):
            print(f"D={D}: incomplete"); continue
        mean = np.array([[runs[(v, f, D)].mean() for v in names] for f in fids])
        rows = ["function," + ",".join(f"{v} mean,{v} sign" for v in names) + ",ART interaction F,ART interaction p"]
        wtl = {v: [0, 0, 0] for v in names[1:]}
        for i, f in enumerate(fids):
            cells = [f"F{f}"]
            for j, v in enumerate(names):
                sign = ""
                if j:
                    a, b = runs[("BNO", f, D)], runs[(v, f, D)]
                    p = 1.0 if np.allclose(a, b) else ranksums(a, b).pvalue
                    sign = "=" if p >= 0.05 else ("+" if np.median(a) < np.median(b) or
                                                  (np.median(a) == np.median(b) and a.mean() < b.mean()) else "-")
                    wtl[v]["+=-".index(sign)] += 1
                cells += [f"{mean[i, j]:.4e}", sign]
            # factor A = percolation (0 fabric, 1 isotropic), factor B = convection (0 on, 1 off)
            F, p = art_interaction([[runs[("BNO", f, D)], runs[("no convection", f, D)]],
                                    [runs[("isotropic", f, D)], runs[("isotropic, no convection", f, D)]]])
            cells += [f"{F:.3f}", f"{p:.4g}"]
            rows.append(",".join(cells))
        rank = np.array([rankdata(r) for r in mean]).mean(axis=0)
        stat, p = friedmanchisquare(*mean.T)
        rows.append("avg rank," + ",".join(f"{r:.3f}," for r in rank))
        rows.append("full BNO +/=/-  vs variant,," + ",".join(f"{w}/{t}/{l}," for w, t, l in wtl.values()))
        rows.append(f"# Friedman chi2 = {stat:.4f}, p = {p:.4g}")
        with open(os.path.join(HERE, "results", f"component_D{D}.csv"), "w") as fh:
            fh.write("\n".join(rows) + "\n")
        print("\n".join(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    if args.summary:
        summary(); return
    have = load()
    tasks = [(v, f, D, r) for D in (10, 20) for v in list(VARIANTS)[1:] for f in range(1, 13) for r in range(N_RUNS)]
    done = {(v, f, D) for (v, f, D), a in have.items() if len(a) >= N_RUNS}
    tasks = [t for t in tasks if (t[0], t[1], t[2]) not in done]
    if os.path.exists(OUT):
        got = {(r["variant"], r["fid"], r["D"], r["run"]) for r in map(json.loads, open(OUT))}
        tasks = [t for t in tasks if t not in got]
    tasks.sort(key=lambda t: t[2])          # D = 10 first
    print(f"{len(tasks)} runs", flush=True)
    t0 = time.time()
    with Pool(args.workers) as pool, open(OUT, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(run_one, tasks), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 60 == 0:
                print(f"{i}/{len(tasks)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("=== ALL DONE", flush=True)


if __name__ == "__main__":
    main()
