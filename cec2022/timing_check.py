"""
Controlled run-time measurement: one process, BLAS restricted to one thread, nothing else running.
The main experiment (run_cec.py) timed every run inside one of four concurrent worker processes with
unrestricted BLAS threading; this script checks the run-time ratios between the algorithms under strict
single-core conditions on a subset of the runs (run 0; D = 10: all twelve functions, D = 20: F1, F4, F7, F12).

    python timing_check.py      # results/timing_check.csv
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import csv
import json
import time
import warnings

import numpy as np

from algorithms import ALGORITHMS, Budget
from cec2022_vec import CEC2022

MAX_NFE = {10: 200_000, 20: 1_000_000}
HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = [(10, f) for f in range(1, 13)] + [(20, f) for f in (1, 4, 7, 12)]


def main():
    warnings.filterwarnings("ignore")
    stored = {}
    for line in open(os.path.join(HERE, "results", "runs.jsonl")):
        r = json.loads(line)
        if r["run"] == 0:
            stored[(r["alg"], r["fid"], r["D"])] = r["seconds"]
    rows = []
    for D, f in TASKS:
        for alg in ALGORITHMS:
            prob = CEC2022(f, D)
            budget = Budget(prob, MAX_NFE[D])
            rng = np.random.default_rng([f, D, 0])
            t0 = time.perf_counter()
            ALGORITHMS[alg](budget, D, prob.LB, prob.UB, rng)
            s = time.perf_counter() - t0
            rows.append(dict(D=D, fid=f, alg=alg, single_core_s=round(s, 3), main_experiment_s=round(stored[(alg, f, D)], 3)))
            print(rows[-1], flush=True)
    with open(os.path.join(HERE, "results", "timing_check.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    for D in (10, 20):
        print(f"D={D}")
        for alg in ALGORITHMS:
            a = [r for r in rows if r["D"] == D and r["alg"] == alg]
            print(f"  {alg:8s} single-core mean {np.mean([r['single_core_s'] for r in a]):7.2f} s   "
                  f"main experiment mean {np.mean([r['main_experiment_s'] for r in a]):7.2f} s")
    print("=== ALL DONE")


if __name__ == "__main__":
    main()
