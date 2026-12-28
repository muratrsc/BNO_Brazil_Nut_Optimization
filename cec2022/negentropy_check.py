"""
Direct test of Proposition 1: error of the mixture model (measured minus predicted H) against the mean marginal
negentropy J of the survivors, estimated with one-dimensional nearest-neighbour estimators (entropy_analysis3.py).
BNO, CEC 2022, D = 10, all twelve functions; records with plateau + 0.05 < H < 0.85.

    python negentropy_check.py      # results/negentropy_check.csv
"""
import csv
import os

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
g = np.load(os.path.join(HERE, "results", "entropy3_D10.npz"))
PLATEAU = {("0.00", 50): 0.0, ("0.00", 100): 0.0, ("0.20", 50): 0.2701, ("0.20", 100): 0.2377}
rows = []
for (k, B), base in PLATEAU.items():
    E, J = [], []
    for f in range(1, 13):
        H, P, Jm = (g[f"F{f}_k{k}_{x}"] for x in (f"H{B}", f"Hp{B}", "Jm"))
        m = (H > base + 0.05) & (H < 0.85)
        E.append((H - P)[m]); J.append(Jm[m])
    E, J = np.concatenate(E), np.concatenate(J)
    q = J < 0.6
    rows.append(dict(k=k, B=B, records=len(E), spearman=round(spearmanr(E, J)[0], 3), J_median=round(np.median(J), 3),
                     J_q90=round(np.quantile(J, 0.9), 2), share_J_below_0_6=round(q.mean(), 3),
                     slope_J_below_0_6=round(np.polyfit(J[q], E[q], 1)[0], 3), slope_theory_k0=round(-1 / np.log(B), 3)))
with open(os.path.join(HERE, "results", "negentropy_check.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, rows[0].keys()); w.writeheader(); w.writerows(rows)
for r in rows:
    print(r)
