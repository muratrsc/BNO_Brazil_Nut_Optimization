"""
How reliable is the rule "residual H - H_pred below a threshold: the survivors are clustered or heavy-tailed" (Section 6)?

  1. False alarms: Gaussian survivors (independent coordinates, D = 10, N = 120, E = 0 or 24, B = 50) with spreads between
     0.5 and 10 bins; share of populations with a residual below -0.02, -0.03, -0.05.
  2. Records of the generality test (entropy_generality.py; BNO, DE, PSO, GA; CEC 2022; active regime): share of the records
     below the threshold whose survivors are heavy-tailed (median excess kurtosis > 1) or split into 2 to N/4 clusters
     (single linkage, 1 % of the domain diagonal), against the same share in all other active records.

    python residual_rule.py            # results/residual_rule.csv
"""
import csv
import os

import numpy as np

import entropy_generality as G
from entropy_analysis3 import hist_entropies, predict

HERE = os.path.dirname(os.path.abspath(__file__))
TH = (-0.02, -0.03, -0.05)
rng = np.random.default_rng(29)
rows = []
for E in (0, 24):
    e = []
    for _ in range(4000):
        s = 10 ** rng.uniform(np.log10(0.5), 1) / 50
        X = np.clip(rng.uniform(0.2, 0.8, 10) + s * rng.standard_normal((120, 10)), 0, 1 - 1e-12)
        if E:
            X[-E:] = rng.uniform(0, 1, (E, 10))
        e.append(hist_entropies(X, 50)[0] - predict(X[:120 - E].std(axis=0), E, 50))
    e = np.array(e)
    for t in TH:
        rows.append(dict(part="gaussian", algorithm="", k=E / 120, threshold=t, records=len(e), share_below=np.mean(e < t), sd=e.std()))
c = {key: i for i, key in enumerate(G.KEYS, 1)}
pool = {}
for alg in G.ALGS:
    for k in G.KS:
        R = np.vstack([np.load(os.path.join(G.TMP, f"{alg}_F{f}_k{k:.2f}_r{r}.npz"))["rec"] for f in G.FIDS for r in range(G.N_RUNS)])
        pool[alg, k] = R[R[:, c["Hp50"]] > (0.35 if k > 0 else 0.15)]
sets = {**{(a, k): R for (a, k), R in pool.items()}, ("all", "both"): np.vstack(list(pool.values()))}
for (a, k), R in sets.items():
    e = R[:, c["H50"]] - R[:, c["Hp50"]]
    heavy, split = R[:, c["kurt"]] > 1, (R[:, c["ncl"]] >= 2) & (R[:, c["ncl"]] <= 30)
    for t in TH:
        b = e < t
        rows.append(dict(part="records", algorithm=a, k=k, threshold=t, records=len(e), share_below=b.mean(), sd=np.nan,
                         heavy=heavy[b].mean() if b.any() else np.nan, split=split[b].mean() if b.any() else np.nan,
                         either=(heavy | split)[b].mean() if b.any() else np.nan, either_rest=(heavy | split)[~b].mean(),
                         either_above_m001=(heavy | split)[np.abs(e) < 0.01].mean(), detected=b[heavy | split].mean()))
with open(os.path.join(HERE, "results", "residual_rule.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[-1])); w.writeheader()
    for r in rows:
        w.writerow({a: (f"{b:.4g}" if isinstance(b, float) else b) for a, b in r.items()})
        print(" ".join(f"{a}={b:.3g}" if isinstance(b, float) else f"{a}={b}" for a, b in r.items()))
