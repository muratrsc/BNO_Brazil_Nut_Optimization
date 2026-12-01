"""Multiplicity of the per-function tests (BNO vs each competitor, Wilcoxon rank-sum).

For every suite and dimension the per-function comparisons of a results table form one family
(functions x 6 competitors: 72 for CEC 2022, 174 for CEC 2017). The verdicts are counted
  - uncorrected (alpha = 0.05, as in the tables),
  - with Holm's step-down correction over the whole family (family-wise error rate),
  - with the Benjamini-Hochberg procedure over the whole family (false discovery rate),
and compared with the effect sizes (Vargha-Delaney A12, large effect |A12 - 0.5| >= 0.21).

    python multiplicity.py      # multiplicity.csv
"""
import csv
import os

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
ALGS = ["PSO", "GWO", "GSA", "DE", "L-SHADE", "CMA-ES"]


def holm(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj


def bh(p):
    p = np.asarray(p); m = len(p); o = np.argsort(p)[::-1]
    adj = np.empty(m); run = 1.0
    for i, j in enumerate(o):
        run = min(run, p[j] * m / (m - i)); adj[j] = run
    return adj


rows = []
for suite, dims in (("cec2022", (10, 20)), ("cec2017", (10, 30))):
    res = os.path.join(ROOT, suite, "results")
    for D in dims:
        W = list(csv.DictReader(open(os.path.join(res, f"wilcoxon_D{D}.csv"))))
        A = {(r["function"], r["competitor"]): r for r in csv.DictReader(open(os.path.join(res, f"a12_D{D}.csv")))}
        p = np.array([float(r["p_value"]) for r in W])
        ph, pb = holm(p), bh(p)
        for a in ALGS:
            idx = [i for i, r in enumerate(W) if r["competitor"] == a]
            def count(padj):
                c = [0, 0, 0]
                for i in idx:
                    s = W[i]["sign"]
                    c["+=-".index(s if padj[i] < 0.05 or s == "=" else "=")] += 1
                return c
            unc = [sum(W[i]["sign"] == s for i in idx) for s in "+=-"]
            large_fav = sum(A[(W[i]["function"], a)]["magnitude"] == "large" and float(A[(W[i]["function"], a)]["A12"]) > 0.5 for i in idx)
            large_unf = sum(A[(W[i]["function"], a)]["magnitude"] == "large" and float(A[(W[i]["function"], a)]["A12"]) < 0.5 for i in idx)
            # signed verdicts that are significant but with a negligible or small effect
            weak = sum(W[i]["sign"] != "=" and A[(W[i]["function"], a)]["magnitude"] in ("negligible", "small") for i in idx)
            rows.append(dict(suite=suite, D=D, algorithm=a, family=len(p),
                             uncorrected="/".join(map(str, unc)), holm="/".join(map(str, count(ph))),
                             bh="/".join(map(str, count(pb))), large_favouring_BNO=large_fav,
                             large_favouring_competitor=large_unf, significant_small_effect=weak))
        print(f"{suite} D={D}: family {len(p)}, significant uncorrected {np.sum(p < 0.05)}, "
              f"Holm {np.sum(ph < 0.05)}, BH {np.sum(pb < 0.05)}")
with open(os.path.join(ROOT, "multiplicity.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
print(open(os.path.join(ROOT, "multiplicity.csv")).read())
