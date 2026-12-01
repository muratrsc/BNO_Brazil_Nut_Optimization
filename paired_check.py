"""Robustness check for the per-function tests: the runs of all algorithms share the seed of (function, D, run),
so run i of BNO and run i of a competitor can be treated as a pair. Compares the paired Wilcoxon signed-rank test
with the unpaired rank-sum test and measures the dependence induced by the common seed (Spearman correlation of the
errors of run i of the two algorithms)."""
import json, os
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu, spearmanr
ROOT = os.path.dirname(os.path.abspath(__file__))
ALGS = ["PSO", "GWO", "GSA", "DE", "L-SHADE", "CMA-ES"]
out = open(os.path.join(ROOT, "paired_check.csv"), "w")
out.write("suite,D,algorithm,ranksum_W,ranksum_T,ranksum_L,signed_W,signed_T,signed_L,agree,median_spearman,frac_spearman_sig\n")
for suite, dims in (("cec2022", (10, 20)), ("cec2017", (10, 30))):
    runs = defaultdict(dict)
    for line in open(os.path.join(ROOT, suite, "results", "runs.jsonl")):
        r = json.loads(line)
        runs[r["D"]][(r["alg"], r["fid"], r["run"])] = r["error"]
    for D in dims:
        R = runs[D]
        fids = sorted({f for (_, f, _) in R})
        for a in ALGS:
            rs = [0, 0, 0]; sr = [0, 0, 0]; agree = 0; rho = []; rsig = 0
            for f in fids:
                x = np.array([R[("BNO", f, i)] for i in range(30)]); y = np.array([R[(a, f, i)] for i in range(30)])
                x = np.where(x < 1e-8, 0, x); y = np.where(y < 1e-8, 0, y)
                def sign(p, better):
                    return 1 if p >= 0.05 else (0 if better else 2)
                if np.all(x == y):
                    s1 = s2 = 1
                else:
                    p1 = mannwhitneyu(x, y, alternative="two-sided").pvalue
                    s1 = sign(p1, np.median(x) < np.median(y) if np.median(x) != np.median(y) else x.mean() < y.mean())
                    d = x - y
                    p2 = 1.0 if np.all(d == 0) else wilcoxon(x, y, zero_method="zsplit").pvalue
                    s2 = sign(p2, np.median(d) < 0 if np.median(d) != 0 else d.mean() < 0)
                    if np.std(x) > 0 and np.std(y) > 0:
                        c = spearmanr(x, y); rho.append(c.correlation); rsig += c.pvalue < 0.05
                rs[s1] += 1; sr[s2] += 1; agree += s1 == s2
            out.write(f"{suite},{D},{a},{rs[0]},{rs[1]},{rs[2]},{sr[0]},{sr[1]},{sr[2]},{agree}/{len(fids)},"
                      f"{np.nanmedian(rho):.3f},{rsig}/{len(rho)}\n")
out.close()
print(open(os.path.join(ROOT, "paired_check.csv")).read())
