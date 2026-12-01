"""
Additional statistics for the manuscript, computed from the stored per-run results (no new runs).

CEC 2022 (D = 10, 20) and CEC 2017 (D = 10, 30), BNO as control:
  * Wilcoxon signed-rank test over the functions on the mean errors (pairwise algorithm comparison,
    Derrac et al. 2011; zero differences split between R+ and R-), Holm-adjusted over the six competitors,
    with the matched-pairs rank-biserial correlation r = (R+ - R-) / (R+ + R-)
  * Vargha-Delaney A12 per function, A12 = P(e_BNO < e_comp) + 0.5 P(e_BNO = e_comp) (> 0.5 favours BNO),
    with a percentile bootstrap 95% CI (runs resampled within each algorithm)
  * percentile bootstrap 95% CI of the mean error of every algorithm on every function
  * percentile bootstrap 95% CI of the Friedman average ranks (functions resampled)
Lennard-Jones (without and with local descent):
  * Clopper-Pearson 95% CI of every success rate
  * Fisher's exact test BNO vs each competitor per cluster size
  * Cochran-Mantel-Haenszel test over the cluster sizes (stratified 2x2 tables), Holm-adjusted

    python stats_extra.py
"""
from __future__ import annotations
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest, chi2, fisher_exact, rankdata, wilcoxon

ROOT = os.path.dirname(os.path.abspath(__file__))
SUITES = {"cec2022": (os.path.join(ROOT, "cec2022", "results"), (10, 20)),
          "cec2017": (os.path.join(ROOT, "cec2017", "results"), (10, 30))}
LJ = os.path.join(ROOT, "lennard_jones", "results")
ALGS = ["BNO", "PSO", "GWO", "GSA", "DE", "L-SHADE", "CMA-ES"]
B = 2000
SUCCESS_TOL = 1e-4


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    out = np.empty_like(p)
    run = 0.0
    for pos, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - pos) * p[i]))
        out[i] = run
    return out


def a12(x, y):
    """P(x < y) + 0.5 P(x = y) for minimisation (x: control)."""
    x, y = np.asarray(x)[..., :, None], np.asarray(y)[..., None, :]
    return ((x < y) + 0.5 * (x == y)).mean(axis=(-1, -2))


def magnitude(a):
    d = abs(a - 0.5)
    return "negligible" if d < 0.06 else "small" if d < 0.14 else "medium" if d < 0.21 else "large"


def cec(name, res, dims, rng):
    runs = defaultdict(dict)
    with open(os.path.join(res, "runs.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            runs[r["D"]].setdefault((r["alg"], r["fid"]), []).append((r["run"], r["error"]))
    for D in dims:
        R = {k: np.array([e for _, e in sorted(v)]) for k, v in runs[D].items()}
        fids = sorted({f for _, f in R})
        mean = np.array([[R[(a, f)].mean() for a in ALGS] for f in fids])

        # bootstrap CI of mean errors
        with open(os.path.join(res, f"bootmean_D{D}.csv"), "w") as fh:
            fh.write("function,algorithm,mean,ci_low,ci_high\n")
            for f in fids:
                for a in ALGS:
                    x = R[(a, f)]
                    bm = x[rng.integers(0, len(x), (B, len(x)))].mean(axis=1)
                    lo, hi = np.percentile(bm, [2.5, 97.5])
                    fh.write(f"F{f},{a},{x.mean():.6e},{lo:.6e},{hi:.6e}\n")

        # A12 with bootstrap CI
        A = {}
        with open(os.path.join(res, f"a12_D{D}.csv"), "w") as fh:
            fh.write("function,competitor,A12,ci_low,ci_high,magnitude\n")
            for f in fids:
                x = R[("BNO", f)]
                for a in ALGS[1:]:
                    y = R[(a, f)]
                    v = float(a12(x, y))
                    bx = x[rng.integers(0, len(x), (B, len(x)))]
                    by = y[rng.integers(0, len(y), (B, len(y)))]
                    lo, hi = np.percentile(a12(bx, by), [2.5, 97.5])
                    A[(f, a)] = (v, lo, hi)
                    fh.write(f"F{f},{a},{v:.4f},{lo:.4f},{hi:.4f},{magnitude(v)}\n")

        # bootstrap CI of Friedman average ranks (functions resampled)
        ranks = np.array([rankdata(r) for r in mean])
        idx = rng.integers(0, len(fids), (B, len(fids)))
        br = ranks[idx].mean(axis=1)
        lo, hi = np.percentile(br, [2.5, 97.5], axis=0)

        # Wilcoxon signed-rank over functions on mean errors
        rows = []
        for j, a in enumerate(ALGS[1:], 1):
            d = mean[:, j] - mean[:, 0]               # > 0: BNO better
            nz = d[d != 0]
            rk = rankdata(np.abs(d))
            rplus = rk[d > 0].sum() + 0.5 * rk[d == 0].sum()
            rminus = rk[d < 0].sum() + 0.5 * rk[d == 0].sum()
            p = wilcoxon(mean[:, 0], mean[:, j], zero_method="zsplit").pvalue if len(nz) else 1.0
            av = np.array([A[(f, a)][0] for f in fids])
            rows.append(dict(a=a, rplus=rplus, rminus=rminus, p=p, r=(rplus - rminus) / (rplus + rminus),
                             a12_mean=av.mean(), large_plus=int((av >= 0.71).sum()), large_minus=int((av <= 0.29).sum())))
        ph = holm([r["p"] for r in rows])
        with open(os.path.join(res, f"pairwise_D{D}.csv"), "w") as fh:
            fh.write("algorithm,avg_rank,rank_ci_low,rank_ci_high,R_plus,R_minus,p_signed_rank,p_signed_rank_holm,"
                     "rank_biserial,A12_mean,A12_large_for_BNO,A12_large_for_competitor\n")
            fh.write(f"BNO,{ranks[:, 0].mean():.3f},{lo[0]:.3f},{hi[0]:.3f},,,,,,,,\n")
            for j, (r, q) in enumerate(zip(rows, ph), 1):
                fh.write(f"{r['a']},{ranks[:, j].mean():.3f},{lo[j]:.3f},{hi[j]:.3f},{r['rplus']:.1f},{r['rminus']:.1f},"
                         f"{r['p']:.4g},{q:.4g},{r['r']:.3f},{r['a12_mean']:.3f},{r['large_plus']},{r['large_minus']}\n")
        print(f"\n== {name} D={D}")
        print(open(os.path.join(res, f"pairwise_D{D}.csv")).read())


def cmh(tables):
    """Cochran-Mantel-Haenszel test (continuity corrected) and MH common odds ratio for 2x2 strata."""
    sa = se = sv = num = den = 0.0
    for (a, b), (c, d) in tables:
        n = a + b + c + d
        if n < 2:
            continue
        sa += a; se += (a + b) * (a + c) / n
        sv += (a + b) * (c + d) * (a + c) * (b + d) / (n * n * (n - 1))
        num += a * d / n; den += b * c / n
    if sv == 0:
        return np.nan, 1.0, np.nan
    stat = (abs(sa - se) - 0.5) ** 2 / sv
    return stat, chi2.sf(stat, 1), (num / den if den > 0 else np.inf)


def lj(fname, tag):
    succ = defaultdict(lambda: [0, 0])
    with open(os.path.join(LJ, fname)) as fh:
        for line in fh:
            r = json.loads(line)
            s = succ[(r["alg"], r["n"])]
            s[0] += r["gap"] < SUCCESS_TOL; s[1] += 1
    algs = list(dict.fromkeys(a for a, _ in succ))
    algs = ["BNO"] + [a for a in algs if a != "BNO"]
    sizes = sorted({n for _, n in succ})
    with open(os.path.join(LJ, f"{tag}_success_stats.csv"), "w") as fh:
        fh.write("n,algorithm,successes,runs,rate,cp_low,cp_high,fisher_p_vs_BNO\n")
        for n in sizes:
            k0, n0 = succ[("BNO", n)]
            for a in algs:
                k, m = succ[(a, n)]
                ci = binomtest(k, m).proportion_ci(0.95, method="exact")
                p = "" if a == "BNO" else f"{fisher_exact([[k0, n0 - k0], [k, m - k]]).pvalue:.4g}"
                fh.write(f"{n},{a},{k},{m},{k / m:.4f},{ci.low:.4f},{ci.high:.4f},{p}\n")
    rows = []
    for a in algs[1:]:
        tabs = [((succ[("BNO", n)][0], succ[("BNO", n)][1] - succ[("BNO", n)][0]),
                 (succ[(a, n)][0], succ[(a, n)][1] - succ[(a, n)][0])) for n in sizes]
        st, p, orr = cmh(tabs)
        tot = sum(succ[(a, n)][0] for n in sizes)
        rows.append((a, tot, st, p, orr))
    ph = holm([r[3] for r in rows])
    with open(os.path.join(LJ, f"{tag}_cmh.csv"), "w") as fh:
        tb = sum(succ[("BNO", n)][0] for n in sizes)
        fh.write(f"# BNO total successes {tb} of {30 * len(sizes)}\n")
        fh.write("competitor,total_successes,cmh_chi2,p,p_holm,mh_odds_ratio_BNO_vs_comp\n")
        for (a, tot, st, p, orr), q in zip(rows, ph):
            fh.write(f"{a},{tot},{st:.4f},{p:.4g},{q:.4g},{orr:.4g}\n")
    print(f"\n== LJ {tag}")
    print(open(os.path.join(LJ, f"{tag}_cmh.csv")).read())


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    for name, (res, dims) in SUITES.items():
        cec(name, res, dims, rng)
    lj("lj_runs.jsonl", "lj")
    lj("lj_hybrid_runs.jsonl", "lj_hybrid")
