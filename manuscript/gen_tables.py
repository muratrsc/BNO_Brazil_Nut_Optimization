"""Writes the result tables of the manuscript (markup blocks gen_*.txt) from the experiment outputs."""
import csv, json, os
from collections import defaultdict
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
CEC = os.path.join(ROOT, "cec2022", "results"); LJ = os.path.join(ROOT, "lennard_jones", "results")
ALGS = ["BNO", "PSO", "GWO", "GSA", "DE", "L-SHADE", "CMA-ES"]

def e(v):
    v = float(v)
    if v == 0: return "0"
    return f"{v:.2e}".replace("e+0", "E+0").replace("e-0", "E−0").replace("e+", "E+").replace("e-", "E−")

def cec(D, num):
    rows = list(csv.DictReader(open(os.path.join(CEC, f"table_D{D}.csv"))))
    sg = {(r["function"], r["competitor"]): r["sign"] for r in csv.DictReader(open(os.path.join(CEC, f"wilcoxon_D{D}.csv")))}
    fr = [l for l in open(os.path.join(CEC, f"friedman_D{D}.csv")) if not l.startswith("#")]
    fr = {r["algorithm"]: r for r in csv.DictReader(fr)}
    out = [f"TABLE wide: **Table {num}.** Mean error (standard deviation) over 30 runs on CEC 2022, $D = {D}$ "
           f"({'200 000' if D == 10 else '1 000 000'} evaluations). +/=/− : BNO significantly better / not different / worse "
           "(Wilcoxon rank-sum, $\\alpha = 0.05$). Best mean in bold.",
           "F | " + " | ".join(ALGS)]
    for r in rows:
        means = [float(r[f"{a} mean"]) for a in ALGS]; best = min(means)
        cells = []
        for a, m in zip(ALGS, means):
            mean_txt = f"**{e(m)}**" if np.isclose(m, best) else e(m)
            if a != "BNO": mean_txt += " " + sg[(r["function"], a)].replace("-", "−")
            txt = f"{mean_txt} // ({e(r[f'{a} std'])})"
            cells.append(txt)
        out.append(r["function"] + " | " + " | ".join(cells))
    out.append("+/=/− | — | " + " | ".join(f"{fr[a]['wins']}/{fr[a]['ties']}/{fr[a]['losses']}" for a in ALGS[1:]))
    out.append("Avg. rank | " + " | ".join(f"{float(fr[a]['average_rank']):.2f}" for a in ALGS))
    return "\n".join(out) + "\n"

def friedman(num):
    out = [f"TABLE narrow: **Table {num}.** Friedman average ranks and Holm-adjusted post hoc $p$-values against BNO "
           "(control) on CEC 2022.", "Algorithm | Rank (D = 10) | Holm $p$ (D = 10) | Rank (D = 20) | Holm $p$ (D = 20)"]
    F = {}
    for D in (10, 20):
        lines = open(os.path.join(CEC, f"friedman_D{D}.csv")).read().splitlines()
        F[D] = ({r["algorithm"]: r for r in csv.DictReader(lines[1:])}, lines[0])
    for a in ALGS:
        c = []
        for D in (10, 20):
            r = F[D][0][a]; p = r["p_holm"]
            c += [f"{float(r['average_rank']):.2f}", "—" if not p else (f"**{float(p):.3g}**" if float(p) < 0.05 else f"{float(p):.3g}")]
        out.append(a + " | " + " | ".join(c))
    out.append("")
    out.append("NOTE: " + F[10][1].strip("# ").replace("chi2", r"$\chi^2_F$") + " (D = 10); " + F[20][1].strip("# ").replace("chi2", r"$\chi^2_F$") + " (D = 20). Bold: significant at 0.05.")
    return "\n".join(out) + "\n"

def runtime(num):
    s = defaultdict(list)
    for l in open(os.path.join(CEC, "runs.jsonl")):
        r = json.loads(l); s[(r["alg"], r["D"])].append(r["seconds"])
    out = [f"TABLE narrow: **Table {num}.** Mean wall-clock time per run (s) on CEC 2022, all 360 runs per algorithm and dimension, measured inside each run's process while four runs were executed concurrently on a four-core Intel Core i5-7500 (Python 3.13, NumPy; Section 3.3). Last rows: control measurement in a single process with single-threaded linear algebra (run 0; $D=10$: all functions, $D=20$: F1, F4, F7, F12) and ratio to BNO.",
           "Measurement | D | " + " | ".join(ALGS)]
    for D in (10, 20):
        out.append(f"Main experiment | {D} | " + " | ".join(f"{np.mean(s[(a, D)]):.1f}" for a in ALGS))
    tc = list(csv.DictReader(open(os.path.join(CEC, "timing_check.csv"))))
    for D in ("10", "20"):
        m = {a: np.mean([float(r["single_core_s"]) for r in tc if r["D"] == D and r["alg"] == a]) for a in ALGS}
        out.append(f"Single core | {D} | " + " | ".join(f"{m[a]:.1f}" for a in ALGS))
        out.append(f"Ratio to BNO | {D} | " + " | ".join(f"{m[a] / m['BNO']:.1f}" for a in ALGS))
    return "\n".join(out) + "\n"

def lj_raw(num):
    rows = list(csv.DictReader(open(os.path.join(LJ, "lj_summary.csv"))))
    a7 = ["BNO", "PSO", "DE", "L-SHADE", "CMA-ES", "GWO", "GSA"]
    out = [f"TABLE wide: **Table {num}.** Lennard-Jones clusters without local search: mean energy over 30 runs and "
           r"number of runs reaching $E^{*}$ ($|E-E^{*}|<10^{-4}$); budget $10^4 \cdot 3N$ evaluations. $E^{*}$: putative global "
           "minimum energy (reference value of the Cambridge Cluster Database).",
           "N | $E^{*}$ | " + " | ".join(a7)]
    for r in rows:
        out.append(f"{r['n']} | {float(r['E_star']):.6f} | " + " | ".join(f"{float(r[a+' mean']):.3f} // ({r[a+' success'].split('/')[0]})" for a in a7))
    return "\n".join(out) + "\n"

def lj_hyb(num):
    rows = list(csv.DictReader(open(os.path.join(LJ, "lj_hybrid_summary.csv"))))
    a8 = ["BNO", "PSO", "DE", "L-SHADE", "CMA-ES", "GWO", "GSA", "BH"]
    out = [f"TABLE wide: **Table {num}.** Lennard-Jones clusters with L-BFGS-B descent: successful runs out of 30 and, "
           "below, the median number of energy-plus-gradient calls of the successful runs (best energy when no run succeeds).",
           "N | " + " | ".join(a8)]
    tot = defaultdict(int)
    for r in rows:
        cells = []
        for a in a8:
            sc = int(r[a + " success"].split("/")[0]); tot[a] += sc
            cells.append(f"{sc} // ({float(r[a+' median hit nfe'])/1000:.1f}k)" if sc else f"0 // ({float(r[a+' best']):.2f})")
        out.append(f"{r['n']} | " + " | ".join(cells))
    out.append("Total | " + " | ".join(str(tot[a]) for a in a8))
    return "\n".join(out) + "\n"

open(os.path.join(HERE, "gen_cec10.txt"), "w", encoding="utf-8").write(cec(10, 5))
open(os.path.join(HERE, "gen_cec20.txt"), "w", encoding="utf-8").write(cec(20, 6))
open(os.path.join(HERE, "gen_runtime.txt"), "w", encoding="utf-8").write(runtime(8))
open(os.path.join(HERE, "gen_ljraw.txt"), "w", encoding="utf-8").write(lj_raw(14))

def ablation(num):
    lines = open(os.path.join(CEC, "ablation_D10.csv"), encoding="utf-8").read().splitlines()
    hdr = lines[0].split(",")
    names = [hdr[i][:-5] for i in range(1, len(hdr), 2)]
    short = {"BNO": "Full BNO", "no fabric (isotropic)": "Isotropic", "no ratchet": "No ratchet",
             "no effective mass": r"No mass ($\beta=0$)", "no segregation drift": r"No drift ($\eta=0$)","no convection": "No convection", "no intruder": "No intruder",
             "no renewal": "No renewal ($k=0$)"}
    out = [f"TABLE wide: **Table {num}.** Ablation study on CEC 2022, $D=10$: mean error over 30 runs when one mechanism is "
           "switched off. +/=/− : full BNO significantly better / not different / worse than the variant (Wilcoxon rank-sum, "
           r"$\alpha=0.05$).", "F | " + " | ".join(short[n] for n in names)]
    for l in lines[1:13]:
        c = l.split(",")
        cells = []
        for j in range(len(names)):
            m, sg = c[1 + 2 * j], c[2 + 2 * j]
            cells.append(e(m) + ("" if j == 0 else " " + sg.replace("-", "−")))
        out.append(c[0] + " | " + " | ".join(cells))
    rank = [x for x in lines[13].split(",")[1:] if x]
    wtl = [x for x in lines[14].split(",")[2:] if x]
    out.append("+/=/− | — | " + " | ".join(wtl))
    out.append("Avg. rank | " + " | ".join(f"{float(r):.2f}" for r in rank))
    out.append("")
    out.append("NOTE: " + lines[15].strip("# ").replace("chi2", r"$\chi^2_F$") + ".")
    return "\n".join(out) + "\n"

open(os.path.join(HERE, "gen_ablation.txt"), "w", encoding="utf-8").write(ablation(12))


def entropy_k():
    import numpy as np
    d = np.load(os.path.join(CEC, "entropy2_D10.npz"))
    g = d["grid"]; m = (g >= 0.5) & (g <= 0.95)
    rows = list(csv.DictReader(open(os.path.join(CEC, "entropy_k_D10.csv"))))
    def cell(key):
        pl = d[key][:, m].mean(axis=1)
        q1, med, q3 = np.percentile(pl, [25, 50, 75])
        return f"{med:.4f}" + (f" // ({q1:.3f}–{q3:.3f})" if q3 - q1 > 1e-3 else "")
    out = [r"$k$ | $E$ | $H_{\sup}$ | $\mathbb{E}[H]$ // Eq. (21) | $H$, F1 | $H$, F12 | $H_{\mathrm{joint}}$ // Eq. (22) | $H_{\mathrm{joint}}$, F1 | $H_{\mathrm{joint}}$, F12 | F12 runs"]
    for r in rows:
        k = float(r["k"]); t = f"F{{}}_k{k:.2f}_"
        out.append(f"{k:.2f} | {r['E']} | {float(r['sup_H']):.4f} | {float(r['E[H]']):.4f} | {cell(t.format(1)+'H')} | "
                   f"{cell(t.format(12)+'H')} | {float(r['Hjoint model']):.4f} | {cell(t.format(1)+'Hjoint')} | "
                   f"{cell(t.format(12)+'Hjoint')} | {r['F12 runs within 0.01']}/30")
    return "\n".join(out) + "\n"

def segregation(num):
    import numpy as np
    d = np.load(os.path.join(CEC, "entropy2_D10.npz"))
    g = d["grid"]; pl = (g >= 0.5) & (g <= 0.95); act = (g >= 0.05) & (g <= 0.25)
    kinds = {1: "basic", 6: "hybrid", 9: "composition"}
    out = [rf"TABLE wide: **Table {num}.** Collapse, granular temperature and segregation of BNO on CEC 2022, $D=10$, $k=0.2$ (medians over 30 runs). $t_c$: first point of the budget at which the median joint entropy is within 0.01 of Equation (22) (— : no collapse); $H$, $H_{{\mathrm{{joint}}}}$: plateau (mean over 50–95% of the budget); $T_g(t)/T_g(0)$: granular temperature relative to its initial value at 25% and 50% of the budget ($V_t/V_0=0.42$ and 0.125); $S_{{\mathrm{{surv}}}}$, $S_{{\mathrm{{all}}}}$: segregation index, Equation (26), of the surviving grains and of all grains, mean over 5–25% of the budget (interquartile range of $S_{{\mathrm{{surv}}}}$ in brackets).",
           r"F | $t_c$ (%) | $H$ | $H_{\mathrm{joint}}$ | $T_g/T_g(0)$, 25% | $T_g/T_g(0)$, 50% | $S_{\mathrm{surv}}$ | $S_{\mathrm{all}}$"]
    for f in range(1, 13):
        t = f"F{f}_k0.20_"
        H = np.median(d[t + "H"][:, pl].mean(1)); Hj = np.median(d[t + "Hjoint"][:, pl].mean(1))
        idx = np.where(np.median(d[t + "Hjoint"], 0) <= 0.2373 + 0.01)[0]
        tc = f"{g[idx[0]] * 100:.0f}" if len(idx) else "—"
        r = d[t + "temp"] / d[t + "temp"][:, :1]
        Ss = d[t + "S_surv"][:, act].mean(1); Sa = d[t + "S_all"][:, act].mean(1)
        q1, q3 = np.percentile(Ss, [25, 75])
        out.append(f"F{f} | {tc} | {H:.3f} | {Hj:.3f} | {e(np.median(r[:, 25]))} | {e(np.median(r[:, 50]))} | "
                   f"{np.median(Ss):.2f} ({q1:.2f}, {q3:.2f}) | {np.median(Sa):.2f}".replace("-", "−"))
    return "\n".join(out) + "\n"

open(os.path.join(HERE, "gen_segregation.txt"), "w", encoding="utf-8").write(segregation(11))
open(os.path.join(HERE, "gen_entropy_k.txt"), "w", encoding="utf-8").write(entropy_k())


def sensitivity(num):
    sym = {"N": "$N$", "eta": r"$\eta$", "beta": r"$\beta$", "k": "$k$", "s": "$s$", "R": "$R$",
           "alpha": r"$\alpha$", "gamma": r"$\gamma$"}
    out = [f"TABLE narrow: **Table {num}.** One-at-a-time parameter sensitivity of BNO on CEC 2022 (30 runs per setting, "
           r"same seeds as the main experiment; all other parameters at their defaults, Table 3). +/=/− : the default "
           r"significantly better / not different / worse than the setting on the twelve functions (Wilcoxon rank-sum, "
           r"$\alpha=0.05$); rank: average rank of the setting among the values of its parameter (by mean error); "
           r"$p$: Friedman test over the values of the parameter. Defaults in bold.",
           "Parameter | $D$ | Value | +/=/− | Rank | Friedman $p$"]
    for D in (10, 20):
        rows = list(csv.DictReader(open(os.path.join(CEC, f"sensitivity_D{D}.csv"))))
        prev = None
        for r in rows:
            v = float(r["value"]); vt = f"{v:g}"
            if r["default"] == "1":
                vt = f"**{vt}**"; wtl = "—"
            else:
                wtl = f"{r['worse']}/{r['equal']}/{r['better']}"
            first = r["parameter"] != prev; prev = r["parameter"]
            p = float(r["Friedman p"])
            pt = (f"**{p:.3g}**" if p < 0.05 else f"{p:.3g}") if first else ""
            out.append(f"{sym[r['parameter']] if first else ''} | {D if first else ''} | {vt} | {wtl} | "
                       f"{float(r['avg rank in group']):.2f} | {pt}")
    out.append("")
    out.append(r"NOTE: $\eta=0$ and $k=0$ are the corresponding ablation variants of Table 12. $\alpha$ and $\gamma$ "
               "enter only the intruder step (Section 2.8).")
    return "\n".join(out) + "\n"

open(os.path.join(HERE, "gen_sensitivity.txt"), "w", encoding="utf-8").write(sensitivity(13))


C17 = os.path.join(ROOT, "cec2017", "results")

def _fr(res, D):
    lines = open(os.path.join(res, f"friedman_D{D}.csv")).read().splitlines()
    return {r["algorithm"]: r for r in csv.DictReader(lines[1:])}, lines[0]

def cec17_summary(num):
    out = [f"TABLE wide: **Table {num}.** Independent validation on CEC 2017 (29 functions, F1 and F3–F30; budget $10^4 D$ "
           "evaluations; 30 runs; parameters unchanged from CEC 2022). Friedman average ranks over the functions, "
           "Holm-adjusted post hoc $p$-values against BNO (control) and +/=/− : BNO significantly better / not different / "
           r"worse than the competitor (Wilcoxon rank-sum, $\alpha=0.05$). Bold $p$: significant at 0.05.",
           "Algorithm | Rank (D = 10) | Holm $p$ (D = 10) | +/=/− (D = 10) | Rank (D = 30) | Holm $p$ (D = 30) | +/=/− (D = 30)"]
    F = {D: _fr(C17, D) for D in (10, 30)}
    for a in ALGS:
        c = []
        for D in (10, 30):
            r = F[D][0][a]; p = r["p_holm"]
            c += [f"{float(r['average_rank']):.2f}",
                  "—" if not p else (f"**{float(p):.3g}**" if float(p) < 0.05 else f"{float(p):.3g}"),
                  "—" if a == "BNO" else f"{r['wins']}/{r['ties']}/{r['losses']}"]
        out.append(a + " | " + " | ".join(c))
    out.append("")
    out.append("NOTE: " + "; ".join(F[D][1].strip("# ").replace("chi2", r"$\chi^2_F$") + f" (D = {D})" for D in (10, 30))
               + ". Per-function results: Appendix A, Tables A.1 and A.2.")
    return "\n".join(out) + "\n"

def cec17_full(D, label):
    rows = list(csv.DictReader(open(os.path.join(C17, f"table_D{D}.csv"))))
    sg = {(r["function"], r["competitor"]): r["sign"] for r in csv.DictReader(open(os.path.join(C17, f"wilcoxon_D{D}.csv")))}
    fr = _fr(C17, D)[0]
    out = [f"TABLE wide: **Table {label}.** Mean error (standard deviation) over 30 runs on CEC 2017, $D = {D}$ "
           f"({10000 * D:,} evaluations).".replace(",", " ") + " +/=/− : BNO significantly better / not different / worse "
           r"(Wilcoxon rank-sum, $\alpha = 0.05$). Best mean in bold.", "F | " + " | ".join(ALGS)]
    for r in rows:
        means = [float(r[f"{a} mean"]) for a in ALGS]; best = min(means)
        cells = []
        for a, m in zip(ALGS, means):
            t = f"**{e(m)}**" if np.isclose(m, best) else e(m)
            if a != "BNO": t += " " + sg[(r["function"], a)].replace("-", "−")
            cells.append(f"{t} // ({e(r[f'{a} std'])})")
        out.append(r["function"] + " | " + " | ".join(cells))
    out.append("+/=/− | — | " + " | ".join(f"{fr[a]['wins']}/{fr[a]['ties']}/{fr[a]['losses']}" for a in ALGS[1:]))
    out.append("Avg. rank | " + " | ".join(f"{float(fr[a]['average_rank']):.2f}" for a in ALGS))
    return "\n".join(out) + "\n"

if all(os.path.exists(os.path.join(C17, f"friedman_D{D}.csv")) for D in (10, 30)):
    open(os.path.join(HERE, "gen_cec17_10.txt"), "w", encoding="utf-8").write(cec17_full(10, "A.1"))
    open(os.path.join(HERE, "gen_cec17_30.txt"), "w", encoding="utf-8").write(cec17_full(30, "A.2"))


# ---------------------------------------------------------------- extended statistics (stats_extra.py)
def _pval(p, bold=True):
    p = float(p)
    t = f"{p:.2g}" if p < 0.001 else f"{p:.3f}" if p < 0.1 else f"{p:.2f}"
    t = t.replace("e-0", "E−").replace("e-", "E−")
    return f"**{t}**" if bold and p < 0.05 else t

def pairwise_tab(res, suite, dims, num, nfun):
    out = [f"TABLE wide: **Table {num}.** Multiple-problem comparison on {suite} ({nfun} functions, BNO as control). "
           r"Rank: Friedman average rank with percentile bootstrap 95% confidence interval (functions resampled, 2000 "
           r"replicates); $p_F$: Holm-adjusted Friedman post hoc test; $R^{+}/R^{-}$: rank sums of the Wilcoxon signed-rank "
           r"test over the functions on the mean errors ($R^{+}$: in favour of BNO); $p_W$: its Holm-adjusted $p$-value; "
           r"$\bar{A}_{12}$: mean Vargha–Delaney effect size over the functions ($>0.5$ favours BNO); L: number of functions "
           r"with a large effect in favour of BNO / of the competitor ($A_{12}\ge0.71$ / $\le0.29$); +/=/−: per-function "
           r"Wilcoxon rank-sum tests. Bold: significant at 0.05.",
           r"$D$ | Algorithm | Rank [95% CI] | $p_F$ | $R^{+}/R^{-}$ | $p_W$ | $\bar{A}_{12}$ | L | +/=/−"]
    notes = []
    for D in dims:
        fr, head = _fr(res, D)
        pw = {r["algorithm"]: r for r in csv.DictReader(open(os.path.join(res, f"pairwise_D{D}.csv")))}
        for i, a in enumerate(ALGS):
            r, q = fr[a], pw[a]
            rank = f"{float(q['avg_rank']):.2f} [{float(q['rank_ci_low']):.2f}, {float(q['rank_ci_high']):.2f}]"
            if a == "BNO":
                cells = [rank, "—", "—", "—", "—", "—", "—"]
            else:
                cells = [rank, _pval(r["p_holm"]), f"{float(q['R_plus']):g}/{float(q['R_minus']):g}",
                         _pval(q["p_signed_rank_holm"]), f"{float(q['A12_mean']):.2f}",
                         f"{q['A12_large_for_BNO']}/{q['A12_large_for_competitor']}",
                         f"{r['wins']}/{r['ties']}/{r['losses']}"]
            out.append(f"{D if i == 0 else ''} | {a} | " + " | ".join(cells))
        notes.append(head.strip("# ").replace("chi2", r"$\chi^2_F$") + f" ($D={D}$)")
    out.append("")
    out.append("NOTE: " + "; ".join(notes) + ". Per-function effect sizes with confidence intervals: Appendix B.")
    return "\n".join(out) + "\n"

def a12_tab(res, suite, D, label):
    rows = list(csv.DictReader(open(os.path.join(res, f"a12_D{D}.csv"))))
    comps = ALGS[1:]
    by = defaultdict(dict)
    for r in rows:
        by[r["function"]][r["competitor"]] = r
    out = [f"TABLE wide: **Table {label}.** Vargha–Delaney effect size $A_{{12}}$ of BNO against each competitor on {suite}, "
           f"$D={D}$, with percentile bootstrap 95% confidence interval (runs resampled within each algorithm, 2000 replicates). "
           r"$A_{12}=P(e_{\mathrm{BNO}}<e)+\frac12P(e_{\mathrm{BNO}}=e)$; values above 0.5 favour BNO. Bold: large effect "
           r"($A_{12}\ge0.71$ or $\le0.29$).", "F | " + " | ".join(comps)]
    for f in sorted(by, key=lambda s: int(s[1:])):
        cells = []
        for a in comps:
            r = by[f][a]; v = float(r["A12"])
            t = f"{v:.2f}"
            if v >= 0.71 or v <= 0.29: t = f"**{t}**"
            cells.append(f"{t} // [{float(r['ci_low']):.2f}, {float(r['ci_high']):.2f}]")
        out.append(f + " | " + " | ".join(cells))
    return "\n".join(out) + "\n"

def lj_hyb2(num):
    rows = list(csv.DictReader(open(os.path.join(LJ, "lj_hybrid_summary.csv"))))
    st = {(r["n"], r["algorithm"]): r for r in csv.DictReader(open(os.path.join(LJ, "lj_hybrid_success_stats.csv")))}
    cm_lines = open(os.path.join(LJ, "lj_hybrid_cmh.csv")).read().splitlines()
    cm = {r["competitor"]: r for r in csv.DictReader(cm_lines[1:])}
    a8 = ["BNO", "PSO", "DE", "L-SHADE", "CMA-ES", "GWO", "GSA", "BH"]
    tts = {(r["n"], r["algorithm"]): r for r in csv.DictReader(open(os.path.join(LJ, "lj_time_to_success.csv")))}
    out = [f"TABLE wide: **Table {num}.** Lennard-Jones clusters with L-BFGS-B descent: successful runs out of 30 with "
           "Clopper–Pearson 95% confidence interval of the success rate and, below, the expected running time ERT (total "
           "energy-and-gradient calls of all 30 runs, including the unsuccessful ones, divided by the number of successes; "
           "best energy when no run succeeds). +/=/−: success rate of BNO significantly higher / "
           r"not different / lower (Fisher's exact test, $\alpha=0.05$). CMH: Cochran–Mantel–Haenszel test of BNO against the "
           "competitor over the eight sizes, Holm-adjusted. $E^{*}$: putative global minimum energy (reference value of the "
           "Cambridge Cluster Database).", "N | $E^{*}$ | " + " | ".join(a8)]
    tot = defaultdict(int)
    for r in rows:
        n = r["n"]; cells = []
        for a in a8:
            s = st[(n, a)]; sc = int(s["successes"]); tot[a] += sc
            sign = ""
            if a != "BNO":
                p = float(s["fisher_p_vs_BNO"])
                sign = " =" if p >= 0.05 else (" +" if int(st[(n, 'BNO')]["successes"]) > sc else " −")
            ci = f"[{float(s['cp_low']):.2f}, {float(s['cp_high']):.2f}]"
            extra = f"({_calls(tts[(n, a)]['ert_calls'])})" if sc else f"({float(r[a+' best']):.2f})"
            cells.append(f"{sc}{sign} // {ci} // {extra}")
        out.append(f"{n} | {float(r['E_star']):.6f} | " + " | ".join(cells))
    out.append("Total | | " + " | ".join(str(tot[a]) for a in a8))
    out.append("CMH $p$ | | — | " + " | ".join(_pval(cm[a]["p_holm"]) for a in a8[1:]))
    return "\n".join(out) + "\n"

def _calls(v):
    v = float(v)
    return "—" if not np.isfinite(v) else (f"{v/1e6:.2f}M" if v >= 1e6 else f"{v/1e3:.1f}k")


def lj_tts(num):
    tts = {(r["n"], r["algorithm"]): r for r in csv.DictReader(open(os.path.join(LJ, "lj_time_to_success.csv")))}
    a8 = ["BNO", "PSO", "DE", "L-SHADE", "CMA-ES", "GWO", "GSA", "BH"]
    sizes = ("19", "26", "30")
    out = [f"TABLE wide: **Table {num}.** Censored time-to-success analysis of the Lennard-Jones runs with L-BFGS-B descent "
           "(unsuccessful runs censored at the budget). KM: Kaplan–Meier median time to success (fraction of the budget; "
           "— if fewer than half of the runs succeed); RMST: restricted mean time to success (fraction of the budget; an "
           "unsuccessful run counts as 1); ERT: expected running time in energy-and-gradient calls; $p_{LR}$: log-rank test "
           "of BNO against the competitor, Holm-adjusted over the seven competitors. LJ_{8}–LJ_{15} are solved by almost "
           "all runs of all methods and LJ_{38} by none.",
           "Algorithm | " + " | ".join(f"LJ_{{{n}}} KM | RMST | ERT | $p_{{LR}}$" if n == "19" else f"LJ_{{{n}}} RMST | ERT | $p_{{LR}}$" for n in sizes)]
    for a in a8:
        cells = []
        for n in sizes:
            r = tts[(n, a)]
            km = "—" if r["km_median_frac"] == "nan" else f"{float(r['km_median_frac']):.2f}"
            p = "—" if a == "BNO" else _pval(r["logrank_p_holm"])
            c = [f"{float(r['rmst_frac']):.3f}", _calls(r["ert_calls"]), p]
            cells += ([km] if n == "19" else []) + c
        out.append(a + " | " + " | ".join(cells))
    return "\n".join(out) + "\n"


def lj_raw_note():
    lines = open(os.path.join(LJ, "lj_cmh.csv")).read().splitlines()
    cm = {r["competitor"]: r for r in csv.DictReader(lines[1:])}
    sig = [f"{a} ({cm[a]['total_successes']} successes, p = {_pval(cm[a]['p_holm'], False)})"
           for a in ["PSO", "DE", "L-SHADE", "CMA-ES", "GWO", "GSA"] if float(cm[a]["p_holm"]) < 0.05]
    return ("NOTE: Success rates over the five sizes compared with BNO (5 successes) by the Cochran–Mantel–Haenszel test, "
            "Holm-adjusted: significantly higher for " + ", ".join(sig) + "; no other difference is significant.")

open(os.path.join(HERE, "gen_friedman.txt"), "w", encoding="utf-8").write(pairwise_tab(CEC, "CEC 2022", (10, 20), 7, 12))
open(os.path.join(HERE, "gen_cec17.txt"), "w", encoding="utf-8").write(
    pairwise_tab(C17, "CEC 2017", (10, 30), 9, 29).replace("Appendix B.", "Appendix B; per-function errors: Appendix A."))
open(os.path.join(HERE, "gen_ljhyb.txt"), "w", encoding="utf-8").write(lj_hyb2(15))
open(os.path.join(HERE, "gen_ljtts.txt"), "w", encoding="utf-8").write(lj_tts(16))
open(os.path.join(HERE, "gen_ljraw.txt"), "w", encoding="utf-8").write(lj_raw(14) + "\n" + lj_raw_note() + "\n")
for k, (res, suite, D) in enumerate([(CEC, "CEC 2022", 10), (CEC, "CEC 2022", 20), (C17, "CEC 2017", 10), (C17, "CEC 2017", 30)], 1):
    open(os.path.join(HERE, f"gen_a12_{k}.txt"), "w", encoding="utf-8").write(a12_tab(res, suite, D, f"B.{k}"))


# ---------------------------------------------------------------- multiplicity of the per-function tests
def multiplicity_tab(num):
    rows = list(csv.DictReader(open(os.path.join(ROOT, "multiplicity.csv"))))
    algs = ["PSO", "GWO", "GSA", "DE", "L-SHADE", "CMA-ES"]
    out = [f"TABLE wide: **Table {num}.** Per-function verdicts of BNO against each competitor (+/=/−, Wilcoxon rank-sum, "
           r"$\alpha=0.05$): uncorrected, as in the results tables, and corrected by Holm's method over all comparisons of the "
           "table (72 for CEC 2022, 174 for CEC 2017). Last column: significant comparisons in the table, uncorrected, "
           "Holm and Benjamini–Hochberg (BH).",
           "Suite | $D$ | " + " | ".join("IPOP-CMA-ES" if a == "CMA-ES" else a for a in algs) + " | Significant (unc. / Holm / BH)"]
    sig = {("cec2022", "10"): "47 / 43 / 47", ("cec2022", "20"): "50 / 43 / 46",
           ("cec2017", "10"): "141 / 124 / 141", ("cec2017", "30"): "153 / 134 / 151"}
    for suite, D in (("cec2022", "10"), ("cec2022", "20"), ("cec2017", "10"), ("cec2017", "30")):
        cells = []
        for a in algs:
            r = [x for x in rows if x["suite"] == suite and x["D"] == D and x["algorithm"] == a][0]
            cells.append(f"{r['uncorrected']} // {r['holm']}")
        out.append(f"{'CEC 2022' if suite == 'cec2022' else 'CEC 2017'} | {D} | " + " | ".join(cells) + f" | {sig[(suite, D)]}")
    out.append("NOTE: Each cell: uncorrected (upper) and Holm-corrected (lower) counts. Every significant verdict, corrected or "
               r"not, has at least a medium effect size ($|A_{12}-0.5|\ge0.14$).")
    return "\n".join(out) + "\n"


open(os.path.join(HERE, "gen_multiplicity.txt"), "w", encoding="utf-8").write(multiplicity_tab(104))


# ---------------------------------------------------------------- entropy-spread model, all functions
def entropy_model_tab(num):
    from scipy.stats import pearsonr
    th = {(r["function"], r["k"]): r for r in csv.DictReader(open(os.path.join(CEC, "entropy3_theory.csv")))}
    sm = {(r["function"], r["k"], r["budget"]): r for r in csv.DictReader(open(os.path.join(CEC, "entropy3_summary.csv")))}
    out = [f"TABLE wide: **Table {num}.** Test of the mixture model of the coordinate-wise entropy (Equation (20)) on all "
           "CEC 2022 functions, $D=10$, 30 runs, every 1% of the budget (3000 records per cell): mean absolute error "
           "between measured and predicted $H$ for $B=25$, 50 and 100 bins, and Pearson correlation for $B=50$, without "
           "renewal ($k=0$) and with the default renewal ($k=0.2$). The prediction uses only the per-coordinate standard "
           "deviations of the surviving grains; no parameter is fitted. Last two columns ($k=0.2$, medians over the runs): "
           "clusters of surviving grains at 25% of the budget and Gaussian total correlation at 50%.",
           "F | $k=0$: MAE // $B=25$ / 50 / 100 | $r$ | $k=0.2$: MAE // $B=25$ / 50 / 100 | $r$ | Clusters // (25%) | $TC_G$ // (50%)"]
    for f in range(1, 13):
        a, b = th[(f"F{f}", "0")], th[(f"F{f}", "0.2")]
        mae = lambda r: " / ".join(f"{float(r[f'MAE_B{B}']):.3f}" for B in (25, 50, 100))
        out.append(f"F{f} | {mae(a)} | {float(a['r_B50']):.3f} | {mae(b)} | {float(b['r_B50']):.3f} | "
                   f"{float(sm[(f'F{f}', '0.2', '0.25')]['ncl']):.0f} | {float(sm[(f'F{f}', '0.2', '0.5')]['TCG']):.1f}")
    pooled = []
    for k in ("0.00", "0.20"):
        recs = np.vstack([np.load(os.path.join(CEC, "entropy3_tmp", f"F{f}_k{k}_r{r}.npz"))["rec"]
                          for f in range(1, 13) for r in range(30)])
        m = " / ".join(f"{np.mean(np.abs(recs[:, c] - recs[:, c + 9])):.3f}" for c in (1, 2, 3))
        pooled += [m, f"{pearsonr(recs[:, 2], recs[:, 11])[0]:.3f}"]
    out.append(f"All | {pooled[0]} | {pooled[1]} | {pooled[2]} | {pooled[3]} | | ")
    return "\n".join(out) + "\n"


open(os.path.join(HERE, "gen_entropy_model.txt"), "w", encoding="utf-8").write(entropy_model_tab(105))


# ---------------------------------------------------------------- component study (factorial + variants)
def component_tab(num):
    names = ["isotropic", "no convection", "isotropic, no convection", "centroid percolation", "sphere convection"]
    label = {"isotropic": "Isotropic percolation", "no convection": "No convection",
             "isotropic, no convection": "Isotropic, no convection", "centroid percolation": "Centroid (EDA-style) percolation",
             "sphere convection": "Sphere relocation instead of convection"}
    res = {}
    for D in (10, 20):
        lines = open(os.path.join(CEC, f"component_D{D}.csv")).read().splitlines()
        head = lines[0].split(",")
        body = [l.split(",") for l in lines[1:13]]
        rank = lines[13].split(",")[1:]
        wtl = [x for x in lines[14].split(",")[2:] if x]
        ranks = [float(x) for x in rank if x]
        res[D] = dict(rank=dict(zip(["BNO"] + names, ranks)), wtl=dict(zip(names, wtl)),
                      fried=f"{float(lines[15].split('p = ')[1]):.2g}",
                      inter=[(b[0], float(b[-1])) for b in body])
    out = [f"TABLE wide: **Table {num}.** Component study of the two distinctive operators (CEC 2022, 30 runs, seeds of the main "
           "experiment): full BNO against each variant (+/=/−: full BNO significantly better / not different / worse, "
           r"Wilcoxon rank-sum, $\alpha=0.05$) and average Friedman rank among the six variants. The first three variants form a "
           "2 × 2 factorial design with the full algorithm.",
           r"Variant | $D=10$: +/=/− | $D=10$: rank | $D=20$: +/=/− | $D=20$: rank"]
    out.append(f"Full BNO | – | {res[10]['rank']['BNO']:.2f} | – | {res[20]['rank']['BNO']:.2f}")
    for n in names:
        out.append(f"{label[n]} | {res[10]['wtl'][n]} | {res[10]['rank'][n]:.2f} | {res[20]['wtl'][n]} | {res[20]['rank'][n]:.2f}")
    sig = {D: [f for f, p in res[D]["inter"] if p < 0.05] for D in (10, 20)}
    out.append("NOTE: Friedman test over the six variants: $p=" + res[10]["fried"] + "$ ($D=10$), $p=" + res[20]["fried"] +
               "$ ($D=20$). Interaction of percolation and convection (aligned rank transform ANOVA, $p<0.05$): " +
               (", ".join(sig[10]) or "none") + " ($D=10$); " + (", ".join(sig[20]) or "none") + " ($D=20$).")
    return "\n".join(out) + "\n"


if all(os.path.exists(os.path.join(CEC, f"component_D{D}.csv")) for D in (10, 20)):
    open(os.path.join(HERE, "gen_component.txt"), "w", encoding="utf-8").write(component_tab(106))


# ---------------------------------------------------------------- generality test (other population algorithms)
GNAME = {"BNO": "BNO", "DE": "DE/rand/1/bin", "PSO": "PSO", "GA": "Real-coded GA"}


def generality_tab(num):
    rows = list(csv.DictReader(open(os.path.join(CEC, "generality_pooled.csv"))))
    out = [f"TABLE wide: **Table {num}.** The mixture model of Equation (20), unchanged, applied to four population algorithms "
           "(CEC 2022, $D=10$, $N=120$, all twelve functions, 30 runs, 3000 records per function; $k=0.2$: the 24 worst members "
           "are replaced by uniform points after every generation). MAE: mean absolute error between measured and predicted $H$ "
           "for $B=25$, 50 and 100; $r$: Pearson correlation ($B=50$); Below: share of the large errors ($>0.02$) in which the "
           "measured entropy is below the prediction. Active records (predicted $H$ above the collapsed level): median excess "
           r"kurtosis $\kappa$ of the survivors' marginals, share of records with $-1<\kappa<1$ and MAE in these records, and "
           r"Spearman correlation between the error and $\kappa$.",
           r"Algorithm | $k$ | MAE // $B=25$ / 50 / 100 | $r$ | Below // (%) | Median // $\kappa$ | $-1<\kappa<1$ // (%) | MAE // $-1<\kappa<1$ | $\rho_s$ // (error, $\kappa$)"]
    for r in rows:
        f = lambda key, d=3: f"{float(r[key]):.{d}f}".replace("-", "−")
        out.append(f"{GNAME[r['algorithm']]} | {float(r['k']):g} | {f('MAE_B25')} / {f('MAE_B50')} / {f('MAE_B100')} | "
                   f"{f('r_B50')} | {100 * float(r['large_below']):.0f} | {f('kurt_active', 2)} | "
                   f"{100 * float(r['share_gauss']):.0f} | {f('MAE_B50_gauss')} | {f('rho_err_kurt', 2)}")
    return "\n".join(out) + "\n"


def generality_fun_tab(num):
    rows = {(r["algorithm"], r["k"], r["function"]): r for r in csv.DictReader(open(os.path.join(CEC, "generality_theory.csv")))}
    algs = ["BNO", "DE", "PSO", "GA"]
    out = [f"TABLE wide: **Table {num}.** Mean absolute error of the mixture model (Equation (20), $B=50$) per function for the "
           "four population algorithms of Table 107, CEC 2022, $D=10$, 30 runs, without ($k=0$) and with ($k=0.2$) renewal.",
           "F | " + " | ".join(f"{GNAME[a]} // $k=0$ / 0.2" for a in algs)]
    for fn in range(1, 13):
        out.append(f"F{fn} | " + " | ".join(
            " / ".join(f"{float(rows[(a, k, f'F{fn}')]['MAE_B50']):.3f}" for k in ("0", "0.2")) for a in algs))
    return "\n".join(out) + "\n"


if os.path.exists(os.path.join(CEC, "generality_pooled.csv")):
    open(os.path.join(HERE, "gen_generality.txt"), "w", encoding="utf-8").write(generality_tab(107))
    open(os.path.join(HERE, "gen_generality_fun.txt"), "w", encoding="utf-8").write(generality_fun_tab(108))


# ---------------------------------------------------------------- equation of motion of the granular temperature
def tg_tab(num):
    rows = list(csv.DictReader(open(os.path.join(CEC, "tg_model.csv"))))
    get = lambda kind, D, N, k, scale="100", intr="1": next(r for r in rows if r["kind"] == kind and r["D"] == str(D)
                                                         and r["N"] == str(N) and r["k"] == k and r["scale"] == scale
                                                         and r["intruder"] == intr)
    out = [f"TABLE wide: **Table {num}.** Test of the cooling law, Equation (27): granular temperature recorded after every "
           r"iteration, 30 runs, budget $10^{4}D$ evaluations, minimiser shifted randomly in $[-100,100]^{D}$. $\tau$: "
           r"e-folding time of the median $T_g$ in iterations (fit after a transient of 10% of the window); $R^{2}$: "
           r"coefficient of determination of the exponential law and of the best Haff law $T_g=T_0/(1+t/t_H)^{2}$; "
           r"e-folds: decrease of the median $\ln T_g$ over the window; $\kappa$: median excess kurtosis of the "
           r"marginals of the scaled survivors. $R^{2}$, e-folds and $\kappa$ for $k=0$.",
           r"Setting | $\tau$ // $k=0$ / 0.2 | $R^{2}$ // exponential | $R^{2}$ // Haff | e-folds | $\kappa$"]

    def line(label, a, b):
        out.append(f"{label} | {float(a['tau_it']):.2f} / {float(b['tau_it']):.2f} | {float(a['R2']):.4f} | "
                   f"{float(a['R2_haff']):.2f} | {float(a['lnT_drop']):.0f} | {float(a['kurt']):.2f}".replace("-", "−"))
    for D in (5, 10, 20, 40):
        line(f"Sphere, $D={D}$", get("sphere", D, 120, "0"), get("sphere", D, 120, "0.2"))
    for D in (5, 10, 20, 40):
        line(f"Ellipsoid, $D={D}$", get("ellipsoid", D, 120, "0"), get("ellipsoid", D, 120, "0.2"))
    line("Sphere, $D=10$, $N=60$", get("sphere", 10, 60, "0"), get("sphere", 10, 60, "0.2"))
    line("Sphere, $D=10$, $N=240$", get("sphere", 10, 240, "0"), get("sphere", 10, 240, "0.2"))
    line("Sphere, $D=10$, domain $[-1,1]^{D}$", get("sphere", 10, 120, "0", "1"), get("sphere", 10, 120, "0.2", "1"))
    line("Sphere, $D=10$, no intruder step", get("sphere", 10, 120, "0", "100", "0"), get("sphere", 10, 120, "0.2", "100", "0"))
    line("Sphere, $D=10$, no segregation drift", get("sphere:eta0", 10, 120, "0"), get("sphere:eta0", 10, 120, "0.2"))
    line("Sphere, $D=10$, no convection", get("sphere:noconv", 10, 120, "0"), get("sphere:noconv", 10, 120, "0.2"))
    return "\n".join(out) + "\n"


def tg_cec_tab(num):
    rows = list(csv.DictReader(open(os.path.join(CEC, "tg_cec.csv"))))
    out = [f"TABLE narrow: **Table {num}.** Cooling law of the granular temperature on CEC 2022, $D=10$, $k=0.2$, 30 runs "
           "(columns as in Table 109); F7 and F8: no collapse within the budget, no cooling window.",
           r"F | $\tau$ | $R^{2}$ // exponential | $R^{2}$ // Haff | e-folds | $\kappa$"]
    for r in rows:
        if not r.get("tau_it"):
            out.append(f"{r['function']} | – | – | – | – | –")
            continue
        out.append(f"{r['function']} | {float(r['tau_it']):.1f} | {float(r['R2']):.3f} | {float(r['R2_haff']):.2f} | "
                   f"{float(r['lnT_drop']):.0f} | {float(r['kurt']):.2f}".replace("-", "−"))
    return "\n".join(out) + "\n"


if os.path.exists(os.path.join(CEC, "tg_model.csv")):
    open(os.path.join(HERE, "gen_tg.txt"), "w", encoding="utf-8").write(tg_tab(109))
    open(os.path.join(HERE, "gen_tg_cec.txt"), "w", encoding="utf-8").write(tg_cec_tab(110))
