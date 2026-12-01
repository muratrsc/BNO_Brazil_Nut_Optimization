"""
Statistics, tables and figures for the CEC 2022 comparison (results/runs.jsonl).

    python stats_cec.py --dims 10

Outputs (results/):
    table_D{D}.csv          mean and std of the error per function and algorithm
    wilcoxon_D{D}.csv       rank-sum test BNO vs each competitor per function (+ / = / -)
    friedman_D{D}.csv       Friedman average ranks and Holm-corrected post-hoc vs BNO
    table_D{D}.tex          LaTeX table: mean (std) with Wilcoxon signs and the summary rows
    convergence_D{D}.png    median best-error curves (12 panels)
"""
from __future__ import annotations
import argparse
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import friedmanchisquare, norm, rankdata, ranksums

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CONTROL = "BNO"
ALPHA = 0.05
PLOT_FLOOR = 1e-8


def load(D):
    runs = defaultdict(list)
    curves = defaultdict(list)
    with open(os.path.join(RES, "runs.jsonl")) as fh:
        for line in fh:
            r = json.loads(line)
            if r["D"] == D:
                runs[(r["alg"], r["fid"])].append(r["error"])
                curves[(r["alg"], r["fid"])].append(r["curve"])
    algs = list(dict.fromkeys(a for a, _ in runs))
    algs = [CONTROL] + [a for a in algs if a != CONTROL]
    fids = sorted({f for _, f in runs})
    return runs, curves, algs, fids


def wilcoxon_sign(a, b):
    """'+' if a (BNO) is significantly better than b, '-' if worse, '=' otherwise."""
    a, b = np.asarray(a), np.asarray(b)
    if np.allclose(a, b):
        return "=", 1.0
    p = ranksums(a, b).pvalue
    if p >= ALPHA:
        return "=", p
    return ("+" if np.median(a) < np.median(b) or (np.median(a) == np.median(b) and a.mean() < b.mean())
            else "-"), p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dims", type=int, nargs="+", default=[10])
    ap.add_argument("--res", default=None, help="results folder (default: ./results)")
    args = ap.parse_args()
    global RES
    if args.res:
        RES = os.path.abspath(args.res)
    for D in args.dims:
        runs, curves, algs, fids = load(D)
        n_runs = {k: len(v) for k, v in runs.items()}
        print(f"\n===== D = {D}: {len(algs)} algorithms, {len(fids)} functions, runs per cell "
              f"{min(n_runs.values())}-{max(n_runs.values())}")

        mean = np.array([[np.mean(runs[(a, f)]) for a in algs] for f in fids])
        std = np.array([[np.std(runs[(a, f)], ddof=1) for a in algs] for f in fids])

        # ---- mean / std table -------------------------------------------------
        with open(os.path.join(RES, f"table_D{D}.csv"), "w") as fh:
            fh.write("function," + ",".join(f"{a} mean,{a} std" for a in algs) + "\n")
            for i, f in enumerate(fids):
                fh.write(f"F{f}," + ",".join(f"{mean[i, j]:.4e},{std[i, j]:.4e}" for j in range(len(algs))) + "\n")

        # ---- Wilcoxon rank-sum, BNO vs each competitor ---------------------------
        signs = {}
        with open(os.path.join(RES, f"wilcoxon_D{D}.csv"), "w") as fh:
            fh.write("function,competitor,p_value,sign\n")
            for f in fids:
                for a in algs[1:]:
                    s, p = wilcoxon_sign(runs[(CONTROL, f)], runs[(a, f)])
                    signs[(a, f)] = s
                    fh.write(f"F{f},{a},{p:.4g},{s}\n")
        wtl = {a: tuple(sum(signs[(a, f)] == s for f in fids) for s in "+=-") for a in algs[1:]}

        # ---- Friedman + Holm post-hoc vs BNO ---------------------------------------
        ranks = np.array([rankdata(row) for row in mean])
        avg_rank = ranks.mean(axis=0)
        stat, p_fried = friedmanchisquare(*mean.T)
        k, n = len(algs), len(fids)
        se = np.sqrt(k * (k + 1) / (6.0 * n))
        z = (avg_rank[1:] - avg_rank[0]) / se
        p_raw = 2 * norm.sf(np.abs(z))
        order = np.argsort(p_raw)
        p_holm = np.empty_like(p_raw)
        running = 0.0
        for pos, idx in enumerate(order):
            running = max(running, min(1.0, (len(p_raw) - pos) * p_raw[idx]))
            p_holm[idx] = running
        with open(os.path.join(RES, f"friedman_D{D}.csv"), "w") as fh:
            fh.write(f"# Friedman chi2 = {stat:.4f}, p = {p_fried:.4g}\n")
            fh.write("algorithm,average_rank,z_vs_BNO,p_unadjusted,p_holm,wins,ties,losses\n")
            fh.write(f"{CONTROL},{avg_rank[0]:.3f},,,,,,\n")
            for j, a in enumerate(algs[1:]):
                w, t, l = wtl[a]
                fh.write(f"{a},{avg_rank[j + 1]:.3f},{z[j]:.3f},{p_raw[j]:.4g},{p_holm[j]:.4g},{w},{t},{l}\n")

        # ---- console summary ----------------------------------------------------------
        print("F    " + "".join(f"{a:>13s}" for a in algs))
        for i, f in enumerate(fids):
            best = mean[i].min()
            cells = []
            for j, a in enumerate(algs):
                mark = "*" if np.isclose(mean[i, j], best) else " "
                sg = "" if a == CONTROL else signs[(a, f)]
                cells.append(f"{mean[i, j]:11.3e}{mark}{sg}")
            print(f"F{f:<3d} " + "".join(f"{c:>13s}" for c in cells))
        print("rank " + "".join(f"{r:13.2f}" for r in avg_rank))
        print("W/T/L (BNO vs competitor): " + ", ".join(f"{a} {w}/{t}/{l}" for a, (w, t, l) in wtl.items()))
        print(f"Friedman chi2 = {stat:.3f}, p = {p_fried:.3g}")
        for j, a in enumerate(algs[1:]):
            print(f"  BNO vs {a:8s} rank diff {avg_rank[j + 1] - avg_rank[0]:+.2f}  Holm p = {p_holm[j]:.3g}")

        # ---- LaTeX table ---------------------------------------------------------------
        with open(os.path.join(RES, f"table_D{D}.tex"), "w") as fh:
            fh.write("\\begin{tabular}{l" + "c" * k + "}\n\\hline\n")
            fh.write("F & " + " & ".join(algs) + " \\\\\n\\hline\n")
            for i, f in enumerate(fids):
                best = mean[i].min()
                cells = []
                for j, a in enumerate(algs):
                    txt = f"{mean[i, j]:.2e} ({std[i, j]:.1e})"
                    if np.isclose(mean[i, j], best):
                        txt = "\\textbf{" + txt + "}"
                    if a != CONTROL:
                        txt += f" {signs[(a, f)]}"
                    cells.append(txt)
                fh.write(f"F{f} & " + " & ".join(cells) + " \\\\\n")
            fh.write("\\hline\n+/=/$-$ & -- & " + " & ".join(f"{w}/{t}/{l}" for (w, t, l) in wtl.values()) + " \\\\\n")
            fh.write("Avg. rank & " + " & ".join(f"{r:.2f}" for r in avg_rank) + " \\\\\n\\hline\n\\end{tabular}\n")

        # ---- convergence figure -------------------------------------------------------------
        ncol = 4 if len(fids) <= 12 else 6
        nrow = int(np.ceil(len(fids) / ncol))
        fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.33 * nrow), squeeze=False)
        for ax in axes.ravel()[len(fids):]:
            ax.set_visible(False)
        grid = np.linspace(0, 100, 51)
        for ax, f in zip(axes.ravel(), fids):
            for a in algs:
                C = np.array([[np.nan if v is None else max(v, PLOT_FLOOR) for v in c] for c in curves[(a, f)]])
                ax.plot(grid, np.nanmedian(C, axis=0), label=a, linewidth=2.0 if a == CONTROL else 1.2,
                        color="black" if a == CONTROL else None)
            ax.set_yscale("log")
            ax.set_title(f"F{f}")
            ax.set_xlabel("% of evaluation budget")
            ax.grid(True, which="both", alpha=0.3)
        axes[0, 0].set_ylabel("median error")
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=len(algs))
        fig.tight_layout(rect=(0, 0.04, 1, 1))
        fig.savefig(os.path.join(RES, f"convergence_D{D}.png"), dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
