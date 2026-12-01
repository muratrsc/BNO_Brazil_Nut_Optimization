"""Figure of the generality test (results of entropy_generality.py), CEC 2022, D = 10, B = 50.

Top: measured against predicted coordinate-wise entropy, all records of all functions, k = 0.2 (density).
Bottom: prediction error against the median excess kurtosis of the survivors' marginals, active records
(median and interquartile range per kurtosis bin), k = 0 and k = 0.2.

    python entropy_generality_fig.py      # results/generality_D10.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from entropy_generality import ALGS, FIDS, KEYS, N_RUNS, TMP

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRIDC = "#333333", "#666666", "#e3e3e3"
KCOL = {0.0: "#2a78d6", 0.2: "#eb6834"}
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 9, "legend.fontsize": 7.5})
c = {key: i for i, key in enumerate(KEYS, 1)}
NAME = {"BNO": "BNO", "DE": "DE/rand/1/bin", "PSO": "PSO", "GA": "Real-coded GA"}


def load(alg, k):
    return np.vstack([np.load(os.path.join(TMP, f"{alg}_F{f}_k{k:.2f}_r{r}.npz"))["rec"]
                      for f in FIDS for r in range(N_RUNS)])


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRIDC, lw=0.6)


def main():
    fig, ax = plt.subplots(2, 4, figsize=(10.5, 5.4))
    edges = np.array([-1.5, -1, -0.5, 0, 0.5, 1, 2, 4, 8, 16, 32])
    for j, alg in enumerate(ALGS):
        R = load(alg, 0.2)
        a = ax[0, j]
        a.hexbin(R[:, c["Hp50"]], R[:, c["H50"]], gridsize=45, extent=(0.2, 1, 0.2, 1), bins="log",
                 cmap="Blues", mincnt=1, linewidths=0)
        a.plot([0.2, 1], [0.2, 1], color=INK, lw=0.8, ls="--")
        a.set_xlim(0.2, 1); a.set_ylim(0.2, 1)
        mae = np.mean(np.abs(R[:, c["H50"]] - R[:, c["Hp50"]]))
        a.set_title(f"({'abcd'[j]}) {NAME[alg]}, $k=0.2$")
        a.text(0.97, 0.05, f"MAE {mae:.3f}", transform=a.transAxes, ha="right", color=INK)
        a.set_xlabel("predicted $H$")
        if j == 0:
            a.set_ylabel("measured $H$")
        clean(a)
        b = ax[1, j]
        for k in (0.0, 0.2):
            R = load(alg, k)
            act = R[:, c["Hp50"]] > (0.35 if k > 0 else 0.15)
            ku, e = R[act, c["kurt"]], R[act, c["H50"]] - R[act, c["Hp50"]]
            ok = np.isfinite(ku)
            ku, e = ku[ok], e[ok]
            xs, md, lo, hi = [], [], [], []
            for l, h in zip(edges[:-1], edges[1:]):
                m = (ku >= l) & (ku < h)
                if m.sum() >= 50:
                    xs.append(np.median(ku[m])); q = np.percentile(e[m], [25, 50, 75])
                    lo.append(q[0]); md.append(q[1]); hi.append(q[2])
            b.fill_between(xs, lo, hi, color=KCOL[k], alpha=0.18, lw=0)
            b.plot(xs, md, color=KCOL[k], lw=1.8, marker="o", ms=3, label=f"$k={k:g}$")
        b.axhline(0, color=INK, lw=0.8, ls="--")
        b.set_xscale("symlog", linthresh=1)
        b.set_xlim(-1.5, 32); b.set_ylim(-0.3, 0.1)
        b.set_xticks([-1, 0, 1, 3, 10, 30]); b.set_xticklabels(["$-1$", "0", "1", "3", "10", "30"])
        b.set_xlabel("excess kurtosis of survivors")
        if j == 0:
            b.set_ylabel("measured $-$ predicted $H$")
            b.legend(frameon=False, loc="lower left")
        b.set_title(f"({'efgh'[j]}) {NAME[alg]}")
        clean(b)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "generality_D10.png"), dpi=300)
    print("saved")


if __name__ == "__main__":
    main()
