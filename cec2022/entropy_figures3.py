"""Figure of the information-theoretic analysis (results of entropy_analysis3.py), k = 0.2, D = 10.

    python entropy_figures3.py      # results/entropy3_D10.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
FUN = [1, 4, 7, 8, 12]
NAME = {1: "F1 unimodal", 4: "F4 multimodal", 7: "F7 hybrid", 8: "F8 hybrid", 12: "F12 composition"}
COL = dict(zip(FUN, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]))
INK, MUTED, GRIDC = "#333333", "#666666", "#e3e3e3"
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 9, "legend.fontsize": 7.5})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_xlabel("fraction of the budget")


def main():
    d = np.load(os.path.join(RES, "entropy3_D10.npz"))
    g = d["grid"]
    med = lambda f, key: np.median(d[f"F{f}_k0.20_{key}"], axis=0)
    fig, ax = plt.subplots(2, 3, figsize=(10.5, 6.2))
    a = ax[0, 0]
    for f in FUN:
        a.plot(g, med(f, "H50"), color=COL[f], lw=1.8, label=NAME[f])
        a.plot(g, med(f, "Hp50"), color=COL[f], lw=1.0, ls="--")
    a.set_ylabel("$H$ ($B=50$)"); a.set_title("(a) $H$ (solid) and mixture model (dashed)", loc="left")
    a.legend(frameon=False, loc="upper right")
    a = ax[0, 1]
    for f in FUN:
        a.fill_between(g, med(f, "Hj25"), med(f, "Hj100"), color=COL[f], alpha=0.18, lw=0)
        a.plot(g, med(f, "Hj50"), color=COL[f], lw=1.8)
    a.set_ylabel("$H_{\\mathrm{joint}}$"); a.set_title("(b) $H_{\mathrm{joint}}$, $B=50$ (band: $B=25$–100)", loc="left")
    a = ax[0, 2]
    for f in FUN:
        a.plot(g, med(f, "hKLs"), color=COL[f], lw=1.8)
    a.set_ylabel("$\\hat h_{\\mathrm{kNN}}/D$ (nats)"); a.set_ylim(-20, 1)
    a.set_title("(c) kNN entropy of the survivors", loc="left")
    a = ax[1, 0]
    for f in FUN:
        a.plot(g, med(f, "TCG"), color=COL[f], lw=1.8)
    a.set_ylabel("$TC_{G}$ (nats)"); a.set_title("(d) total correlation of the survivors", loc="left")
    a = ax[1, 1]
    for f in FUN:
        a.plot(g, med(f, "ncl"), color=COL[f], lw=1.8)
    a.set_yscale("log"); a.set_ylabel("clusters"); a.set_title("(e) clusters of survivors (scale 1%)", loc="left")
    a = ax[1, 2]
    for f in range(1, 13):
        rec = np.vstack([np.load(os.path.join(RES, "entropy3_tmp", f"F{f}_k0.20_r{r}.npz"))["rec"] for r in range(30)])
        c = COL.get(f, "#bdbdbd")
        a.scatter(rec[:, 11], rec[:, 2], s=2, color=c, alpha=0.35 if f in COL else 0.25, lw=0, zorder=3 if f in COL else 2)
    a.plot([0.2, 1], [0.2, 1], color=INK, lw=0.8)
    a.set_xlabel("predicted $H$"); a.set_ylabel("measured $H$")
    a.set_title("(f) all records, 12 functions", loc="left")
    for x in ax.ravel()[:5]:
        clean(x)
    for s in ("top", "right"):
        ax[1, 2].spines[s].set_visible(False)
    ax[1, 2].grid(True, color=GRIDC, lw=0.6)
    fig.tight_layout()
    fig.savefig(os.path.join(RES, "entropy3_D10.png"), dpi=300)


if __name__ == "__main__":
    main()
