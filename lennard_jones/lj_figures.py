"""Figures of the Lennard-Jones analysis (lj_analysis.py outputs) for the manuscript."""
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
OUT = os.path.join(HERE, "..", "manuscript")
ALGS8 = ["BNO", "PSO", "DE", "L-SHADE", "CMA-ES", "GWO", "GSA", "BH"]
# validated categorical palette, fixed order (BNO = slot 1)
PAL = dict(zip(ALGS8, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]))
INK, MUTED, GRIDC = "#333333", "#666666", "#e3e3e3"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 10})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_axisbelow(True)


def fig_censored():
    d = np.load(os.path.join(RES, "lj_km.npz"))
    g = d["grid"] * 100
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    for ax, n in zip(axes, (19, 26, 30)):
        for a in ALGS8:
            c = d[f"{a}_{n}"] * 100
            ax.step(g, c, where="post", color=PAL[a], lw=2.2 if a == "BNO" else 1.3, label=a,
                    zorder=3 if a == "BNO" else 2)
        ax.set_title(f"LJ$_{{{n}}}$")
        ax.set_xlabel("% of budget (energy-and-gradient calls)")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        clean(ax)
    axes[0].set_ylabel("runs that reached $E^*$ (%)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_lj_success.png"), dpi=300)
    plt.close(fig)


def fig_energy():
    runs = defaultdict(list)
    for line in open(os.path.join(RES, "lj_hybrid_runs.jsonl")):
        r = json.loads(line)
        runs[(r["alg"], r["n"])].append(max(r["gap"], 0.0))
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.4), sharey=True)
    for ax, n in zip(axes, (19, 26, 30, 38)):
        for i, a in enumerate(ALGS8):
            v = np.array(runs[(a, n)])
            y = i + rng.uniform(-0.22, 0.22, len(v))
            ax.scatter(v, y, s=10, color=PAL[a], alpha=0.75, lw=0, zorder=2)
            ax.plot([np.median(v)] * 2, [i - 0.35, i + 0.35], color=INK, lw=1.6, zorder=3)
        ax.set_title(f"LJ$_{{{n}}}$")
        ax.set_xlabel("$E-E^{*}$ (all 30 runs)")
        ax.set_yticks(range(len(ALGS8)), ALGS8)
        ax.invert_yaxis() if n == 19 else None
        clean(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lj_energy.png"), dpi=300)
    plt.close(fig)


def _load(name):
    return [json.loads(l) for l in open(os.path.join(RES, name))]


def fig_structures():
    """LJ38 with descent: (a) final structures of all methods in the (E-E*, Q4) plane; (b) all local minima
    visited by BNO (30 runs) in the same plane."""
    dyn = _load("lj_dynamics.jsonl")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True, gridspec_kw=dict(width_ratios=(1, 1.4)))
    ax = axes[0]
    for a in ALGS8:
        rr = [r for r in dyn if r["n"] == 38 and r["alg"] == a]
        ax.scatter([r["energy"] + 173.928427 for r in rr], [r["Q4_best"] for r in rr], s=16 if a == "BNO" else 11,
                   color=PAL[a], alpha=0.85, lw=0, label=a, zorder=3 if a == "BNO" else 2)
    ax.set_title("(a) final structures, all methods")
    h, l = ax.get_legend_handles_labels()
    ax = axes[1]
    D = np.vstack([np.array(r["rec"][-1]["descents"]) for r in dyn if r["n"] == 38 and r["alg"] == "BNO"])
    m = D[:, 1] < 12
    ax.hexbin(D[m, 1], D[m, 2], gridsize=(48, 30), extent=(0, 12, 0, 0.3), bins="log", cmap="Blues", mincnt=1,
              linewidths=0)
    ax.set_title(f"(b) local minima visited by BNO ({m.sum():,} of {len(D):,} descents)")
    for ax in axes:
        ax.scatter([0], [0.191], marker="*", s=140, color=INK, zorder=4)
        ax.annotate("fcc global min.\n(truncated octahedron)", (0, 0.191), (0.5, 0.235), fontsize=8, color=INK)
        ax.axvline(0.676, color=MUTED, ls="--", lw=1)
        ax.text(0.76, 0.285, "lowest icosahedral min.", fontsize=8, color=MUTED)
        ax.set_ylim(0, 0.3)
        ax.set_xlabel("$E-E^{*}$")
        clean(ax)
    axes[0].set_xlim(-0.3, 7.5); axes[1].set_xlim(-0.3, 12)
    axes[0].set_ylabel("bond-orientational order $Q_4$")
    fig.legend(h, l, loc="lower center", ncol=8, frameon=False, markerscale=1.8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(OUT, "fig_lj_structures.png"), dpi=300)
    plt.close(fig)


def fig_dynamics():
    """BNO without descent (10 runs each): inherent structures (IS) of all 120 grains, quenched every 1% of the budget."""
    raw = _load("lj_raw_dynamics.jsonl")
    seq = ["#9ec5f0", "#4f94e0", "#1d5fae", "#0b2f61"]          # one-hue ramp, light -> dark (time)
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.2))
    for row, n in enumerate((19, 38)):
        rr = [r for r in raw if r["n"] == n]
        f = np.array([s["f"] for s in rr[0]["rec"]]) * 100
        K = len(f)
        # (a) energies over the budget, medians over the runs
        ax = axes[row, 0]
        best_raw = np.median([[min(s["F"]) for s in r["rec"]] for r in rr], axis=0)
        best_is = np.median([[np.nanmin(s["E"]) for s in r["rec"]] for r in rr], axis=0)
        q50 = np.median([[np.nanmedian(s["E"]) for s in r["rec"]] for r in rr], axis=0)
        q10 = np.median([[np.nanquantile(s["E"], 0.1) for s in r["rec"]] for r in rr], axis=0)
        ax.plot(f, best_raw, color=PAL["PSO"], lw=1.8, label="best grain, raw energy")
        ax.plot(f, q50, color=seq[1], lw=1.4, label="IS energy, median grain")
        ax.plot(f, q10, color=seq[2], lw=1.4, label="IS energy, 10% quantile")
        ax.plot(f, best_is, color=seq[3], lw=1.8, label="IS energy, best grain")
        ax.set_yscale("symlog", linthresh=1); ax.set_ylim(-0.1, 2e4)
        ax.set_ylabel(f"LJ$_{{{n}}}$:  $E-E^{{*}}$")
        if row == 0:
            ax.set_title("(a) energies (medians of 10 runs)")
            ax.legend(frameon=False, fontsize=7.5, loc="upper right")
        # (b) distribution of the IS energies of the population at four moments
        ax = axes[row, 1]
        for c, k in zip(seq, (1, 25, 75, K - 1)):
            E = np.concatenate([r["rec"][k]["E"] for r in rr]); E = np.sort(E[np.isfinite(E)])
            ax.step(np.maximum(E, 1e-2), np.arange(1, len(E) + 1) / len(E), where="post", color=c, lw=1.5,
                    label=f"{f[k]:.0f}% of budget")
        ax.set_xscale("log"); ax.set_xlim(1e-2, 1e5); ax.set_ylim(0, 1)
        ax.set_ylabel("fraction of grains")
        if row == 0:
            ax.set_title("(b) IS energies of the population")
            ax.legend(frameon=False, fontsize=7.5, loc="lower right")
        # (c) basin entropy and transition rate
        ax = axes[row, 2]
        Hb = np.median([[s["Hb"] for s in r["rec"]] for r in rr], axis=0)
        tr = np.nanmedian([[np.nan if s["trans"] is None else s["trans"] for s in r["rec"]] for r in rr], axis=0)
        ax.plot(f, Hb, color=seq[3], lw=1.8, label="basin entropy $H_b$")
        ax.plot(f, tr, color=PAL["PSO"], lw=1.4, label="fraction of grains changing basin")
        ax.set_ylim(0, 1.05)
        if row == 0:
            ax.set_title("(c) basin entropy and transitions")
            ax.legend(frameon=False, fontsize=7.5, loc="lower left")
    for ax in axes.ravel():
        clean(ax)
    for ax in axes[1]:
        ax.set_xlabel("% of budget")
    axes[1, 1].set_xlabel("IS energy $E-E^{*}$ (log scale)")
    axes[0, 1].set_xlabel("")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig_lj_dynamics.png"), dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    fig_dynamics()
    fig_censored()
    fig_energy()
    fig_structures()
    print("ok")
