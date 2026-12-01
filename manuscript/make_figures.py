"""Figures for the Entropy manuscript that are not produced by the experiment scripts."""
import csv
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

# ---------------------------------------------------------------- flowchart
steps = [
    ("Initialise N grains uniformly in [L, U]; evaluate; set x_best", "#e8e8e8"),
    ("Vibration amplitude  V_t = V0 (1 - nfe/max_nfe)^γ", "#e8e8e8"),
    ("Fabric-tensor percolation of all grains (greedy acceptance)", "#dbe9f6"),
    ("Ratchet: repeat each successful percolation move (≤ R times)", "#dbe9f6"),
    ("Depth d_i from rank; effective mass m_i = 1 + β(1 - d_i)", "#fde7d0"),
    ("Segregation  x_i ← x_i + (η d_i / m_i)(x_best - x_i)", "#fde7d0"),
    ("Convection cell: rotation about x_best in a random plane (greedy)", "#dbe9f6"),
    ("Intruders (F_i < μ - 2σ): x_i ← x_i + (α V_t / m_i) r ∘ (x_best - x_i)", "#fde7d0"),
    ("Elimination of the ⌊kN⌋ deepest grains and random renewal", "#e8e8e8"),
    ("Update x_best", "#e8e8e8"),
]
fig, ax = plt.subplots(figsize=(5.8, 6.6))
ax.set_xlim(0, 10); ax.set_ylim(-0.6, len(steps) + 0.9); ax.axis("off")
h, w, x0 = 0.66, 8.0, 0.4
ys = [len(steps) - i for i in range(len(steps))]
for (txt, col), y in zip(steps, ys):
    ax.add_patch(FancyBboxPatch((x0, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=col, ec="#333333", lw=0.8))
    ax.text(x0 + w / 2, y, txt, ha="center", va="center", fontsize=8.6)
for y1, y2 in zip(ys[:-1], ys[1:]):
    ax.annotate("", (x0 + w / 2, y2 + h / 2), (x0 + w / 2, y1 - h / 2),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))
# decision + loop back
yd = ys[-1] - 1.0
ax.text(x0 + w / 2, yd, "nfe < max_nfe ?", ha="center", va="center", fontsize=8.5,
        bbox=dict(boxstyle="round4,pad=0.35", fc="white", ec="#333333", lw=0.8))
ax.annotate("", (x0 + w / 2, yd + 0.25), (x0 + w / 2, ys[-1] - h / 2),
            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))
xr = x0 + w + 0.55
ax.annotate("", (x0 + w, ys[1]), (xr, ys[1]), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))
ax.plot([x0 + w / 2 + 1.05, xr, xr], [yd, yd, ys[1]], color="#333333", lw=0.9)
ax.text(xr + 0.1, (yd + ys[1]) / 2, "yes", rotation=90, va="center", fontsize=8)
ax.annotate("", (x0 + 2.0, yd), (x0 + w / 2 - 1.05, yd),
            arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333"))
ax.text(x0 + 1.9, yd, "return x_best", ha="right", va="center", fontsize=8.5)
ax.text(x0 + 2.4, yd + 0.12, "no", fontsize=8)
ax.text(x0, len(steps) + 0.65, "blue: moves with greedy acceptance   orange: mass-scaled moves", fontsize=7.5,
        color="#555555")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_flowchart.png"), dpi=300)
plt.close(fig)

# ------------------------------------------------- Lennard-Jones success rates
rows = {r["n"]: r for r in csv.DictReader(open(os.path.join(ROOT, "lennard_jones", "results", "lj_hybrid_summary.csv")))}
algs = ["BNO", "PSO", "DE", "L-SHADE", "CMA-ES", "GWO", "GSA", "BH"]
sizes = ["19", "26", "30"]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for ax, n in zip(axes, sizes):
    vals = [int(rows[n][f"{a} success"].split("/")[0]) for a in algs]
    cols = ["#1f4e79" if a == "BNO" else "#a6a6a6" for a in algs]
    ax.barh(range(len(algs)), vals, color=cols, height=0.7)
    for i, v in enumerate(vals):
        ax.text(v + 0.4, i, str(v), va="center", fontsize=8, color="#333333")
    ax.set_yticks(range(len(algs)), algs)
    ax.invert_yaxis()
    ax.set_xlim(0, 33)
    ax.set_title(f"LJ$_{{{n}}}$", fontsize=10)
    ax.set_xlabel("successful runs (of 30)")
    ax.grid(True, axis="x", alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "fig_lj_success.png"), dpi=300)
print("ok")
