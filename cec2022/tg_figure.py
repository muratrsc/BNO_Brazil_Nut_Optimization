"""Figure of the cooling law of the granular temperature (results of tg_dynamics.py).

(a) sphere, k = 0, D = 5, 10, 20, 40: median log10 T_g against the iteration, with the exponential fit (dashed)
    and, for D = 10, Haff's law T_g = T_0 / (1 + t / t_H)^2 with the same initial temperature and cooling rate (dotted)
(b) CEC 2022, D = 10, k = 0.2: median log10 T_g / T_g(0) for five functions
(c) sphere, D = 10: full BNO and with the segregation drift or the convection cells switched off, k = 0 and 0.2

    python tg_figure.py     # results/tg_D10.png
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from tg_dynamics import fit_group, load, name

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRIDC = "#333333", "#666666", "#e3e3e3"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlesize": 9, "legend.fontsize": 7.5})


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRIDC, lw=0.6)
    ax.set_xlabel("iteration $t$")


def median_log10(recs):
    T = min(len(r) for r in recs)
    return np.median(np.array([np.log10(np.maximum(r[:T, 2], 1e-300)) for r in recs]), axis=0)


def key(part, kind, D, N, k, scale=100.0):
    return name((part, kind, D, N, k, scale, True, 0)).rsplit("_r", 1)[0]


def main():
    fig, ax = plt.subplots(1, 3, figsize=(10.5, 3.4))
    a = ax[0]
    for c, D in zip(PAL, (5, 10, 20, 40)):
        recs = load(key("model", "sphere", D, 120, 0.0))
        m = median_log10(recs)
        res = fit_group(recs)
        a.plot(np.arange(len(m)), m, color=c, lw=1.8, label=f"$D={D}$")
        t = np.arange(res["t0"], res["t1"])
        A = np.vstack([t, np.ones_like(t)]).T
        sl, ic = np.linalg.lstsq(A, m[res["t0"]:res["t1"]], rcond=None)[0]
        a.plot(t, sl * t + ic, color=INK, lw=0.8, ls="--")
        if D == 10:
            # Haff law with the same temperature and the same cooling rate at the start of the window:
            # T = T_0 / (1 + t'/t_H)^2 has initial rate 2 / t_H
            t_H = 2 / (-sl * np.log(10))
            tt = np.arange(res["t0"], len(m))
            a.plot(tt, (sl * res["t0"] + ic) - 2 * np.log10(1 + (tt - res["t0"]) / t_H), color=INK, lw=1.0, ls=":",
                   label="Haff law, $D=10$")
    a.set_ylim(-30, 0)
    a.set_ylabel(r"$\log_{10} T_g$")
    a.set_title("(a) Sphere, $k=0$")
    a.legend(frameon=False, loc="upper right")
    clean(a)

    b = ax[1]
    for c, f, lab in zip(PAL, (1, 4, 7, 8, 12), ("F1", "F4", "F7", "F8", "F12")):
        recs = load(key("cec", f"F{f}", 10, 120, 0.2, 0.0))
        m = median_log10(recs)
        b.plot(np.arange(len(m)), m - m[0], color=c, lw=1.8, label=lab)
    b.set_ylim(-22, 1)
    b.set_ylabel(r"$\log_{10}[T_g(t)/T_g(0)]$")
    b.set_title("(b) CEC 2022, $D=10$, $k=0.2$")
    b.legend(frameon=False, loc="lower left", ncol=2)
    clean(b)

    c = ax[2]
    for col, (lab, part, kind) in zip(PAL, (("full BNO", "model", "sphere"), ("no convection", "mech", "noconv"),
                                            ("no segregation drift", "mech", "eta0"))):
        for k, ls in ((0.0, "-"), (0.2, "--")):
            recs = load(key(part, kind, 10, 120, k))
            m = median_log10(recs)
            c.plot(np.arange(len(m)), m, color=col, lw=1.6, ls=ls, label=f"{lab}" if k == 0 else None)
    c.plot([], [], color=MUTED, ls="-", label="$k=0$")
    c.plot([], [], color=MUTED, ls="--", label="$k=0.2$")
    c.set_ylim(-30, 0)
    c.set_ylabel(r"$\log_{10} T_g$")
    c.set_title("(c) Sphere, $D=10$: mechanisms")
    c.legend(frameon=False, loc="upper right")
    clean(c)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "results", "tg_D10.png"), dpi=300)
    print("saved")


if __name__ == "__main__":
    main()
