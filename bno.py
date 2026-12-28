from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt


class BNO:
    """Brazil Nut Optimization (BNO) algorithm.

    Parameters
    ----------
    obj_func : callable
        Objective function f: R^d -> R to be minimized.
    dim : int
        Problem dimensionality d.
    lb, ub : float or array_like of shape (dim,)
        Lower/upper search-space bounds L, U.
    N : int
        Population size (number of particles).
    T : int or None
        Maximum number of iterations (None = no iteration limit).
    max_nfe : int or None
        Budget of objective-function evaluations. When given, the search
        stops as soon as the budget is spent (it is never exceeded) and the
        vibration schedule progresses with nfe / max_nfe instead of t / T.
    V0 : float
        Initial vibration amplitude.
    gamma : float
        Vibration decay exponent.
    eta : float
        Segregation coefficient.
    alpha : float
        Intruder acceleration coefficient.
    k : float
        Elimination ratio (fraction of the population replaced each
        iteration).
    beta : float
        Inertia coefficient governing the effective-mass mechanism
        (Brazil-Nut mass-inertia). beta = 0 disables the mechanism and
        reduces BNO to the base granular-segregation algorithm.
    ratchet_steps : int
        Maximum number of repetitions of a successful percolation move
        (ratchet mechanism).
    surface : float
        Fraction of the best particles forming the surface layer whose
        contact fabric shapes the percolation steps.
    fabric, convection, intruder : bool
        Switches used in the ablation study. fabric=False replaces the
        fabric-tensor percolation by an isotropic Gaussian step of the same
        total variance; convection=False / intruder=False skip Steps 7 / 8.
    callback : callable, optional
        Called as callback(t, nfe, X, F) at the end of every iteration.
    seed : int, optional
        Random seed for reproducibility.
    """

    def __init__(
        self,
        obj_func,
        dim: int,
        lb,
        ub,
        N: int = 100,
        T: int | None = 2000,
        max_nfe: int | None = None,
        V0: float = 1.2,
        gamma: float = 3.0,
        eta: float = 0.30,
        alpha: float = 0.65,
        k: float = 0.18,
        beta: float = 2.0,
        ratchet_steps: int = 3,
        surface: float = 0.2,
        seed: int | None = None,
        fabric: bool = True,
        convection: bool = True,
        intruder: bool = True,
        callback=None,
        percolation_center: str = "grain",
        convection_mode: str = "plane",
    ):
        self.f = obj_func
        self.d = dim
        self.L = np.full(dim, lb, dtype=float) if np.isscalar(lb) else np.asarray(lb, dtype=float)
        self.U = np.full(dim, ub, dtype=float) if np.isscalar(ub) else np.asarray(ub, dtype=float)
        if T is None and max_nfe is None:
            raise ValueError("give at least one of T and max_nfe")
        self.N, self.T, self.max_nfe = N, T, max_nfe
        self.V0, self.gamma = V0, gamma
        self.eta, self.alpha = eta, alpha
        self.k = k
        self.beta = beta
        self.ratchet_steps = ratchet_steps
        self.surface = surface
        self.fabric, self.convection, self.intruder = fabric, convection, intruder
        self.callback = callback
        # variants for the component study (defaults = BNO as published):
        # percolation_center="centroid" samples around the surface centroid (EDA/EMNA-style) instead of each grain;
        # convection_mode="sphere" relocates a grain to a uniformly random direction at the same distance from x_best
        self.percolation_center, self.convection_mode = percolation_center, convection_mode
        self.rng = np.random.default_rng(seed)

        self.history: list[float] = []   # F_best per iteration
        self.nfe_history: list[int] = []  # evaluations used up to each iteration
        self.nfe = 0

    # ------------------------------------------------------------------ #
    def _evaluate(self, X: np.ndarray) -> np.ndarray:
        """Evaluate the rows of X; rows beyond the remaining budget get +inf."""
        n = len(X)
        if self.max_nfe is not None:
            n = max(0, min(n, self.max_nfe - self.nfe))
        F = np.full(len(X), np.inf)
        F[:n] = [self.f(row) for row in X[:n]]
        self.nfe += n
        return F

    def _budget_spent(self) -> bool:
        return self.max_nfe is not None and self.nfe >= self.max_nfe

    def _clip(self, X: np.ndarray) -> np.ndarray:
        return np.clip(X, self.L, self.U)

    # ------------------------------------------------------------------ #
    def optimize(self, verbose: bool = False):
        """Run the BNO search loop.

        Returns
        -------
        x_best : ndarray of shape (dim,)
            Best solution found.
        F_best : float
            Best objective value found.
        history : list of float
            F_best recorded at every iteration (for convergence plots).
        """
        rng, N, d, L, U = self.rng, self.N, self.d, self.L, self.U
        self.nfe = 0

        # ---- Step 1: Initialization -----------------------------------
        X = L + rng.random((N, d)) * (U - L)
        F = self._evaluate(X)
        best_idx = np.argmin(F)
        x_best, F_best = X[best_idx].copy(), F[best_idx]
        self.history = [F_best]
        self.nfe_history = [self.nfe]

        t = 0
        while (self.T is None or t < self.T) and not self._budget_spent():
            # ---- Step 2: Adaptive Vibration -----------------------------
            progress = self.nfe / self.max_nfe if self.max_nfe is not None else t / self.T
            V_t = self.V0 * (1 - progress) ** self.gamma

            # ---- Step 3: Fabric-tensor Percolation (greedy accept) --------
            # Analogue of the fabric tensor of a granular packing: the second
            # moment Sigma = (1/m) sum_j c_j c_j^T of the vectors c_j from the
            # surface grains to their centroid (Sigma = tr(Sigma) * F_hat, with
            # F_hat a length-weighted fabric tensor of the directions c_j/|c_j|).
            # Every grain makes a Gaussian step with covariance Sigma; the
            # move m^{-1/2} sum_j z_j c_j has covariance exactly Sigma.
            surface = np.argsort(F)[:max(2, int(self.surface * N))]
            contacts = X[surface] - X[surface].mean(axis=0)
            m = len(surface)
            if self.fabric:
                move = rng.standard_normal((N, m)) @ contacts / np.sqrt(m)
            else:   # isotropic step with the same total variance (trace of the fabric)
                move = rng.standard_normal((N, d)) * np.sqrt(np.sum(contacts ** 2) / (m * d))
            base = X if self.percolation_center == "grain" else X[surface].mean(axis=0)
            X_cand = self._clip(base + move)
            F_cand = self._evaluate(X_cand)
            better = F_cand < F
            move = X_cand - X
            X[better], F[better] = X_cand[better], F_cand[better]

            # ---- Step 4: Ratchet (Rosato et al. 1987) --------------------
            # Small grains fill the void left under a grain that has moved,
            # so a successful move cannot be undone and is repeated while it
            # keeps improving the objective.
            active = np.where(better)[0]
            for _ in range(self.ratchet_steps):
                if active.size == 0:
                    break
                X_r = self._clip(X[active] + move[active])
                F_r = self._evaluate(X_r)
                gain = F_r < F[active]
                X[active[gain]], F[active[gain]] = X_r[gain], F_r[gain]
                active = active[gain]

            # ---- Step 5: Effective Mass Assignment (Brazil-Nut inertia) -
            ranks = np.argsort(np.argsort(F)) + 1          # rank 1 = best
            d_i = (ranks - 1) / (N - 1) if N > 1 else np.zeros(N)
            m_i = 1.0 + self.beta * (1.0 - d_i)             # good -> heavy
            inv_m = (1.0 / m_i)[:, None]

            # ---- Step 6: Fitness-based Segregation (mass-scaled) --------
            # Eq. (S8): step coefficient eta*d_i/m_i -> 0 at the surface, eta at the deepest layer
            # (eta = 0 switches the drift off; then X is unchanged and is not re-evaluated)
            if self.eta > 0:
                X = self._clip(X + inv_m * self.eta * d_i[:, None] * (x_best - X))
                F = self._evaluate(X)

            # ---- Step 7: Convection Cells (greedy accept) ----------------
            # Each grain circulates around the surface point x_best inside a
            # randomly oriented convection roll (the plane of two coordinates
            # p, q); the roll keeps the distance to x_best and only changes
            # direction. The phase of each grain on its roll is uniform.
            if self.convection and self.convection_mode == "sphere":
                Y = X - x_best
                u = rng.standard_normal((N, d))
                u /= np.linalg.norm(u, axis=1, keepdims=True)
                X_cand = self._clip(x_best + np.linalg.norm(Y, axis=1, keepdims=True) * u)
                F_cand = self._evaluate(X_cand)
                better = F_cand < F
                X[better], F[better] = X_cand[better], F_cand[better]
            elif self.convection:
                p = rng.integers(0, d, N)
                q = (p + rng.integers(1, d, N)) % d if d > 1 else p
                theta = np.pi * rng.uniform(-1.0, 1.0, N)
                Y = X - x_best
                Z = Y.copy()
                idx = np.arange(N)
                Z[idx, p] = np.cos(theta) * Y[idx, p] - np.sin(theta) * Y[idx, q]
                Z[idx, q] = np.sin(theta) * Y[idx, p] + np.cos(theta) * Y[idx, q]
                X_cand = self._clip(x_best + Z)
                F_cand = self._evaluate(X_cand)
                better = F_cand < F
                X[better], F[better] = X_cand[better], F_cand[better]

            finite = F[np.isfinite(F)]   # +inf only appears once the budget is spent
            mu_F, sigma_F = (finite.mean(), finite.std()) if finite.size else (np.inf, 0.0)

            # ---- Step 8: Intruder Dynamics (mass-scaled) -----------------
            intruder_mask = F < (mu_F - 2 * sigma_F)
            if self.intruder and np.any(intruder_mask):
                r2 = rng.random((N, d))
                move = inv_m * self.alpha * V_t * r2 * (x_best - X)
                X[intruder_mask] = self._clip(X[intruder_mask] + move[intruder_mask])
                F[intruder_mask] = self._evaluate(X[intruder_mask])

            # ---- Step 9: Elimination & Renewal ---------------------------
            E = int(np.floor(self.k * N))
            self.renewed = np.empty(0, dtype=int)      # indices of the renewed grains (diagnostics only)
            if E > 0:
                worst_idx = np.argsort(F)[-E:]
                self.renewed = worst_idx
                X[worst_idx] = L + rng.random((E, d)) * (U - L)
                F[worst_idx] = self._evaluate(X[worst_idx])

            # ---- update global best --------------------------------------
            gen_best = np.argmin(F)
            if F[gen_best] < F_best:
                F_best, x_best = F[gen_best], X[gen_best].copy()
            self.history.append(F_best)
            self.nfe_history.append(self.nfe)
            t += 1
            if self.callback is not None:
                self.callback(t, self.nfe, X, F)

            if verbose and t % 100 == 0:
                print(f"[t={t:5d}, nfe={self.nfe}] F_best = {F_best:.6e}")

        return x_best, F_best, self.history


# ============================ BENCHMARK FUNCTIONS ==========================
def sphere(x: np.ndarray) -> float:
    """Sphere function. Search range: [-5.12, 5.12]^d. Global min: f(0)=0."""
    return float(np.sum(x ** 2))


def rastrigin(x: np.ndarray, A: float = 10.0) -> float:
    """Rastrigin function. Search range: [-5.12, 5.12]^d. Global min: f(0)=0."""
    return float(A * len(x) + np.sum(x ** 2 - A * np.cos(2 * np.pi * x)))


def rosenbrock(x: np.ndarray) -> float:
    """Rosenbrock function. Search range: [-2.048, 2.048]^d. Global min: f(1,...,1)=0."""
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (x[:-1] - 1) ** 2))


# =============================== DEMO ======================================

# Dimension-specific recommended parameters (see accompanying paper draft)
BEST_PARAMS = {
    2:  dict(N=80,  V0=1.0, gamma=2.5, eta=0.35, alpha=0.70,
             k=0.15, beta=2.0),
    5:  dict(N=120, V0=1.2, gamma=3.0, eta=0.25, alpha=0.60,
             k=0.20, beta=2.0),
    10: dict(N=120, V0=1.2, gamma=3.0, eta=0.25, alpha=0.60,
             k=0.20, beta=2.0),
}

benchmarks = {
    "Sphere":     dict(func=sphere,     lb=-5.12,  ub=5.12),
    "Rastrigin":  dict(func=rastrigin,  lb=-5.12,  ub=5.12),
    "Rosenbrock": dict(func=rosenbrock, lb=-2.048, ub=2.048),
}

# Experimental protocol (Table S8 of the paper)
NFE_PER_DIM = 10_000  # evaluation budget = NFE_PER_DIM * D (CEC convention)
N_RUNS = 30           # independent runs per configuration, seeds 0..N_RUNS-1
PLOT_FLOOR = 1e-30    # values below this are drawn at the floor on log axes (e.g. exact zeros)
GRID_POINTS = 201     # NFE grid on which convergence curves are averaged


if __name__ == "__main__":
    import csv
    import os

    out_dir = "results"
    os.makedirs(out_dir, exist_ok=True)

    raw_rows, summary_rows, curves = [], [], {}
    for dim, params in BEST_PARAMS.items():
        max_nfe = NFE_PER_DIM * dim
        grid = np.linspace(0, max_nfe, GRID_POINTS)
        for name, cfg in benchmarks.items():
            finals, iters, nfes, hists = [], [], [], []
            for seed in range(N_RUNS):
                opt = BNO(obj_func=cfg["func"], dim=dim, lb=cfg["lb"], ub=cfg["ub"],
                          T=None, max_nfe=max_nfe, seed=seed, **params)
                _, F_best, hist = opt.optimize()
                finals.append(F_best)
                iters.append(len(hist) - 1)
                nfes.append(opt.nfe)
                # F_best after the last iteration that ended within each grid budget
                pos = np.searchsorted(opt.nfe_history, grid, side="right") - 1
                hists.append(np.asarray(hist)[np.maximum(pos, 0)])
                raw_rows.append((dim, name, seed, F_best, len(hist) - 1, opt.nfe))

            v = np.array(finals)
            summary_rows.append((dim, name, v.min(), v.mean(), v.std(ddof=1),
                                 np.median(v), v.max(), np.mean(iters), np.mean(nfes)))
            curves[(dim, name)] = np.array(hists)
            print(f"{dim:>2d}D {name:<11s} best={v.min():.3e} mean={v.mean():.3e} "
                  f"std={v.std(ddof=1):.3e} median={np.median(v):.3e} worst={v.max():.3e}", flush=True)

    # ---- Tables ---------------------------------------------------------------
    with open(os.path.join(out_dir, "bno_runs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dim", "function", "seed", "F_best", "iterations", "NFE"])
        w.writerows(raw_rows)

    header = ["dim", "function", "best", "mean", "std", "median", "worst",
              "mean_iterations", "mean_NFE"]
    with open(os.path.join(out_dir, "bno_summary.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(summary_rows)

    print(f"\n{'dim':>3s} | {'function':>10s} | {'best':>10s} | {'mean':>10s} | {'std':>10s} | "
          f"{'median':>10s} | {'worst':>10s} | {'iter':>6s} | {'NFE':>7s}")
    print("-" * 100)
    for dim, name, b, m, s, med, wst, it, nfe in summary_rows:
        print(f"{dim:>3d} | {name:>10s} | {b:>10.3e} | {m:>10.3e} | {s:>10.3e} | "
              f"{med:>10.3e} | {wst:>10.3e} | {it:>6.0f} | {nfe:>7.0f}")

    np.savez(os.path.join(out_dir, "bno_curves.npz"),
             **{f"D{dim}_{name}": H for (dim, name), H in curves.items()})

    # ---- Figure: convergence (median and interquartile range over runs) -------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, dim in zip(axes, BEST_PARAMS):
        grid = np.linspace(0, NFE_PER_DIM * dim, GRID_POINTS)
        for name in benchmarks:
            H = np.maximum(curves[(dim, name)], PLOT_FLOOR)
            q1, med, q3 = np.percentile(H, [25, 50, 75], axis=0)
            line, = ax.plot(grid, med, label=name, linewidth=1.6)
            ax.fill_between(grid, q1, q3, color=line.get_color(), alpha=0.2)
        ax.set_yscale("log")
        ax.set_ylim(bottom=PLOT_FLOOR / 10)
        ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
        ax.set_xlabel("Function evaluations (NFE)")
        ax.set_ylabel("$F_{best}$")
        ax.set_title(f"D = {dim}")
        ax.legend()
        ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "bno_convergence.png"), dpi=300)

    # ---- Figure: distribution of final values over runs ------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, dim in zip(axes, BEST_PARAMS):
        data = [np.maximum(curves[(dim, name)][:, -1], PLOT_FLOOR) for name in benchmarks]
        ax.boxplot(data)
        ax.set_xticks(range(1, len(benchmarks) + 1), list(benchmarks))
        ax.set_yscale("log")
        ax.set_ylabel("Final $F_{best}$")
        ax.set_title(f"D = {dim}")
        ax.grid(True, which="both", axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "bno_boxplot.png"), dpi=300)

    print(f"\nSaved to {out_dir}/: bno_runs.csv, bno_summary.csv, bno_curves.npz, "
          "bno_convergence.png, bno_boxplot.png")
