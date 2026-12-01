"""
Population-vectorised CEC 2022 benchmark functions.

The formulas reproduce the implementation of the opfunu library (v1.0.1,
module opfunu.cec_based.cec2022) exactly, including the shift vectors,
rotation matrices and shuffle data shipped with opfunu, but evaluate a whole
population X of shape (N, D) in one call. Equivalence with opfunu is checked
by `python cec2022_vec.py`.

Note: opfunu differs from the official CEC 2022 C code in some details
(e.g. the Zakharov weights and the shift used inside composition
components), so absolute errors are not comparable with published CEC 2022
competition tables; all algorithms in this study use the same functions.
"""
from __future__ import annotations
import numpy as np
import opfunu


# ----------------------------------------------------------------- basics --
def zakharov(X):
    t = np.sum(0.5 * X, axis=1)
    return np.sum(X ** 2, axis=1) + t ** 2 + t ** 4


def rosenbrock(X, shift=0.0):
    X = X + shift
    return np.sum(100 * (X[:, :-1] ** 2 - X[:, 1:]) ** 2 + (X[:, :-1] - 1) ** 2, axis=1)


def rotated_expanded_schaffer(X):
    s = X ** 2 + np.roll(X, -1, axis=1) ** 2
    return np.sum(0.5 + (np.sin(np.sqrt(s)) ** 2 - 0.5) / (1 + 0.001 * s) ** 2, axis=1)


def _rounder(X, cond):
    t = 2 * X
    dec, inter = np.modf(t)
    t = np.where(t <= 0.0, inter - (dec >= 0.5), t)
    t = np.where(dec < 0.5, inter, t)
    t = np.where(dec >= 0.5, inter + 1, t)
    return np.where(cond < 0.5, X, t / 2)


def rastrigin(X):
    return np.sum(X ** 2 - 10 * np.cos(2 * np.pi * X) + 10, axis=1)


def non_continuous_rastrigin(X):
    # opfunu evaluates Rastrigin on column_stack((y, roll(y))) -> twice the sum
    return 2 * rastrigin(_rounder(X, np.abs(X)))


def levy(X, shift=0.0):
    W = 1.0 + (X + shift - 1.0) / 4
    t1 = np.sin(np.pi * W[:, 0]) ** 2 + (W[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * W[:, -1]) ** 2)
    t2 = np.sum((W[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * W[:, :-1] + 1) ** 2), axis=1)
    return t1 + t2


def bent_cigar(X):
    return X[:, 0] ** 2 + 1e6 * np.sum(X[:, 1:] ** 2, axis=1)


def hgbat(X, shift=0.0):
    X = X + shift
    n = X.shape[1]
    t1, t2 = np.sum(X, axis=1), np.sum(X ** 2, axis=1)
    return np.abs(t2 ** 2 - t1 ** 2) ** 0.5 + (0.5 * t2 + t1) / n + 0.5


_POW2 = 2.0 ** np.arange(1, 33)


def katsuura(X):
    n = X.shape[1]
    Y = X[:, :, None] * _POW2
    T = np.sum(np.abs(Y - np.round(Y)) / _POW2, axis=2)
    idx = np.arange(1, n + 1)
    prod = np.prod((1 + idx * T) ** (10.0 / n ** 1.2), axis=1)
    return (prod - 1) * 10 / n ** 2


def ackley(X):
    n = X.shape[1]
    t1, t2 = np.sum(X ** 2, axis=1), np.sum(np.cos(2 * np.pi * X), axis=1)
    return -20 * np.exp(-0.2 * np.sqrt(t1 / n)) - np.exp(t2 / n) + 20 + np.e


def modified_schwefel(X):
    Z = X + 4.209687462275036e+002
    n = Z.shape[1]
    m = np.fmod(np.abs(Z), 500)
    hi = -((500.0 + m) * np.sin(np.sqrt(500.0 - m)) - ((Z - 500.0) / 100.) ** 2 / n)
    lo = -((-500.0 + m) * np.sin(np.sqrt(500.0 - m)) - ((Z + 500.0) / 100.) ** 2 / n)
    mid = -(Z * np.sin(np.sqrt(np.abs(Z))))
    fx = np.where(Z > 500, hi, np.where(Z < -500, lo, mid))
    return np.sum(fx, axis=1) + 4.189828872724338e+002 * n


def schaffer_f7(X):
    n = X.shape[1]
    t = X[:, :-1] ** 2 + X[:, 1:] ** 2
    r = np.sum(np.sqrt(t) * (np.sin(50. * t ** 0.2) + 1), axis=1)
    return (r / (n - 1)) ** 2


def happy_cat(X, shift=0.0):
    Z = X + shift
    n = Z.shape[1]
    t1, t2 = np.sum(Z, axis=1), np.sum(Z ** 2, axis=1)
    return np.abs(t2 - n) ** 0.25 + (0.5 * t2 + t1) / n + 0.5


def grie_rosen(X):
    Z = X + 1.0
    Zn = np.roll(Z, -1, axis=1)          # last term pairs z_D with z_1
    temp = 100.0 * (Z ** 2 - Zn) ** 2 + (Z - 1.0) ** 2
    return np.sum(temp ** 2 / 4000.0 - np.cos(temp) + 1.0, axis=1)


def elliptic(X):
    n = X.shape[1]
    return np.sum(10 ** (6.0 * np.arange(n) / (n - 1)) * X ** 2, axis=1)


def discus(X):
    return 1e6 * X[:, 0] ** 2 + np.sum(X[:, 1:] ** 2, axis=1)


def griewank(X):
    idx = np.arange(1, X.shape[1] + 1)
    return np.sum(X ** 2, axis=1) / 4000 - np.prod(np.cos(X / np.sqrt(idx)), axis=1) + 1


def weight(Xd, delta):
    n = Xd.shape[1]
    t = np.sum(Xd ** 2, axis=1)
    with np.errstate(divide="ignore"):
        w = np.sqrt(1.0 / t) * np.exp(-t / (2 * n * delta ** 2))
    return np.where(t != 0, w, 1e99)


# -------------------------------------------------------------- problems --
class CEC2022:
    """Function `fid` (1..12) of CEC 2022 in dimension D (10 or 20)."""

    LB, UB = -100.0, 100.0

    def __init__(self, fid: int, D: int):
        self.fid, self.D = fid, D
        self.ref = getattr(opfunu.cec_based, f"F{fid}2022")(ndim=D)
        r = self.ref
        self.bias = r.f_bias
        self.shift, self.M = r.f_shift, r.f_matrix
        if 6 <= fid <= 8:
            self.perm = np.concatenate([getattr(r, f"idx{k}") for k in range(1, 7) if hasattr(r, f"idx{k}")])
            self.cuts = [getattr(r, f"n{k}") for k in range(1, 6) if hasattr(r, f"n{k}")]

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(X)
        f, D, o, M = self.fid, self.D, self.shift, self.M
        if f == 1:
            return zakharov((X - o) @ M.T) + self.bias
        if f == 2:
            return rosenbrock((2.048 * (X - o) / 100) @ M.T + 1) + self.bias
        if f == 3:
            return rotated_expanded_schaffer((0.5 * (X - o) / 100) @ M.T) + self.bias
        if f == 4:
            return non_continuous_rastrigin((5.12 * (X - o) / 100) @ M.T) + self.bias
        if f == 5:
            return levy((5.12 * (X - o) / 100) @ M.T, shift=1.0) + self.bias
        if 6 <= f <= 8:
            Z = ((X - o)[:, self.perm]) @ M.T
            s = np.split(Z, self.cuts, axis=1)
            if f == 6:
                g = bent_cigar(s[0]) + hgbat(s[1], -1.0) + rastrigin(s[2])
            elif f == 7:
                g = (hgbat(s[0], -1.0) + katsuura(s[1]) + ackley(s[2]) + rastrigin(s[3])
                     + modified_schwefel(s[4]) + schaffer_f7(s[5]))
            else:
                g = (katsuura(s[0]) + happy_cat(s[1], -1.0) + grie_rosen(s[2])
                     + modified_schwefel(s[3]) + ackley(s[4]))
            return g + self.bias
        return self._composition(X)

    def _composition(self, X):
        f, D, O, M = self.fid, self.D, self.shift, self.M
        B = lambda k: M[k * D:(k + 1) * D, :]
        d0 = X - O[0]                      # opfunu centres every component on o_1
        if f == 9:
            deltas, lam, bias = [10, 20, 30, 40, 50], [1, 1e-6, 1e-6, 1e-6, 1e-6], [0, 200, 300, 100, 400]
            g = [rosenbrock((2.048 * d0 / 100) @ B(0).T + 1), elliptic(d0 @ B(1).T),
                 bent_cigar(d0 @ B(2).T), discus(d0 @ B(3).T), elliptic(d0 @ B(4).T)]
        elif f == 10:
            deltas, lam, bias = [20, 10, 10], [1, 1, 1], [0, 200, 100]
            g = [modified_schwefel((10.0 * d0) @ B(0).T), rastrigin((5.12 / 100 * d0) @ B(1).T),
                 hgbat((5 / 100 * d0) @ B(2).T, -1.0)]
        elif f == 11:
            deltas, lam, bias = [20, 20, 30, 30, 20], [1e-26, 10, 1e-6, 10, 5e-4], [0, 200, 300, 400, 200]
            g = [rotated_expanded_schaffer((0.5 * d0 / 100) @ B(0).T), modified_schwefel((10.0 * d0) @ B(1).T),
                 griewank((6.0 * d0) @ B(2).T), rosenbrock((2.048 * d0 / 100) @ B(3).T),
                 rastrigin(d0 @ B(4).T)]
        else:
            deltas, lam, bias = [10, 20, 30, 40, 50, 60], [10, 10, 2.5, 1e-26, 1e-6, 5e-4], [0, 300, 500, 100, 400, 200]
            g = [hgbat((5. * d0 / 100) @ B(0).T, -1.0), rastrigin((5.12 * d0 / 100) @ B(1).T),
                 modified_schwefel((10.0 * d0) @ B(2).T), bent_cigar(d0 @ B(3).T),
                 elliptic(d0 @ B(4).T), rotated_expanded_schaffer(d0 @ B(5).T)]
        G = np.stack([l * gi + b for l, gi, b in zip(lam, g, bias)], axis=1)
        W = np.stack([weight(X - O[k], dk) for k, dk in enumerate(deltas)], axis=1)
        W = W / W.sum(axis=1, keepdims=True)
        return np.sum(W * G, axis=1) + self.bias


# ------------------------------------------------------------- self-test --
if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(1)
    worst = 0.0
    for D in (10, 20):
        for fid in range(1, 13):
            P = CEC2022(fid, D)
            X = np.vstack([rng.uniform(-100, 100, (300, D)),
                           P.ref.x_global + rng.normal(0, 1e-3, (50, D)),
                           P.ref.x_global + rng.normal(0, 1.0, (50, D)),
                           P.ref.x_global[None, :]])
            mine = P(X)
            ref = np.array([P.ref.evaluate(x) for x in X])
            rel = np.max(np.abs(mine - ref) / np.maximum(1.0, np.abs(ref)))
            worst = max(worst, rel)
            print(f"D={D:2d} F{fid:<2d} max rel. diff = {rel:.2e}   f(x*) - bias = {P(P.ref.x_global)[0] - P.bias:.2e}")
    print("worst relative difference:", worst)
