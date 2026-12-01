"""
Population-vectorised CEC 2022 benchmark functions, following the OFFICIAL reference code
(CEC2022/C-Code/cec22_test_func.cpp, Kumar et al. 2021) and its official data files
(CEC2022/C-Code/input_data). A whole population X of shape (N, D) is evaluated in one call.

The official code is reproduced as it is, including three properties in which it departs from the
technical report:
  * F3 evaluates Schaffer's F7 on the shifted but UNROTATED point (schaffer_F7_func reads the global
    buffer y, which holds the shifted vector, and ignores the rotated z);
  * in F4 the rounding step of the non-continuous Rastrigin function is overwritten by the subsequent
    shift-and-rotate, so F4 is the shifted and rotated Rastrigin function;
  * the Schaffer F7 component of the hybrid function F7 reads the first n_6 coordinates of the
    shuffled vector y instead of its last segment.
Equivalence with the official Python port (Python-CEC2022/Python/CEC2022.py, which reproduces the C
code including these properties) is checked by `python cec2022_vec.py`.

The previous implementation, which followed the opfunu library, is kept in cec2022_opfunu.py.
"""
from __future__ import annotations
import os
import numpy as np

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "CEC2022", "C-Code", "input_data")
E_ = 2.7182818284590452353602874713526625
PI = 3.1415926535897932384626433832795029
INF = 1.0e99
BIAS = {1: 300., 2: 400., 3: 600., 4: 800., 5: 900., 6: 1800., 7: 2000., 8: 2200.,
        9: 2300., 10: 2400., 11: 2600., 12: 2700.}


def sr(X, o, M, rate, s=True, r=True):
    """official sr_func: shift, scale (sh_rate), rotate (z = M y)"""
    Y = (X - o) * rate if s else X * rate
    return (Y @ M.T if r else Y), Y


# ---------------------------------------------------------- base functions on already transformed z --
def _ellips(Z):
    n = Z.shape[1]
    return np.sum(10.0 ** (6.0 * np.arange(n) / (n - 1)) * Z ** 2, axis=1)


def _bent_cigar(Z):
    return Z[:, 0] ** 2 + 1e6 * np.sum(Z[:, 1:] ** 2, axis=1)


def _discus(Z):
    return 1e6 * Z[:, 0] ** 2 + np.sum(Z[:, 1:] ** 2, axis=1)


def _rosenbrock(Z):
    Z = Z + 1.0
    return np.sum(100.0 * (Z[:, :-1] ** 2 - Z[:, 1:]) ** 2 + (Z[:, :-1] - 1.0) ** 2, axis=1)


def _ackley(Z):
    n = Z.shape[1]
    s1 = -0.2 * np.sqrt(np.sum(Z ** 2, axis=1) / n)
    s2 = np.sum(np.cos(2.0 * PI * Z), axis=1) / n
    return E_ - 20.0 * np.exp(s1) - np.exp(s2) + 20.0


def _griewank(Z):
    i = np.arange(1, Z.shape[1] + 1)
    return 1.0 + np.sum(Z ** 2, axis=1) / 4000.0 - np.prod(np.cos(Z / np.sqrt(i)), axis=1)


def _rastrigin(Z):
    return np.sum(Z ** 2 - 10.0 * np.cos(2.0 * PI * Z) + 10.0, axis=1)


def _schwefel(Z):
    n = Z.shape[1]
    Z = Z + 4.209687462275036e+002
    with np.errstate(invalid="ignore"):
        m = np.fmod(Z, 500.0)
        ma = np.fmod(np.abs(Z), 500.0)
        hi = -(500.0 - m) * np.sin(np.sqrt(500.0 - m)) + ((Z - 500.0) / 100.0) ** 2 / n
        lo = -(-500.0 + ma) * np.sin(np.sqrt(500.0 - ma)) + ((Z + 500.0) / 100.0) ** 2 / n
        mid = -Z * np.sin(np.sqrt(np.abs(Z)))
    f = np.where(Z > 500, hi, np.where(Z < -500, lo, mid))
    return np.sum(f, axis=1) + 4.189828872724338e+002 * n


def _grie_rosen(Z):
    Z = Z + 1.0
    Zn = np.roll(Z, -1, axis=1)
    t = 100.0 * (Z ** 2 - Zn) ** 2 + (Z - 1.0) ** 2
    return np.sum(t * t / 4000.0 - np.cos(t) + 1.0, axis=1)


def _escaffer6(Z):
    s = Z ** 2 + np.roll(Z, -1, axis=1) ** 2
    t1 = np.sin(np.sqrt(s)) ** 2
    t2 = 1.0 + 0.001 * s
    return np.sum(0.5 + (t1 - 0.5) / (t2 * t2), axis=1)


def _happycat(Z):
    n = Z.shape[1]
    Z = Z - 1.0
    r2, sz = np.sum(Z ** 2, axis=1), np.sum(Z, axis=1)
    return np.abs(r2 - n) ** 0.25 + (0.5 * r2 + sz) / n + 0.5


def _hgbat(Z):
    n = Z.shape[1]
    Z = Z - 1.0
    r2, sz = np.sum(Z ** 2, axis=1), np.sum(Z, axis=1)
    return np.abs(r2 ** 2 - sz ** 2) ** 0.5 + (0.5 * r2 + sz) / n + 0.5


def _schaffer_f7(Y):
    """official schaffer_F7_func, evaluated on the buffer y (see module docstring)"""
    n = Y.shape[1]
    z = np.sqrt(Y[:, :-1] ** 2 + Y[:, 1:] ** 2)
    t = np.sin(50.0 * z ** 0.2)
    f = np.sum(np.sqrt(z) + np.sqrt(z) * t * t, axis=1)
    return f * f / (n - 1) / (n - 1)


def _levy(Z):
    W = 1.0 + Z / 4.0
    t1 = np.sin(PI * W[:, 0]) ** 2
    t3 = (W[:, -1] - 1) ** 2 * (1 + np.sin(2 * PI * W[:, -1]) ** 2)
    s = np.sum((W[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(PI * W[:, :-1] + 1) ** 2), axis=1)
    return t1 + s + t3


def _zakharov(Z):
    i = np.arange(1, Z.shape[1] + 1)
    s1 = np.sum(Z ** 2, axis=1)
    s2 = np.sum(0.5 * i * Z, axis=1)
    return s1 + s2 ** 2 + s2 ** 4


_POW2 = 2.0 ** np.arange(1, 33)


def _katsuura(Z):
    n = Z.shape[1]
    T = Z[:, :, None] * _POW2
    T = np.sum(np.abs(T - np.floor(T + 0.5)) / _POW2, axis=2)
    i = np.arange(1, n + 1)
    f = np.prod((1.0 + i * T) ** (10.0 / n ** 1.2), axis=1)
    c = 10.0 / n / n
    return f * c - c


# shrink rates (sh_rate) of the official functions
RATE = {"ellips": 1.0, "bent": 1.0, "discus": 1.0, "rosen": 2.048 / 100.0, "ackley": 1.0, "griewank": 600.0 / 100.0,
        "rastrigin": 5.12 / 100.0, "schwefel": 1000.0 / 100.0, "grie_rosen": 5.0 / 100.0, "escaffer6": 1.0,
        "happycat": 5.0 / 100.0, "hgbat": 5.0 / 100.0, "katsuura": 5.0 / 100.0}
BASE = {"ellips": _ellips, "bent": _bent_cigar, "discus": _discus, "rosen": _rosenbrock, "ackley": _ackley,
        "griewank": _griewank, "rastrigin": _rastrigin, "schwefel": _schwefel, "grie_rosen": _grie_rosen,
        "escaffer6": _escaffer6, "happycat": _happycat, "hgbat": _hgbat, "katsuura": _katsuura}


def _hybrid_sizes(nx, Gp):
    g = [int(np.ceil(p * nx)) for p in Gp[:-1]]
    return g + [nx - sum(g)]


HYBRID = {6: ([0.4, 0.4, 0.2], ["bent", "hgbat", "rastrigin"]),
          7: ([0.1, 0.2, 0.2, 0.2, 0.1, 0.2], ["hgbat", "katsuura", "ackley", "rastrigin", "schwefel", "schafferF7"]),
          8: ([0.3, 0.2, 0.2, 0.1, 0.2], ["katsuura", "happycat", "grie_rosen", "schwefel", "ackley"])}
# composition: (component name, rotate flag, fit multiplier), delta, bias
COMP = {9: ([("rosen", 1, 1.0), ("ellips", 1, 1e-6), ("bent", 1, 1e-26), ("discus", 1, 1e-6), ("ellips", 0, 1e-6)],
            [10, 20, 30, 40, 50], [0, 200, 300, 100, 400]),
        10: ([("schwefel", 0, 1.0), ("rastrigin", 1, 1.0), ("hgbat", 1, 1.0)], [20, 10, 10], [0, 200, 100]),
        11: ([("escaffer6", 1, 5e-4), ("schwefel", 1, 1.0), ("griewank", 1, 10.0), ("rosen", 1, 1.0),
              ("rastrigin", 1, 10.0)], [20, 20, 30, 30, 20], [0, 200, 300, 400, 200]),
        12: ([("hgbat", 1, 10.0), ("rastrigin", 1, 10.0), ("schwefel", 1, 2.5), ("bent", 1, 1e-26),
              ("ellips", 1, 1e-6), ("escaffer6", 1, 5e-4)], [10, 20, 30, 40, 50, 60], [0, 300, 500, 100, 400, 200])}


class CEC2022:
    """Function `fid` (1..12) of CEC 2022 in dimension D (10 or 20), official definition."""

    LB, UB = -100.0, 100.0

    def __init__(self, fid: int, D: int):
        self.fid, self.D = fid, D
        self.bias = BIAS[fid]
        M = np.loadtxt(os.path.join(DATA, f"M_{fid}_D{D}.txt"))
        S = np.atleast_2d(np.loadtxt(os.path.join(DATA, f"shift_data_{fid}.txt")))
        if fid < 9:
            self.M, self.shift = M[:D, :D], S.reshape(-1)[:D]
        else:
            k = len(COMP[fid][0])
            self.M = [M[i * D:(i + 1) * D, :D] for i in range(k)]
            self.shift = np.array([S[i, :D] for i in range(k)])
        if 6 <= fid <= 8:
            self.perm = np.loadtxt(os.path.join(DATA, f"shuffle_data_{fid}_D{D}.txt")).astype(int).reshape(-1)[:D] - 1
            self.sizes = _hybrid_sizes(D, HYBRID[fid][0])
        self.x_opt = self.shift if fid < 9 else self.shift[0]

    def __call__(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        f, o, M = self.fid, self.shift, self.M
        if f == 1:
            return _zakharov(sr(X, o, M, 1.0)[0]) + self.bias
        if f == 2:
            return _rosenbrock(sr(X, o, M, RATE["rosen"])[0]) + self.bias
        if f == 3:
            return _schaffer_f7(sr(X, o, M, 1.0)[1]) + self.bias          # unrotated buffer y
        if f == 4:
            return _rastrigin(sr(X, o, M, RATE["rastrigin"])[0]) + self.bias
        if f == 5:
            return _levy(sr(X, o, M, 1.0)[0]) + self.bias
        if 6 <= f <= 8:
            Z = sr(X, o, M, 1.0)[0]
            Yh = Z[:, self.perm]                                          # y[i] = z[S[i]-1]
            g, start = 0.0, 0
            for name, n in zip(HYBRID[f][1], self.sizes):
                if name == "schafferF7":
                    g = g + _schaffer_f7(Yh[:, :n])                       # official: reads y[0..n-1]
                else:
                    g = g + BASE[name](Yh[:, start:start + n] * RATE[name])
                start += n
            return g + self.bias
        comps, delta, bias = COMP[f]
        D = self.D
        fit, W = [], []
        for k, (name, rot, mult) in enumerate(comps):
            Z = sr(X, o[k], M[k], RATE[name], True, bool(rot))[0]
            fit.append(mult * BASE[name](Z) + bias[k])
            d2 = np.sum((X - o[k]) ** 2, axis=1)
            with np.errstate(divide="ignore", over="ignore"):
                w = np.where(d2 != 0, np.sqrt(1.0 / np.where(d2 != 0, d2, 1.0)) * np.exp(-d2 / 2.0 / D / delta[k] ** 2), INF)
            W.append(w)
        fit, W = np.stack(fit, axis=1), np.stack(W, axis=1)
        wsum = W.sum(axis=1, keepdims=True)
        allzero = (W.max(axis=1, keepdims=True) == 0)
        W = np.where(allzero, 1.0, W)
        wsum = np.where(allzero, W.shape[1], wsum)
        return np.sum(W / wsum * fit, axis=1) + self.bias


# ------------------------------------------------------------- self-test against the official Python port --
if __name__ == "__main__":
    import importlib.util
    import warnings
    warnings.filterwarnings("ignore")
    here = os.path.dirname(os.path.abspath(__file__))
    pdir = os.path.join(os.path.dirname(here), "Python-CEC2022", "Python")
    spec = importlib.util.spec_from_file_location("cec2022_official", os.path.join(pdir, "CEC2022.py"))
    off = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(off)
    os.chdir(pdir)                                   # the official port reads input_data/ relative to cwd
    rng = np.random.default_rng(1)
    worst = 0.0
    for D in (10, 20):
        for fid in range(1, 13):
            P = CEC2022(fid, D)
            X = np.vstack([rng.uniform(-100, 100, (60, D)),
                           P.x_opt + rng.normal(0, 1e-3, (15, D)),
                           P.x_opt + rng.normal(0, 1.0, (15, D)),
                           P.x_opt[None, :]])
            mine = P(X)
            ref = np.array([off.cec22_test_func(x.copy(), D, 1, fid)[0] for x in X])
            rel = np.max(np.abs(mine - ref) / np.maximum(1.0, np.abs(ref)))
            worst = max(worst, rel)
            print(f"D={D:2d} F{fid:<2d} max rel. diff = {rel:.2e}   f(x*) - bias = {P(P.x_opt)[0] - P.bias:.2e}", flush=True)
    print("worst relative difference:", worst)
