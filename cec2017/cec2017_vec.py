"""
CEC 2017 bound-constrained benchmark (F1, F3-F30; F2 is excluded as in the official competition),
vectorised. Functions: cec17/ (cec2017-py by D. Tilley, MIT licence, which follows the official C
code cec17_test_func.cpp), data: the official input files in official/input_data, loaded by
cec17/transforms.py. Interface as cec2022_vec.CEC2022.

    python cec2017_vec.py      # self-test: f(x*) - bias on all functions, D = 10 and 30
"""
from __future__ import annotations
import numpy as np

from cec17 import simple, hybrid, composition, transforms

FUNCS = {**{i + 1: f for i, f in enumerate(simple.all_functions)},
         **{i + 11: f for i, f in enumerate(hybrid.all_functions)},
         **{i + 21: f for i, f in enumerate(composition.all_functions)}}
FIDS = [1] + list(range(3, 31))


class CEC2017:
    LB, UB = -100.0, 100.0

    def __init__(self, fid: int, D: int):
        if D not in (10, 30):
            raise ValueError("data files are provided for D = 10 and 30 only")
        self.fid, self.D = fid, D
        self.bias = 100.0 * fid
        self._f = FUNCS[fid]
        self.shift = (transforms.shifts[fid - 1] if fid <= 20 else transforms.shifts_cf[fid - 21][0])[:D]

    def __call__(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            return np.asarray(self._f(X), dtype=float)


if __name__ == "__main__":
    for D in (10, 30):
        for fid in FIDS:
            p = CEC2017(fid, D)
            o = p.shift[None, :]
            r = np.random.default_rng(fid).uniform(-100, 100, (5, D))
            v = p(np.vstack([o, r]))
            assert np.all(np.isfinite(v)) and v.shape == (6,)
            print(f"D={D} F{fid:2d}  f(o)-bias = {v[0] - p.bias: .3e}   min random = {v[1:].min() - p.bias:.3e}")
