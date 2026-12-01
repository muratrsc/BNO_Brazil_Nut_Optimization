# cec17.transforms
# Replaces the data.pkl loader of cec2017-py (D. Tilley, MIT licence) by a loader that reads the
# official CEC 2017 input files (../official/input_data, from the competition C code
# cec17_test_func.cpp) directly. The data structures and the remaining functions are unchanged.

import os
import numpy as np

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "official", "input_data")


def _txt(name):
    return np.loadtxt(os.path.join(_DIR, name))


class _Lazy(dict):
    def __init__(self, loader):
        super().__init__()
        self._loader = loader

    def __missing__(self, key):
        self[key] = v = self._loader(key)
        return v


def _rot(nx):        # (20, nx, nx): rotation matrices of f1..f20 (index 0 = f1)
    return np.stack([_txt(f"M_{i}_D{nx}.txt").reshape(nx, nx) for i in range(1, 21)])


def _rot_cf(nx):     # (10, 10, nx, nx): the ten component matrices of f21..f30
    return np.stack([_txt(f"M_{i}_D{nx}.txt").reshape(-1, nx, nx)[:10] for i in range(21, 31)])


def _shuf(nx):       # (10, nx): permutations of f11..f20, 0-indexed
    return np.stack([_txt(f"shuffle_data_{i}_D{nx}.txt").astype(int).ravel()[:nx] - 1 for i in range(11, 21)])


def _shuf_cf(nx):    # (2, 10, nx): permutations of f29, f30, 0-indexed
    return np.stack([_txt(f"shuffle_data_{i}_D{nx}.txt").astype(int).ravel()[:10 * nx].reshape(10, nx) - 1
                     for i in (29, 30)])


rotations = _Lazy(_rot)
rotations_cf = _Lazy(_rot_cf)
shuffles = _Lazy(_shuf)
shuffles_cf = _Lazy(_shuf_cf)
# (20, 100) shift vectors of f1..f20 and (10, 10, 100) component shifts of f21..f30
shifts = np.stack([_txt(f"shift_data_{i}.txt").ravel()[:100] for i in range(1, 21)])
shifts_cf = np.stack([_txt(f"shift_data_{i}.txt").reshape(-1, 100)[:10] for i in range(21, 31)])


def shift_rotate(x: np.ndarray, shift: np.ndarray, rotation: np.ndarray) -> np.ndarray:
    """Shift and rotate the rows of x: (M, N) -> (M, N), z = M (x - o)."""
    return (x - shift[None, :]) @ rotation.T


def shuffle_and_partition(x, shuffle, partitions):
    """Apply the permutation to the columns of x, then split them by the given proportions
    (ceil for all but the last group, as in the C code)."""
    nx = x.shape[1]
    xs = x[:, shuffle[:nx]]
    parts = []
    start, end = 0, 0
    for p in partitions[:-1]:
        end = start + int(np.ceil(p * nx))
        parts.append(xs[:, start:end])
        start = end
    parts.append(xs[:, end:])
    return parts
