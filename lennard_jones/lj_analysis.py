"""
Further analysis of the Lennard-Jones experiments with local descent (run_lj_hybrid.py protocol).

    python lj_analysis.py --censored    # time-to-success analysis of the stored runs (no new runs)
    python lj_analysis.py --dynamics    # instrumented runs: BNO population on LJ19 and LJ38 and the
                                        # final structures of all methods on LJ38 (same seeds as the
                                        # main experiment, so the final energies are reproduced)
    python lj_analysis.py --plots       # figures and summary tables from both parts

Censored analysis. A run that does not reach E* within the budget is right-censored at the budget.
Per method and size: success rate, Kaplan-Meier estimate of P(T <= t), its median, the restricted
mean time to success RMST = int_0^B S(t) dt (as a fraction of the budget B), the expected running
time ERT = (sum of the calls of all runs until success or budget) / successes (Auger & Hansen 2005),
and a log-rank test of BNO against each competitor (Holm-adjusted per size).

Dynamics. Every candidate is mapped by L-BFGS-B to a local minimum (inherent structure); its energy
is the fitness. Minima are labelled by their energy rounded to 1e-3. Per iteration we record the
energies of the population, the basin entropy H_b = -sum p_k ln p_k / ln N over the occupied minima,
the fraction of surviving (not renewed) grains whose minimum changed since the previous iteration
(basin transitions), and the structural class of every minimum: the global bond-orientational order
parameter Q4 (Steinhardt et al. 1983, bonds r < 1.391) separates the fcc funnel of LJ38 (truncated
octahedron, Q4 ~ 0.19) from the icosahedral funnel (Q4 ~ 0).
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import warnings
from collections import defaultdict
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize
from scipy.special import sph_harm_y
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "cec2022"))
sys.path.insert(0, HERE)
from algorithms import BNO_PARAMS, _BNOBudget  # noqa: E402
from run_lj import LennardJones  # noqa: E402
from run_lj_hybrid import E_STAR, HYBRID, NFE_PER_DIM, POP, SUCCESS_TOL, LocalBudget, energy_grad  # noqa: E402

RES = os.path.join(HERE, "results")
RUNS = os.path.join(RES, "lj_hybrid_runs.jsonl")
DYN = os.path.join(RES, "lj_dynamics.jsonl")
ALGS8 = ["BNO", "PSO", "DE", "L-SHADE", "CMA-ES", "GWO", "GSA", "BH"]
GRID = np.linspace(0, 1, 101)
HYBRID_ONLY = False
R_BOND = 1.391


# ------------------------------------------------------------------ structure
def q_l(xyz, l=4, rc=R_BOND):
    P = xyz.reshape(-1, 3)
    d = P[:, None, :] - P[None, :, :]
    r = np.linalg.norm(d, axis=2)
    i, j = np.where((r < rc) & (r > 0))
    if len(i) == 0:
        return 0.0
    b = d[i, j]
    rr = np.linalg.norm(b, axis=1)
    theta = np.arccos(np.clip(b[:, 2] / rr, -1, 1))
    phi = np.arctan2(b[:, 1], b[:, 0])
    s = sum(abs(np.mean(sph_harm_y(l, m, theta, phi))) ** 2 for m in range(-l, l + 1))
    return float(np.sqrt(4 * np.pi / (2 * l + 1) * s))


def truncated_octahedron():
    """38-atom fcc truncated octahedron: the 38 fcc sites nearest an octahedral hole, quenched."""
    g = np.array([(x, y, z) for x in range(-4, 5) for y in range(-4, 5) for z in range(-4, 5)
                  if (x + y + z) % 2 == 0], float)
    c = np.array([1.0, 0.0, 0.0])
    P = g[np.argsort(np.linalg.norm(g - c, axis=1))[:38]] - c
    P *= 2 ** (1 / 6) / np.sqrt(2)
    res = minimize(energy_grad, P.ravel(), args=(38,), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=10_000, ftol=1e-15, gtol=1e-9))
    return res.fun, res.x


# ------------------------------------------------------------------ censored analysis
def km(times, events, grid):
    """Kaplan-Meier survival S(t) on the grid (times sorted internally)."""
    o = np.argsort(times)
    t, e = np.asarray(times)[o], np.asarray(events)[o]
    S, n, out, k = 1.0, len(t), [], 0
    steps = []
    for ti, ei in zip(t, e):
        if ei:
            S *= 1 - 1 / n
        steps.append((ti, S))
        n -= 1
    for g in grid:
        s = 1.0
        for ti, si in steps:
            if ti <= g:
                s = si
            else:
                break
        out.append(s)
    return np.array(out)


def logrank(t1, e1, t2, e2):
    t = np.concatenate([t1, t2]); e = np.concatenate([e1, e2]); g = np.r_[np.zeros(len(t1)), np.ones(len(t2))]
    O = E = V = 0.0
    for u in np.unique(t[e == 1]):
        at = t >= u
        n, n1 = at.sum(), (at & (g == 0)).sum()
        d = ((t == u) & (e == 1)).sum(); d1 = ((t == u) & (e == 1) & (g == 0)).sum()
        O += d1; E += d * n1 / n
        if n > 1:
            V += d * (n1 / n) * (1 - n1 / n) * (n - d) / (n - 1)
    if V == 0:
        return 1.0
    return float(chi2.sf((O - E) ** 2 / V, 1))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); out = np.empty_like(p); run = 0.0
    for pos, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - pos) * p[i])); out[i] = run
    return out


def censored():
    runs = defaultdict(list)
    for line in open(RUNS):
        r = json.loads(line)
        runs[(r["alg"], r["n"])].append(r)
    sizes = sorted({n for _, n in runs})
    rows, curves = [], {}
    for n in sizes:
        B = NFE_PER_DIM * 3 * n
        data = {}
        for a in ALGS8:
            rr = runs[(a, n)]
            t = np.array([r["hit_nfe"] if r["hit_nfe"] is not None else max(r["nfe"], B) for r in rr], float)
            e = np.array([r["hit_nfe"] is not None for r in rr], int)
            data[a] = (t, e)
        ps = [logrank(*data["BNO"], *data[a]) for a in ALGS8[1:]]
        ph = dict(zip(ALGS8[1:], holm(ps))); pr = dict(zip(ALGS8[1:], ps))
        for a in ALGS8:
            t, e = data[a]
            S = km(t / B, e, GRID)
            curves[(a, n)] = 1 - S
            med = GRID[np.argmax(S <= 0.5)] if (S <= 0.5).any() else np.nan
            rmst = float(np.trapezoid(S, GRID))
            ert = t.sum() / e.sum() if e.sum() else np.inf
            rows.append((n, a, int(e.sum()), med, rmst, ert, pr.get(a, np.nan), ph.get(a, np.nan)))
    with open(os.path.join(RES, "lj_time_to_success.csv"), "w") as fh:
        fh.write("n,algorithm,successes,km_median_frac,rmst_frac,ert_calls,logrank_p,logrank_p_holm\n")
        for r in rows:
            fh.write(",".join(str(x) if not isinstance(x, float) else f"{x:.6g}" for x in r) + "\n")
    np.savez(os.path.join(RES, "lj_km.npz"), grid=GRID, **{f"{a}_{n}": c for (a, n), c in curves.items()})
    print(open(os.path.join(RES, "lj_time_to_success.csv")).read())


# ------------------------------------------------------------------ instrumented runs
class TrackingBudget(LocalBudget):
    """LocalBudget that remembers the local minimum reached from every evaluated point."""

    def __init__(self, prob, max_nfe):
        super().__init__(prob, max_nfe)
        self.cache = {}
        self.best_x = None
        self.log = None

    def descend(self, x):
        E, xq = super().descend(x)
        self.cache[np.asarray(x, float).tobytes()] = (E, xq)
        if self.log is not None:
            self.log.append((self.nfe, E, xq))
        if self.best_x is None or E < self.best_E:
            self.best_E, self.best_x = E, xq.copy()
        return E, xq


def run_dyn(task):
    alg, n, run = task
    warnings.filterwarnings("ignore")
    prob = LennardJones(n)
    B = NFE_PER_DIM * prob.D
    budget = TrackingBudget(prob, B)
    rng = np.random.default_rng([39, n, run])           # seeds of run_lj_hybrid.py
    qcache = {}

    def q4(label, xq):
        if label not in qcache:
            qcache[label] = q_l(xq, 4)
        return qcache[label]

    rec = []
    if alg == "BNO":
        holder, prev = {}, {"lab": None}

        def cb(t, nfe, X, F):
            labs, Es, Qs = [], [], []
            for x in X:
                hit = budget.cache.get(np.asarray(x, float).tobytes())
                if hit is None or not np.isfinite(hit[0]):
                    labs.append(None); Es.append(np.nan); Qs.append(np.nan); continue
                lab = round(hit[0], 3)
                labs.append(lab); Es.append(hit[0]); Qs.append(q4(lab, hit[1]))
            ok = [l for l in labs if l is not None]
            _, cnt = np.unique(ok, return_counts=True)
            p = cnt / cnt.sum()
            Hb = float(-(p * np.log(p)).sum() / np.log(len(X)))
            trans = np.nan
            if prev["lab"] is not None:
                surv = np.setdiff1d(np.arange(len(X)), holder["opt"].renewed)
                ch = [labs[i] != prev["lab"][i] for i in surv if labs[i] is not None and prev["lab"][i] is not None]
                trans = float(np.mean(ch)) if ch else np.nan
            prev["lab"] = labs
            rec.append(dict(f=nfe / B, E=[float(e) - E_STAR[n] for e in Es], Q4=Qs, Hb=Hb, ndist=len(cnt),
                            trans=trans))
            # keep the cache small: only points that are still in the population or may come back
            if len(budget.cache) > 20000:
                keep = {np.asarray(x, float).tobytes() for x in X}
                budget.cache = {k: v for k, v in budget.cache.items() if k in keep}

        opt = _BNOBudget(budget, dim=prob.D, lb=prob.LB, ub=prob.UB, seed=int(rng.integers(2**31)),
                         callback=cb, **{**BNO_PARAMS, "N": POP})
        holder["opt"] = opt
        budget.log = []
        opt.optimize()
        desc = [(nfe / B, E - E_STAR[n], q4(round(E, 3), xq)) for nfe, E, xq in budget.log if np.isfinite(E)]
        rec.append(dict(descents=desc, iterations=len(rec)))
    else:
        budget.cache = _NoCache()
        HYBRID[alg](budget, prob.D, prob.LB, prob.UB, rng)
    xb = budget.best_x
    return dict(alg=alg, n=n, run=run, energy=float(budget.best), Q4_best=q_l(xb, 4) if xb is not None else None,
                Q6_best=q_l(xb, 6) if xb is not None else None, rec=rec)


def quench(x, prob):
    res = minimize(energy_grad, x, args=(prob.n,), jac=True, method="L-BFGS-B",
                   bounds=[(prob.LB, prob.UB)] * prob.D, options=dict(maxiter=10_000, ftol=1e-13, gtol=1e-7))
    return float(res.fun), res.x


def run_raw(task):
    """BNO without local descent (run_lj.py protocol, seeds [38, n, run]); every 1% of the budget all
    grains are quenched (not counted in the budget) to their inherent structures."""
    from algorithms import Budget
    _, n, run = task
    warnings.filterwarnings("ignore")
    prob = LennardJones(n)
    B = 10_000 * prob.D
    budget = Budget(prob, B)
    rng = np.random.default_rng([38, n, run])
    holder, st, rec, qcache = {}, {"next": 0.0, "lab": None, "ren": set()}, [], {}

    def cb(t, nfe, X, F):
        st["ren"].update(int(i) for i in holder["opt"].renewed)
        f = nfe / B
        if f < st["next"] and f < 1.0:
            return
        st["next"] = np.floor(f * 100 + 1e-9) / 100 + 0.01
        labs, Es, Qs = [], [], []
        for x in X:
            E, xq = quench(x, prob)
            lab = round(E, 3)
            if lab not in qcache:
                qcache[lab] = q_l(xq, 4)
            labs.append(lab); Es.append(E - E_STAR[n]); Qs.append(qcache[lab])
        _, cnt = np.unique(labs, return_counts=True)
        p = cnt / cnt.sum()
        Hb = float(-(p * np.log(p)).sum() / np.log(len(X)))
        trans = np.nan
        if st["lab"] is not None:
            surv = [i for i in range(len(X)) if i not in st["ren"]]
            trans = float(np.mean([labs[i] != st["lab"][i] for i in surv])) if surv else np.nan
        st["lab"], st["ren"] = labs, set()
        rec.append(dict(f=f, F=[float(v) - E_STAR[n] for v in F], E=Es, Q4=Qs, Hb=Hb, ndist=len(cnt), trans=trans))

    opt = _BNOBudget(budget, dim=prob.D, lb=prob.LB, ub=prob.UB, seed=int(rng.integers(2**31)),
                     callback=cb, **BNO_PARAMS)
    holder["opt"] = opt
    opt.optimize()
    return dict(alg="BNO-raw", n=n, run=run, energy=float(budget.best), iterations=len(opt.history) - 1, rec=rec)


class _NoCache(dict):
    def __setitem__(self, k, v):
        pass


def dynamics(workers, raw_only=False):
    if raw_only:
        return raw_dynamics(workers)
    done = set()
    if os.path.exists(DYN):
        done = {(r["alg"], r["n"], r["run"]) for r in map(json.loads, open(DYN))}
    tasks = [("BNO", 19, r) for r in range(30)] + [(a, 38, r) for a in ALGS8 for r in range(30)]
    tasks = [t for t in tasks if t not in done]
    tasks.sort(key=lambda t: -(t[1] * (2 if t[0] == "BH" else 1)))
    print(f"{len(done)} done, {len(tasks)} to go", flush=True)
    with Pool(workers) as pool, open(DYN, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(run_dyn, tasks), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 10 == 0 or i == len(tasks):
                print(f"{i}/{len(tasks)}", flush=True)
    if HYBRID_ONLY:
        print("=== ALL DONE"); return
    raw_dynamics(workers)


N_RAW = 10   # runs per size of the (expensive) quenched-population analysis without local descent


def raw_dynamics(workers):
    RAW = os.path.join(RES, "lj_raw_dynamics.jsonl")
    done = set()
    if os.path.exists(RAW):
        done = {(r["alg"], r["n"], r["run"]) for r in map(json.loads, open(RAW))}
    tasks = [("BNO-raw", n, r) for n in (38, 19) for r in range(N_RAW) if ("BNO-raw", n, r) not in done]
    print(f"raw: {len(done)} done, {len(tasks)} to go", flush=True)
    with Pool(workers) as pool, open(RAW, "a") as fh:
        for i, r in enumerate(pool.imap_unordered(run_raw, tasks), 1):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            if i % 5 == 0 or i == len(tasks):
                print(f"raw {i}/{len(tasks)}", flush=True)
    print("=== ALL DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--censored", action="store_true")
    ap.add_argument("--dynamics", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--test-raw", action="store_true")
    ap.add_argument("--hybrid-only", action="store_true")
    ap.add_argument("--raw-only", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    HYBRID_ONLY = a.hybrid_only
    if a.censored:
        censored()
    if a.test:
        E, x = truncated_octahedron()
        print(f"TO: E = {E:.6f} (E* = {E_STAR[38]}), Q4 = {q_l(x, 4):.3f}, Q6 = {q_l(x, 6):.3f}")
        import time
        t0 = time.time(); r = run_dyn(("BNO", 19, 0)); print("LJ19 run 0:", r["energy"], len(r["rec"]), f"{time.time()-t0:.0f}s")
        print("first/last rec:", {k: v for k, v in r["rec"][1].items() if k not in ("E", "Q4")},
              {k: v for k, v in r["rec"][-1].items() if k not in ("E", "Q4")})
        main = [json.loads(l) for l in open(RUNS)]
        print("main-run energy:", next(m["energy"] for m in main if m["alg"] == "BNO" and m["n"] == 19 and m["run"] == 0))
    if a.test_raw:
        import time
        for n in (19, 38):
            t0 = time.time(); r = run_raw(("BNO-raw", n, 0))
            print(n, "energy", r["energy"], "iters", r["iterations"], "snapshots", len(r["rec"]), f"{time.time()-t0:.0f}s",
                  "Hb first/last", round(r["rec"][0]["Hb"], 3), round(r["rec"][-1]["Hb"], 3))
    if a.dynamics:
        dynamics(a.workers, raw_only=a.raw_only)
