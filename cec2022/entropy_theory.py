"""Parameter-free test of the coarse-grained entropy model of Section 2.11.
Model population (normalised domain [0,1]^D): N-E survivors ~ N(x0, sigma^2 I) (clipped), E grains uniform.
For each sigma the expected diversity Div (Eq. 15) and coordinate-wise entropy H (Eq. 13) are obtained by Monte
Carlo; the curve H(Div) is then compared with the measured (Div, H) pairs of the runs of entropy_analysis2.py."""
import numpy as np, os
HERE = os.path.dirname(os.path.abspath(__file__))
N, D, B, M = 120, 10, 50, 200
rng = np.random.default_rng(7)


def Hcoord(X):
    idx = np.minimum((X * B).astype(int), B - 1)
    h = 0.0
    for j in range(X.shape[1]):
        c = np.bincount(idx[:, j], minlength=B); p = c[c > 0] / len(X)
        h += -(p * np.log(p)).sum() / np.log(B)
    return h / X.shape[1]


def curve(k, sig):
    E = int(np.floor(k * N)); out = []
    for s in sig:
        hs, ds = [], []
        for _ in range(M):
            x0 = rng.uniform(0.2, 0.8, D)
            X = np.vstack([np.clip(x0 + s * rng.standard_normal((N - E, D)), 0, 1 - 1e-12), rng.uniform(0, 1, (E, D))])
            ds.append(np.linalg.norm(X - X.mean(0), axis=1).mean() / np.sqrt(D)); hs.append(Hcoord(X))
        out.append((np.mean(ds), np.mean(hs)))
    return np.array(out)


if __name__ == "__main__":
    d = np.load(os.path.join(HERE, "results", "entropy2_D10.npz"))
    sig = np.logspace(-9, np.log10(0.6), 70)
    rows = []
    for k in (0.0, 0.05, 0.1, 0.2, 0.3):
        C = curve(k, sig)
        o = np.argsort(C[:, 0])
        for f in ("F1", "F12"):
            key = f"{f}_k{k:.2f}"
            Dv, H = d[key + "_div"].ravel(), d[key + "_H"].ravel()
            m = np.isfinite(Dv) & np.isfinite(H) & (Dv > 0)
            Hp = np.interp(np.log(Dv[m]), np.log(C[o, 0]), C[o, 1])
            err = H[m] - Hp
            rows.append((key, m.sum(), np.mean(np.abs(err)), np.quantile(np.abs(err), 0.9), np.corrcoef(H[m], Hp)[0, 1]))
            print(f"{key}: n={m.sum()} MAE={np.mean(np.abs(err)):.4f} q90={np.quantile(np.abs(err),0.9):.4f} r={rows[-1][-1]:.4f}", flush=True)
        np.save(os.path.join(HERE, "results", f"entropy_theory_k{k:.2f}.npy"), C)
    with open(os.path.join(HERE, "results", "entropy_theory.csv"), "w") as fh:
        fh.write("run_set,points,MAE,abs_err_q90,pearson_r\n")
        for r in rows:
            fh.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.4f},{r[4]:.4f}\n")
