"""Experiment 4: AMRep against random Fourier features at matched vector length.

Produces Section 4.6 and Table 4.5 of the document: (A) relative error of the squared MMD on the
set-up of experiment 1, (B) agreement with exact MMD in the 1-NN task of experiment 2.
"""
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from amrep_reference import draw, gauss, greedy_cover, make_classes, rff, sqdist, whitener  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "results"
GAM, C_ = 1.0, 8


def error_against_mmd():
    t0 = time.time()
    rows = []
    for d in (1, 2, 3, 5):
        rng = np.random.default_rng(10 + d)
        classes = make_classes(d, 6, rng)
        Mc = [draw(c, 400, rng) for c in classes]
        M = np.vstack(Mc)
        Mshuf = M[rng.permutation(len(M))]
        cov, new = [], []
        for _ in range(60):
            c = int(rng.integers(6))
            n = int(rng.integers(10, 201))
            cov.append(Mc[c][rng.choice(400, n, replace=False)])
            new.append(draw(classes[c], n, rng))
        pairs = []
        while len(pairs) < 300:
            i, j = rng.integers(60, size=2)
            if i != j:
                pairs.append((int(i), int(j)))
        I = np.array([p[0] for p in pairs])
        J = np.array([p[1] for p in pairs])
        for kind, sets in (("covered", cov), ("fresh", new)):
            G = np.array([gauss(X, X).mean() for X in sets])
            mmd2 = np.array([G[i] + G[j] - 2 * gauss(sets[i], sets[j]).mean() for i, j in pairs])

            def relerr(F):
                est = ((F[I] - F[J]) ** 2).sum(1)
                return float(np.median(np.abs(est - mmd2) / mmd2))

            frng = np.random.default_rng(777 + d)
            rf = {}
            for D in (64, 256, 1024, 4096):     # same random frequencies for all sets within a draw; 5 draws
                errs = []
                for _ in range(5):
                    Om = frng.standard_normal((D // 2, d)) * np.sqrt(2 * GAM)
                    errs.append(relerr(np.array([rff(X, Om).mean(0) for X in sets])))
                rf[D] = float(np.mean(errs))
            for t in (0.25, 0.5, 1.0):
                L = greedy_cover(Mshuf, float(np.sqrt(t / GAM)), seed=1)
                W = whitener(L)
                m = len(L)
                Fa = np.array([(W @ gauss(L, X)).mean(1) for X in sets])
                Dm = 2 * ((m + 1) // 2)
                errs = []
                for _ in range(5):
                    Om = frng.standard_normal((Dm // 2, d)) * np.sqrt(2 * GAM)
                    errs.append(relerr(np.array([rff(X, Om).mean(0) for X in sets])))
                rows.append(dict(d=d, kind=kind, g_eps2=t, m=m, amrep=relerr(Fa), rff_same_len=float(np.mean(errs)),
                                 rff64=rf[64], rff256=rf[256], rff1024=rf[1024], rff4096=rf[4096]))
        print(f"d={d} done, {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "exp4_rff_error.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("\nA. median |estimate - MMD^2| / MMD^2 over 300 pairs (RFF: mean over 5 feature draws)")
    print("d  kind     g*eps^2  m     AMRep     RFF(D=m)  RFF(64)  RFF(256)  RFF(1024)  RFF(4096)")
    for r in rows:
        print(f"{r['d']}  {r['kind']:<8} {r['g_eps2']:<8} {r['m']:<5} {r['amrep']:<9.2e} {r['rff_same_len']:<9.3f} "
              f"{r['rff64']:<8.3f} {r['rff256']:<9.3f} {r['rff1024']:<10.3f} {r['rff4096']:.3f}")


def build_task(seed, mode, n_db=40, n_q=40):
    rng = np.random.default_rng(seed)
    classes = make_classes(2, C_, rng)

    def size(c):
        if mode == "class-dependent":
            return int(rng.integers(5, 16)) if c < C_ // 2 else int(rng.integers(50, 201))
        return int(np.exp(rng.uniform(np.log(5), np.log(200))))

    db = [(c, draw(classes[c], size(c), rng)) for c in range(C_) for _ in range(n_db)]
    qs = [(c, draw(classes[c], size(c), rng)) for c in range(C_) for _ in range(n_q)]
    return db, qs, rng


def cross_means(qs, db):
    Dp = np.vstack([x for _, x in db])
    nd = np.array([len(x) for _, x in db])
    off = np.concatenate([[0], np.cumsum(nd)[:-1]])
    Cm = np.empty((len(qs), len(db)))
    for i, (_, X) in enumerate(qs):
        Cm[i] = np.add.reduceat(gauss(X, Dp).sum(0), off) / (len(X) * nd)
    return Cm


def knn_agreement():
    res = {}
    for mode in ("class-dependent", "log-uniform"):
        for seed in range(5):
            db, qs, rng = build_task(1000 + seed, mode)
            yd = np.array([c for c, _ in db])
            yq = np.array([c for c, _ in qs])
            Gq = np.array([gauss(X, X).mean() for _, X in qs])
            Gd = np.array([gauss(X, X).mean() for _, X in db])
            Dex = Gq[:, None] + Gd[None] - 2 * cross_means(qs, db)
            ref = Dex.argmin(1)
            Mtr = np.vstack([x for _, x in db])
            Mtr = Mtr[rng.permutation(len(Mtr))]
            L = greedy_cover(Mtr, 0.5, seed=1)
            W = whitener(L)
            m = len(L)
            Sq = np.array([(W @ gauss(L, X)).mean(1) for _, X in qs])
            Sd = np.array([(W @ gauss(L, X)).mean(1) for _, X in db])
            nn = sqdist(Sq, Sd).argmin(1)
            res.setdefault((mode, "AMRep, g*eps^2=0.25 (m~89)"), []).append(((yd[nn] == yq).mean(), (nn == ref).mean()))
            frng = np.random.default_rng(5000 + seed)
            for D, name in ((2 * ((m + 1) // 2), "RFF, D = m"), (1024, "RFF, D = 1024"), (4096, "RFF, D = 4096")):
                Om = frng.standard_normal((D // 2, 2)) * np.sqrt(2 * GAM)
                Rq = np.array([rff(X, Om).mean(0) for _, X in qs])
                Rd = np.array([rff(X, Om).mean(0) for _, X in db])
                nn = sqdist(Rq, Rd).argmin(1)
                res.setdefault((mode, name), []).append(((yd[nn] == yq).mean(), (nn == ref).mean()))
    print("\nB. 1-NN on synthetic classes (d=2, 5 seeds): accuracy and share of queries with the same "
          "nearest neighbour as exact MMD")
    print(f"{'sample sizes':<16} {'embedding':<28} {'1-NN acc':<10} same NN as exact")
    for (mode, name), v in res.items():
        a = np.mean(v, 0)
        print(f"{mode:<16} {name:<28} {a[0]:<10.3f} {a[1]:.3f}")


if __name__ == "__main__":
    error_against_mmd()
    knn_agreement()
