"""Experiment 5: what grows with the dimension (Chapter 5, Tables 5.1 and 5.2).

A. Size of the greedy cover for data of intrinsic dimension k embedded in an ambient
   dimension d, and for isotropic data that fill all d dimensions.
B. A fixed landmark budget on isotropic data: closeness to the plain MMD estimate and
   1-NN accuracy, against random Fourier features of the same length.

Writes results/exp5_budget.csv. Run from the repository root:  python3 experiments/exp5_dimension.py
"""
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from amrep_reference import (cover_fps, draw, embed_fixed, greedy_cover, make_classes, mmd2_fixed,  # noqa: E402
                   pairdist2, rff_fixed, sqdist, whitener)

OUT = pathlib.Path(__file__).resolve().parent / "results"


def cover_sizes():
    print("A1. |L| of the greedy cover at g*eps^2 = 1/4 (g = 1, eps = 0.5), N = 2400 training points:")
    print("    data of intrinsic dimension k, embedded isometrically in R^d, plus noise of norm about 0.1")
    print(f"{'k':<4}{'d = k':>8}{'d = 10':>8}{'d = 30':>8}{'d = 100':>9}")
    for k in (2, 3, 5):
        rng = np.random.default_rng(10 + k)
        cls = make_classes(k, 6, rng)
        Mk = np.vstack([draw(c, 400, rng) for c in cls])
        row = [len(greedy_cover(Mk, 0.5, seed=1))]
        for d in (10, 30, 100):
            r2 = np.random.default_rng(100 + d)
            Q = np.linalg.qr(r2.standard_normal((d, k)))[0]
            M = Mk @ Q.T + (0.1 / np.sqrt(d)) * r2.standard_normal((len(Mk), d))
            row.append(len(greedy_cover(M, 0.5, seed=1)))
        print(f"{k:<4}{row[0]:>8}{row[1]:>8}{row[2]:>8}{row[3]:>9}")

    print("\nA2. isotropic data (coordinates scaled by sqrt(2/d), same scale of pairwise distances in every d), N = 2400:")
    print(f"{'d':<5}{'|L| at g*eps^2 = 1/4':>22}{'1/2':>7}{'1':>7}{'median NN distance':>21}{'median pair distance':>23}")
    for d in (2, 5, 10, 20, 50):
        rng = np.random.default_rng(10 + d)
        s = np.sqrt(2.0 / d)
        cls = [(rng.uniform(0, 4, (3, d)) * s, rng.uniform(0.2, 0.7, (3, d)) * s, rng.dirichlet(np.ones(3) * 2))
               for _ in range(6)]
        M = np.vstack([draw(c, 400, rng) for c in cls])
        D2 = sqdist(M, M)
        pair = np.sqrt(np.median(D2[np.triu_indices(len(M), 1)]))
        np.fill_diagonal(D2, np.inf)
        ms = [len(greedy_cover(M, e, seed=1)) for e in (0.5, np.sqrt(0.5), 1.0)]
        print(f"{d:<5}{ms[0]:>22}{ms[1]:>7}{ms[2]:>7}{np.median(np.sqrt(D2.min(1))):>21.2f}{pair:>23.2f}")


def own_task(d, seed, C=8, per=30, n=50):
    """Every class has three Gaussian components of its own (24 components in all)."""
    rng = np.random.default_rng(4000 + 17 * d + seed)
    s = np.sqrt(2.0 / d)
    cls = [(rng.uniform(0, 4, (3, d)) * s, rng.uniform(0.2, 0.7, (3, d)) * s, rng.dirichlet(np.ones(3) * 2))
           for _ in range(C)]

    def samples():
        return np.stack([draw(cls[c], n, rng) for c in range(C) for _ in range(per)]), np.repeat(np.arange(C), per)
    return samples(), samples()


def shared_task(d, seed, C=8, G=6, per=30, n=50):
    """Classes that share G Gaussian components and differ in the mixture weights."""
    rng = np.random.default_rng(3000 + 17 * d + seed)
    s = np.sqrt(2.0 / d)
    cent = rng.uniform(0, 4, (G, d)) * s
    sd = rng.uniform(0.2, 0.7, (G, d)) * s
    w = rng.dirichlet(np.ones(G), C)

    def samples():
        comp = np.stack([rng.choice(G, n, p=w[c]) for c in range(C) for _ in range(per)])
        return cent[comp] + sd[comp] * rng.standard_normal((C * per, n, d)), np.repeat(np.arange(C), per)
    return samples(), samples()


def budget(name, task, rows, dims=(2, 5, 10, 20, 50), budgets=(128, 512, 2048), seeds=3):
    print(f"\nB. landmark budget m on isotropic data; 8 classes, {name}; 240 database and 240 query")
    print("   samples of 50 points, g = 1; farthest-point cover of the database points; mean over", seeds, "seeds")
    print(f"{'d':<4}{'m':>6}{'g*eps^2':>9}{'rho':>7}{'rel. gap':>10}{'same NN: AMRep':>16}{'RFF':>7}"
          f"{'accuracy: exact':>17}{'AMRep':>7}{'RFF':>7}{'RFF rel. error':>16}")
    for d in dims:
        acc = {m: [] for m in budgets}
        for seed in range(seeds):
            (Dd, yd), (Q, yq) = task(d, seed)
            E = mmd2_fixed(Q, Dd)
            nn = E.argmin(1)
            for m in budgets:
                L, r = cover_fps(Dd.reshape(-1, d), m, seed=1)
                W = whitener(L)
                Sq, rho, _ = embed_fixed(Q, L, W)
                Sd, _, _ = embed_fixed(Dd, L, W, certificate=False)
                Dl = pairdist2(Sq, Sd)
                Om = np.random.default_rng(5000 + seed).standard_normal((m // 2, d)) * np.sqrt(2.0)
                Dr = pairdist2(rff_fixed(Q, Om), rff_fixed(Dd, Om))
                acc[m].append([r * r, rho.mean(), np.median((E - Dl) / E), np.mean(Dl.argmin(1) == nn),
                               np.mean(Dr.argmin(1) == nn), np.mean(yd[nn] == yq), np.mean(yd[Dl.argmin(1)] == yq),
                               np.mean(yd[Dr.argmin(1)] == yq), np.median(np.abs(Dr - E) / E)])
        for m in budgets:
            a = np.mean(acc[m], 0)
            rows.append([name, d, m] + list(a))
            print(f"{d:<4}{m:>6}{a[0]:>9.2f}{a[1]:>7.2f}{a[2]:>10.3f}{a[3]:>16.3f}{a[4]:>7.3f}{a[5]:>17.3f}{a[6]:>7.3f}{a[7]:>7.3f}{a[8]:>16.3f}")


if __name__ == "__main__":
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    cover_sizes()
    rows = []
    budget("6 components shared by all classes", shared_task, rows)
    budget("3 components per class (24 in all)", own_task, rows)
    with open(OUT / "exp5_budget.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["task", "d", "m", "g_eps2", "rho_query", "median_rel_gap", "same_nn_amrep", "same_nn_rff",
                     "acc_exact", "acc_amrep", "acc_rff", "median_rel_error_rff"])
        wr.writerows(rows)
    print(f"\ndone, {time.time() - t0:.0f}s")
