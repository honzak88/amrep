"""Experiment 6: sparse variants of AMRep (Chapter 5, Tables 5.3 to 5.5).

Variants compared with the dense embedding and with random Fourier features of the same length:
  threshold  kernel values below tau are set to zero before whitening (Proposition 5.3)
  local      every observation is projected onto its b nearest landmarks (Proposition 5.4)

A. Synthetic data of intrinsic dimension 3 in R^30 whose extent grows with the number of classes.
B. The same data with 12 classes at three resolutions of the cover.
C. Real data: 4x4 patches of the 8x8 handwritten digits bundled with scikit-learn (d = 18),
   one image = one sample of 25 patches, at two kernel widths.

Writes results/exp6_sparsity.csv. Run from the repository root:  python3 experiments/exp6_sparsity.py
Part C needs scikit-learn (only for its bundled data set).
"""
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from amrep_reference import (draw, embed_fixed, gauss, greedy_cover, local_dist2, local_fixed, mmd2_fixed,  # noqa: E402
                   pairdist2, rff_fixed, sqdist, whitener)

OUT = pathlib.Path(__file__).resolve().parent / "results"
ROWS = []
HEAD = f"   {'variant':<20}{'nnz/sample':>11}{'rel. error':>12}{'same NN':>9}{'accuracy':>10}{'rho':>7}"


def evaluate(tag, Q, yq, Dd, yd, E, L, g, taus, bs):
    """All variants for one landmark set; E is the plain MMD^2 between queries and database."""
    d, m = Q.shape[2], len(L)
    nn = E.argmin(1)
    K = gauss(L, L, g)
    W = whitener(L, g)
    lam = float(np.linalg.eigvalsh(K)[0])
    ge2 = g * float(sqdist(Dd.reshape(-1, d), L).min(1).max())

    def line(variant, param, D2, nnz, rho):
        r = [np.median(np.abs(D2 - E) / E), np.mean(D2.argmin(1) == nn), np.mean(yd[D2.argmin(1)] == yq)]
        ROWS.append([tag, g, ge2, m, lam, variant, param, nnz, r[0], r[1], r[2], rho])
        name = variant if param == "" else f"{variant} {param}"
        rho_s = f"{rho:>7.3f}" if rho == rho else f"{'':>7}"
        print(f"   {name:<20}{nnz:>11.0f}{r[0]:>12.4f}{r[1]:>9.3f}{r[2]:>10.3f}{rho_s}")
        return r

    print(f"  m = {m}, g*eps^2 = {ge2:.3f}, lambda_min(K) = {lam:.1e}, exact MMD 1-NN accuracy {np.mean(yd[nn] == yq):.3f}")
    print(HEAD)
    Sq, rho, _ = embed_fixed(Q, L, W, g)
    Sd, _, _ = embed_fixed(Dd, L, W, g, certificate=False)
    out = {"dense": line("AMRep dense", "", pairdist2(Sq, Sd), m, rho.mean())}
    Om = np.random.default_rng(5).standard_normal((m // 2, d)) * np.sqrt(2 * g)
    out["rff"] = line("RFF, D = m", "", pairdist2(rff_fixed(Q, Om), rff_fixed(Dd, Om)), 2 * (m // 2), float("nan"))
    for tau in taus:
        Sq2, _, nz = embed_fixed(Q, L, W, g, tau, certificate=False)
        Sd2, _, _ = embed_fixed(Dd, L, W, g, tau, certificate=False)
        out[f"tau{tau}"] = line("threshold", f"tau={tau}", pairdist2(Sq2, Sd2), nz.mean(), float("nan")) + [nz.mean()]
    for b in bs:
        Aq, rl, nz = local_fixed(Q, L, K, g, b)
        Ad, _, _ = local_fixed(Dd, L, K, g, b)
        out[f"b{b}"] = line("local", f"b={b}", local_dist2(Aq, Ad, K), nz.mean(), rl.mean()) + [nz.mean()]
    return m, lam, out


def extent_task(C, seed=77, per_db=20, per_q=10, n=50, k=3, d=30):
    """C classes (three-component mixtures) at constant density in a cube of R^3, embedded in R^30."""
    rng = np.random.default_rng(seed + C)
    side = 10.0 * (C / 12.0) ** (1.0 / k)
    cls = [(rng.uniform(0, side, (3, k)), rng.uniform(0.2, 0.7, (3, k)), rng.dirichlet(np.ones(3) * 2)) for _ in range(C)]
    Qm = np.linalg.qr(rng.standard_normal((d, k)))[0]

    def samples(per):
        T = np.stack([draw(cls[c], n, rng) for c in range(C) for _ in range(per)])
        return T @ Qm.T + (0.1 / np.sqrt(d)) * rng.standard_normal((len(T), n, d)), np.repeat(np.arange(C), per)
    return samples(per_db), samples(per_q), side


def part_a():
    print("A. growing extent: intrinsic dimension 3 in R^30, g = 1, eps = sqrt(1/2), samples of 50 points")
    summary = []
    for C in (6, 12, 24, 48):
        (Dd, yd), (Q, yq), side = extent_task(C)
        print(f" C = {C} classes, cube side {side:.1f}")
        L = greedy_cover(Dd.reshape(-1, 30), np.sqrt(0.5), seed=1)
        m, lam, out = evaluate(f"extent C={C}", Q, yq, Dd, yd, mmd2_fixed(Q, Dd), L, 1.0, (0.01,), (16,))
        summary.append((C, m, lam, out))
    print(" summary (nnz per sample | median relative error | same nearest neighbour as exact MMD)")
    print(f" {'C':<4}{'m':>6}{'lam_min':>9} | {'dense':>20} | {'threshold tau=0.01':>24} | {'local b=16':>24} | {'RFF D=m':>14}")
    for C, m, lam, o in summary:
        print(f" {C:<4}{m:>6}{lam:>9.3f} | {m:>6}{o['dense'][0]:>7.3f}{o['dense'][1]:>7.3f} | "
              f"{o['tau0.01'][3]:>8.0f}{o['tau0.01'][0]:>8.3f}{o['tau0.01'][1]:>8.3f} | "
              f"{o['b16'][3]:>8.0f}{o['b16'][0]:>8.3f}{o['b16'][1]:>8.3f} | {o['rff'][0]:>7.3f}{o['rff'][1]:>7.3f}")


def part_b():
    print("\nB. resolution of the cover: the data of part A with 12 classes")
    (Dd, yd), (Q, yq), _ = extent_task(12)
    E = mmd2_fixed(Q, Dd)
    for ge2 in (1.0, 0.5, 0.25):
        print(f" eps = sqrt({ge2})")
        evaluate("extent C=12", Q, yq, Dd, yd, E, greedy_cover(Dd.reshape(-1, 30), np.sqrt(ge2), seed=1), 1.0,
                 (0.1, 0.01, 0.001), (1, 4, 16))


def digit_patches():
    """Every 8x8 image becomes a sample of 25 observations: a 4x4 patch (16 pixels in [0,1]) and its position in [0,1]^2."""
    from sklearn.datasets import load_digits
    data = load_digits()
    img = data.images / 16.0
    T = np.empty((len(img), 25, 18))
    j = 0
    for r in range(5):
        for c in range(5):
            T[:, j, :16] = img[:, r:r + 4, c:c + 4].reshape(len(img), 16)
            T[:, j, 16] = r / 4.0
            T[:, j, 17] = c / 4.0
            j += 1
    return T, data.target


def part_c():
    print("\nC. digit patches: d = 18, 25 observations per sample, 1000 database and 500 query samples")
    T, y = digit_patches()
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(T))
    Dd, yd, Q, yq = T[perm[:1000]], y[perm[:1000]], T[perm[1000:1500]], y[perm[1000:1500]]
    P = Dd.reshape(-1, 18)
    sub = P[rng.choice(len(P), 2000, replace=False)]
    g0 = 1.0 / np.median(sqdist(sub, sub)[np.triu_indices(2000, 1)])
    print(f" median heuristic: g0 = 1 / median squared distance = {g0:.4f}")
    sizes = [(e2, len(greedy_cover(P, np.sqrt(e2 / g0), seed=1))) for e2 in (0.25, 0.125, 0.0625, 0.03125)]
    print(" size of the cover of the 25000 database patches: " + ", ".join(f"g0*eps^2 = {e2}: {m}" for e2, m in sizes))
    covers = [greedy_cover(P, np.sqrt(e2 / g0), seed=1) for e2 in (0.25, 0.125)]
    for c in (1, 4):
        g = c * g0
        E = mmd2_fixed(Q, Dd, g)
        for L in covers:
            print(f" g = {c} x g0")
            evaluate(f"digits g={c}g0", Q, yq, Dd, yd, E, L, g, (0.1, 0.01, 0.001), (1, 4, 16))
    for c in (16,):
        print(f" g = {c} x g0: exact MMD 1-NN accuracy {np.mean(yd[mmd2_fixed(Q, Dd, c * g0).argmin(1)] == yq):.3f}")


if __name__ == "__main__":
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    part_a()
    part_b()
    part_c()
    with open(OUT / "exp6_sparsity.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["data", "gamma", "g_eps2", "m", "lambda_min", "variant", "parameter", "nnz_per_sample",
                     "median_rel_error", "same_nn", "accuracy", "rho"])
        wr.writerows(ROWS)
    print(f"\ndone, {time.time() - t0:.0f}s")
