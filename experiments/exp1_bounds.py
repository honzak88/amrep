"""Experiment 1: error decomposition, certificate, a priori bound and conditioning.

Produces Section 4.2 and Table 4.1 of the document: for d in {1, 2, 3, 5} and seven
values of g*eps^2, 300 pairs of samples, drawn once from the training
points (covered) and once fresh.
"""
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from amrep_reference import draw, gauss, greedy_cover, make_classes, sqdist, whitener  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "results"
GAMMA, TAU, NSETS, NPAIRS = 1.0, 1e-10, 60, 300


def main():
    OUT.mkdir(exist_ok=True)
    rows = []
    t0 = time.time()
    for d in (1, 2, 3, 5):
        rng = np.random.default_rng(10 + d)
        classes = make_classes(d, 6, rng)
        Mc = [draw(c, 400, rng) for c in classes]            # training points, 400 per class
        M = np.vstack(Mc)
        Mshuf = M[rng.permutation(len(M))]
        cov, new = [], []
        for _ in range(NSETS):
            c = int(rng.integers(6))
            n = int(rng.integers(10, 201))
            cov.append(Mc[c][rng.choice(400, n, replace=False)])   # subsets of M: covered by construction
            new.append(draw(classes[c], n, rng))                    # fresh points: coverage not guaranteed
        pairs = []
        while len(pairs) < NPAIRS:
            i, j = rng.integers(NSETS, size=2)
            if i != j:
                pairs.append((int(i), int(j)))
        for t in (1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4):
            eps = float(np.sqrt(t / GAMMA))
            L = greedy_cover(Mshuf, eps, seed=1)
            m = len(L)
            ev = np.linalg.eigvalsh(gauss(L, L, GAMMA))
            W = whitener(L, GAMMA, TAU)
            loo = float((1.0 / (W ** 2).sum(0)).min())                  # min_j 1/(K^-1)_jj = min_j p_{L\j}(l_j)^2
            eta2 = 1 - np.exp(-2 * t)
            p2M = 1 - ((W @ gauss(L, M, GAMMA)) ** 2).sum(0)            # power function^2 on all training points
            for kind, sets in (("covered", cov), ("fresh", new)):
                s, rho, G, unc = [], [], [], []
                for X in sets:
                    Z = (W @ gauss(L, X, GAMMA)).T
                    s.append(Z.mean(0))
                    rho.append(np.sqrt(max(1 - (Z ** 2).sum(1).mean(), 0.0)))
                    G.append(gauss(X, X, GAMMA).mean())
                    unc.append((sqdist(X, L).min(1) > eps * eps * (1 + 1e-12)).mean())
                gap, cert, mmd2 = [], [], []
                for i, j in pairs:
                    mm = G[i] + G[j] - 2 * gauss(sets[i], sets[j], GAMMA).mean()
                    dl = ((s[i] - s[j]) ** 2).sum()
                    mmd2.append(mm)
                    gap.append(mm - dl)
                    cert.append((rho[i] + rho[j]) ** 2)
                gap, cert, mmd2 = map(np.array, (gap, cert, mmd2))
                rows.append(dict(
                    d=d, g_eps2=t, eps=round(eps, 3), nL=m, cond=ev[-1] / ev[0], lam_min=ev[0], loo_min=loo,
                    sup_p2_M=float(p2M.max()), eta2=eta2, kind=kind, uncovered=float(np.mean(unc)),
                    med_mmd2=np.median(mmd2), med_gap=np.median(gap), med_cert=np.median(cert),
                    max_gap_over_cert=float((gap / np.maximum(cert, 1e-300)).max()), min_gap=float(gap.min()),
                    n_viol_cert=int((gap > cert * (1 + 1e-9) + 1e-12).sum()),
                    n_viol_apriori=int((gap > 4 * eta2 + 1e-12).sum()),
                    med_rel=np.median(gap / mmd2), max_rel=float((gap / mmd2).max()),
                    rms_rho=float(np.sqrt(np.mean(np.square(rho))))))
        print(f"d={d} done, {time.time() - t0:.0f}s", flush=True)

    with open(OUT / "exp1_bounds.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\nPer landmark set (gamma=1):")
    print("d  g*eps^2  |L|   cond(K)   lam_min    min_j 1/(K^-1)_jj  sup p^2 on M  eta^2")
    for r in rows:
        if r["kind"] == "covered":
            print(f"{r['d']}  {r['g_eps2']:<7.4f} {r['nL']:<5} {r['cond']:<9.2e} {r['lam_min']:<10.2e} "
                  f"{r['loo_min']:<18.2e} {r['sup_p2_M']:<13.2e} {r['eta2']:.3f}")
    print("\nPer pair of samples (300 pairs, sizes 10-200):")
    print("d  g*eps^2  kind     uncov  med MMD2  med gap    med cert   max gap/cert  viol(cert) viol(4eta^2)  "
          "med rel.err  max rel.err")
    for r in rows:
        print(f"{r['d']}  {r['g_eps2']:<7.4f} {r['kind']:<8} {r['uncovered']:<6.3f} {r['med_mmd2']:<9.4f} "
              f"{r['med_gap']:<10.2e} {r['med_cert']:<10.2e} {r['max_gap_over_cert']:<13.3f} {r['n_viol_cert']:<10} "
              f"{r['n_viol_apriori']:<13} {r['med_rel']:<12.2e} {r['max_rel']:.2e}")
    print("\ntotal violations (certificate, a priori):", sum(r["n_viol_cert"] for r in rows),
          sum(r["n_viol_apriori"] for r in rows), "of", NPAIRS * len(rows), "pairs")
    print("lam_min <= min_j 1/(K^-1)_jj for all landmark sets:", all(r["lam_min"] <= r["loo_min"] for r in rows))
    print("largest gap/certificate:", max(r["max_gap_over_cert"] for r in rows))


if __name__ == "__main__":
    main()
