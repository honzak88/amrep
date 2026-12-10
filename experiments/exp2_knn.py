"""Experiment 2: does the AMRep distance behave like MMD in nearest-neighbour search?

Produces Section 4.3 and Table 4.2 of the document: 1-NN on eight synthetic classes
with exact MMD (biased and unbiased), AMRep (plain and corrected) and the
unwhitened vector phi, for three laws of the sample size.
"""
import collections
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from amrep_reference import draw, gauss, greedy_cover, make_classes, sqdist, whitener  # noqa: E402

OUT = pathlib.Path(__file__).resolve().parent / "results"
G_, TAU, C_, D_ = 1.0, 1e-10, 8, 2


def build_task(seed, mode, n_db=40, n_q=40):
    rng = np.random.default_rng(seed)
    classes = make_classes(D_, C_, rng)

    def size(c):
        if mode == "class-dependent":
            return int(rng.integers(5, 16)) if c < C_ // 2 else int(rng.integers(50, 201))
        if mode == "log-uniform":
            return int(np.exp(rng.uniform(np.log(5), np.log(200))))
        return 50

    db = [(c, draw(classes[c], size(c), rng)) for c in range(C_) for _ in range(n_db)]
    qs = [(c, draw(classes[c], size(c), rng)) for c in range(C_) for _ in range(n_q)]
    return db, qs, rng


def cross_means(qs, db):
    Dp = np.vstack([x for _, x in db])
    nd = np.array([len(x) for _, x in db])
    off = np.concatenate([[0], np.cumsum(nd)[:-1]])
    Cm = np.empty((len(qs), len(db)))
    for i, (_, X) in enumerate(qs):
        Cm[i] = np.add.reduceat(gauss(X, Dp, G_).sum(0), off) / (len(X) * nd)
    return Cm


def self_terms(sets):
    Gv, Gu = [], []
    for _, X in sets:
        n = len(X)
        g = gauss(X, X, G_).mean()
        Gv.append(g)
        Gu.append((n * n * g - n) / (n * (n - 1)))
    return np.array(Gv), np.array(Gu)


def emb(sets, L, W):
    S, c, Phi = [], [], []
    for _, X in sets:
        Kx = gauss(L, X, G_)
        Z = (W @ Kx).T
        n = len(X)
        s = Z.mean(0)
        q = (Z ** 2).sum(1).mean()
        S.append(s)
        c.append((q - s @ s) / (n - 1))
        Phi.append(Kx.mean(1))
    return np.array(S), np.array(c), np.array(Phi)


def knn_pred(Dm, yd, k):
    if k == 1:
        return yd[Dm.argmin(1)]
    idx = np.argpartition(Dm, k, axis=1)[:, :k]
    return np.array([np.bincount(yd[r], minlength=C_).argmax() for r in idx])


def main():
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    rows = []
    for mode in ("class-dependent", "log-uniform", "equal (n=50)"):
        for seed in range(5):
            db, qs, rng = build_task(1000 + seed, mode)
            yd = np.array([c for c, _ in db])
            yq = np.array([c for c, _ in qs])
            Cm = cross_means(qs, db)
            Gvq, Guq = self_terms(qs)
            Gvd, Gud = self_terms(db)
            dist = {"exact MMD, biased (eq. 1)": Gvq[:, None] + Gvd[None] - 2 * Cm,
                    "exact MMD, unbiased": Guq[:, None] + Gud[None] - 2 * Cm}
            Mtrain = np.vstack([x for _, x in db])
            Mtrain = Mtrain[rng.permutation(len(Mtrain))]
            for eps, tag in ((0.5, "g*eps^2=0.25"), (2.0, "g*eps^2=4")):
                L = greedy_cover(Mtrain, eps, seed=1)
                W = whitener(L, G_, TAU)
                Sq, cq, Pq = emb(qs, L, W)
                Sd, cd, Pd = emb(db, L, W)
                Da = sqdist(Sq, Sd)
                dist[f"AMRep, {tag}"] = Da
                dist[f"AMRep corrected, {tag}"] = Da - cd[None, :] - cq[:, None]
                dist[f"no whitening (phi only), {tag}"] = sqdist(Pq, Pd)
                if eps == 0.5 and seed == 0:   # lifting: corrected ranking == Euclidean NN on lifted vectors
                    lift_d = np.hstack([Sd, np.sqrt(cd.max() - cd)[:, None]])
                    lift_q = np.hstack([Sq, np.zeros((len(Sq), 1))])
                    same = (sqdist(lift_q, lift_d).argmin(1) == dist[f"AMRep corrected, {tag}"].argmin(1)).mean()
                    print(f"[{mode}] lifted-Euclidean 1-NN equals corrected 1-NN for {same:.3f} of queries; |L|={len(L)}")
            ref = dist["exact MMD, biased (eq. 1)"].argmin(1)
            short = yq < C_ // 2
            for name, Dm in dist.items():
                p1 = knn_pred(Dm, yd, 1)
                p5 = knn_pred(Dm, yd, 5)
                rows.append(dict(mode=mode, seed=seed, method=name, acc1=(p1 == yq).mean(), acc5=(p5 == yq).mean(),
                                 acc1_first4=(p1[short] == yq[short]).mean(),
                                 acc1_last4=(p1[~short] == yq[~short]).mean(),
                                 same_nn_as_exact=(Dm.argmin(1) == ref).mean()))
        print(f"{mode} done, {time.time() - t0:.0f}s", flush=True)

    with open(OUT / "exp2_knn.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agg = collections.defaultdict(list)
    for r in rows:
        agg[(r["mode"], r["method"])].append(r)
    print("\n8 classes, d=2, 40 database + 40 query samples per class, 5 seeds; mean (sd) over seeds")
    print(f"{'sample sizes':<16} {'method':<40} {'1-NN acc':<14} {'5-NN acc':<14} {'1-NN cls 0-3':<13} "
          f"{'1-NN cls 4-7':<13} same 1-NN as exact biased")
    for (mode, name), rs in agg.items():
        def f(k):
            return f"{np.mean([r[k] for r in rs]):.3f} ({np.std([r[k] for r in rs]):.3f})"
        print(f"{mode:<16} {name:<40} {f('acc1'):<14} {f('acc5'):<14} "
              f"{np.mean([r['acc1_first4'] for r in rs]):<13.3f} {np.mean([r['acc1_last4'] for r in rs]):<13.3f} "
              f"{np.mean([r['same_nn_as_exact'] for r in rs]):.3f}")


if __name__ == "__main__":
    main()
