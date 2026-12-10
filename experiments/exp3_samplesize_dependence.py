"""Experiment 3: sample-size term, dependent observations, nested refinement, sharpness.

Produces Sections 4.4 and 4.5 (Tables 4.3 and 4.4) of the document, and the nested-refinement
and two-point numbers of Section 4.2.
"""
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from amrep_reference import draw, gauss, greedy_cover, make_classes, sqdist, whitener  # noqa: E402

C_ = 8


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


def emb(sets, L, W):
    S, c, n = [], [], []
    for _, X in sets:
        Z = (W @ gauss(L, X)).T
        s = Z.mean(0)
        q = (Z ** 2).sum(1).mean()
        S.append(s)
        c.append((q - s @ s) / (len(X) - 1))
        n.append(len(X))
    return np.array(S), np.array(c), np.array(n)


def sample_size_term():
    lams = (-1.0, -0.5, 0.0, 0.25, 0.5, 1.0)
    res = {}
    for mode in ("class-dependent", "log-uniform"):
        for seed in range(5):
            db, qs, rng = build_task(1000 + seed, mode)
            yd = np.array([c for c, _ in db])
            yq = np.array([c for c, _ in qs])
            Mtr = np.vstack([x for _, x in db])
            Mtr = Mtr[rng.permutation(len(Mtr))]
            L = greedy_cover(Mtr, 0.5, seed=1)
            W = whitener(L)
            Sq, cq, nq = emb(qs, L, W)
            Sd, cd, nd = emb(db, L, W)
            Da = sqdist(Sq, Sd)
            small = nq <= 15
            for lam in lams:
                ok = yd[(Da - lam * cd[None, :]).argmin(1)] == yq
                res.setdefault((mode, f"lam={lam:+.2f}"), []).append((ok.mean(), ok[small].mean(), ok[~small].mean()))
            # pooled class prototypes: size-weighted mean of the class's database embeddings (mergeability)
            proto = np.array([(Sd[yd == c] * nd[yd == c, None]).sum(0) / nd[yd == c].sum() for c in range(C_)])
            ok = sqdist(Sq, proto).argmin(1) == yq
            res.setdefault((mode, "pooled class prototype"), []).append((ok.mean(), ok[small].mean(), ok[~small].mean()))
    print("(a) 1-NN accuracy, AMRep g*eps^2=0.25, ranking by ||s_i-s_j||^2 - lam*c_j "
          "(lam=0 plain, lam=1 unbiased, lam=-1 adds the term); mean over 5 seeds")
    print(f"{'sample sizes':<16} {'rule':<24} {'all':<7} {'queries n<=15':<14} queries n>15")
    for (mode, name), v in res.items():
        a = np.mean(v, 0)
        print(f"{mode:<16} {name:<24} {a[0]:<7.3f} {a[1]:<14.3f} {a[2]:.3f}")


def dependent_observations():
    rng = np.random.default_rng(5)
    m0, m1, mh, sd = np.array([0.5, 0.5]), np.array([2.5, 1.5]), np.array([3.5, 0.5]), 0.5
    train = np.vstack([m0 + sd * rng.standard_normal((1500, 2)), m1 + sd * rng.standard_normal((1500, 2)),
                       mh + 0.2 * rng.standard_normal((300, 2))])
    L = greedy_cover(train[rng.permutation(len(train))], 0.5, seed=1)
    W = whitener(L)

    def feats(X):
        return (W @ gauss(L, X)).T

    Z0 = feats(m0 + sd * rng.standard_normal((40000, 2)))
    Z1 = feats(m1 + sd * rng.standard_normal((40000, 2)))
    Zh = feats(mh + 0.2 * rng.standard_normal((40000, 2)))
    s0, s1, sh = Z0.mean(0), Z1.mean(0), Zh.mean(0)
    v0 = (Z0 ** 2).sum(1).mean() - s0 @ s0
    v1 = (Z1 ** 2).sum(1).mean() - s1 @ s1
    vh = (Zh ** 2).sum(1).mean() - sh @ sh
    sbar, vw, vb = (s0 + s1) / 2, (v0 + v1) / 2, ((s0 - s1) ** 2).sum() / 4
    print(f"\n(b) two-state Markov-modulated observations, |L|={len(L)}; v_within={vw:.3f}, v_between={vb:.3f}")
    print("stay prob  n    ||mean s - s(Pbar)||  E||s-s(Pbar)||^2  iid prediction v/n  Markov prediction  n_eff   mean c_X")
    reps = 2000
    for a in (0.5, 0.8, 0.95):
        lam = 2 * a - 1
        for n in (20, 100):
            h0 = rng.integers(0, 2, reps)
            flips = rng.random((reps, n - 1)) > a
            h = np.concatenate([h0[:, None], (h0[:, None] + np.cumsum(flips, 1)) % 2], 1)
            X = np.where(h[..., None] == 0, m0, m1) + sd * rng.standard_normal((reps, n, 2))
            Z = feats(X.reshape(-1, 2)).reshape(reps, n, -1)
            S = Z.mean(1)
            q = (Z ** 2).sum(2).mean(1)
            var_emp = ((S - sbar) ** 2).sum(1).mean()
            hh = np.arange(1, n)
            infl = 1 + 2 * ((1 - hh / n) * lam ** hh).sum()
            pred = (vw + vb * infl) / n
            cR = ((q - (S ** 2).sum(1)) / (n - 1)).mean()
            print(f"{a:<10} {n:<4} {np.linalg.norm(S.mean(0) - sbar):<21.4f} {var_emp:<17.5f} {(vw + vb) / n:<19.5f} "
                  f"{pred:<18.5f} {(vw + vb) / var_emp:<7.1f} {cR:.5f}")
    n = 20
    X = np.concatenate([mh + 0.2 * rng.standard_normal((reps, 3, 2)), m0 + sd * rng.standard_normal((reps, n - 3, 2))], 1)
    S = feats(X.reshape(-1, 2)).reshape(reps, n, -1).mean(1)
    spb = (3 * sh + (n - 3) * s0) / n
    print(f"non-identical (3 points from one distribution + 17 from another): ||mean s - s(Pbar)|| = {np.linalg.norm(S.mean(0) - spb):.4f}; "
          f"E||s-s(Pbar)||^2 = {((S - spb) ** 2).sum(1).mean():.5f}; exact (3 v_h + 17 v_0)/n^2 = "
          f"{(3 * vh + 17 * v0) / n ** 2:.5f}; bound 1/n = {1 / n:.3f}")


def nested_refinement():
    rng = np.random.default_rng(12)
    classes = make_classes(2, 6, rng)
    M = np.vstack([draw(c, 400, rng) for c in classes])
    M = M[rng.permutation(len(M))]
    L1 = greedy_cover(M, 1.0, seed=1)
    L2 = greedy_cover(M, 0.5, seed=1, L0=L1)
    W1, W2 = whitener(L1), whitener(L2)
    sets = [draw(classes[int(rng.integers(6))], int(rng.integers(10, 201)), rng) for _ in range(60)]
    F = []
    for X in sets:
        Za, Zb = (W1 @ gauss(L1, X)).T, (W2 @ gauss(L2, X)).T
        F.append((Za.mean(0), Zb.mean(0), 1 - (Za ** 2).sum(1).mean(), gauss(X, X).mean(), len(X)))
    out = []
    while len(out) < 300:
        i, j = rng.integers(60, size=2)
        if i == j:
            continue
        mm = F[i][3] + F[j][3] - 2 * gauss(sets[i], sets[j]).mean()
        d1 = ((F[i][0] - F[j][0]) ** 2).sum()
        d2 = ((F[i][1] - F[j][1]) ** 2).sum()
        out.append((mm, d1, d2, F[i][2] / F[i][4] + F[j][2] / F[j][4], (np.sqrt(F[i][2]) + np.sqrt(F[j][2])) ** 2))
    o = np.array(out)
    gap1 = o[:, 0] - o[:, 1]
    print(f"\n(c) nested covers |L1|={len(L1)} (g*eps^2=1) inside |L2|={len(L2)} (g*eps^2=0.25), 300 pairs of fresh samples")
    print("monotone d_L1^2 <= d_L2^2 <= MMD^2 in all pairs:",
          bool(np.all(o[:, 1] <= o[:, 2] + 1e-9) and np.all(o[:, 2] <= o[:, 0] + 1e-9)))
    print(f"two-level estimate (d_L2^2 - d_L1^2) / true gap of L1: median {np.median((o[:, 2] - o[:, 1]) / gap1):.3f}, "
          f"min {((o[:, 2] - o[:, 1]) / gap1).min():.3f}")
    print(f"true gap of L1 / sampling part (rho1^2/n1 + rho2^2/n2): median {np.median(gap1 / o[:, 3]):.2f}; "
          f"true gap / certificate: median {np.median(gap1 / o[:, 4]):.3f}")


def sharpness():
    print("\n(d) L={l}, P=delta(l+eps*u), Q=delta(l-eps*u):  d_L = 0")
    for t in (0.01, 0.05, 0.25, 1.0):
        e = np.sqrt(t)
        Lm = np.zeros((1, 2))
        x = np.array([[e, 0.0]])
        y = -x
        dL2 = ((gauss(Lm, x) - gauss(Lm, y)) ** 2 / gauss(Lm, Lm)).item()
        mm = (2 - 2 * gauss(x, y)).item()
        bound = 4 * (1 - np.exp(-2 * t))
        print(f"g*eps^2={t:<5} MMD^2={mm:.4f}  d_L^2={dL2:.1e}  bound 4(1-exp(-2 g eps^2))={bound:.4f}  ratio={mm / bound:.3f}")


if __name__ == "__main__":
    sample_size_term()
    dependent_observations()
    nested_refinement()
    sharpness()
