"""Experiment 7: AMRep against other embeddings of samples on thirteen real data sets (Chapter 6).

Stages, to be run in this order from the repository root (after `python3 experiments/get_data.py`):
  prepare   exact MMD between all samples of every data set for four kernel widths (cached in data/)
  decide    kernel width per split and the decision rule, written before any comparison
  compare   all embeddings at equal vector length, certificate, cost
  drift     landmarks built without some of the classes
  certify   certificate for the uniform and k-means landmarks of `compare`
  extent    extent of the data in kernel widths, and where a cover puts its landmarks
  collect   merge the per-set files into results/exp7_*.csv
Usage:  python3 experiments/exp7_real_data.py <stage> [data set ...]
Needs NumPy and scikit-learn (digit images, k-means).
"""
import csv
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from amrep_reference import cover_fps, gauss, local_dist2, mmd2_biased, pairdist2, rff, sqdist  # noqa: E402
import realdata  # noqa: E402

CODE = pathlib.Path(__file__).resolve().parent
OUT, PARTS = CODE / "results", CODE / "data" / "parts"
MULT = (0.25, 1.0, 4.0, 16.0)        # candidate kernel widths: gamma = MULT * gamma0 (median heuristic)
LENGTHS = (64, 256, 1024, 4096)      # vector lengths compared
SPLITS = 5                           # random splits into database (2/3) and query (1/3) samples
AFFORD = 4096                        # decision rule: AMRep if the cover at gamma*eps^2 = 1/4 has at most this many landmarks
NCERT = 40                           # samples per side on which the certificate is evaluated


# ---------------------------------------------------------------- helpers on ragged samples
def groups(n, maxpts):
    """Consecutive ranges of samples holding at most maxpts observations each."""
    out, s0, tot = [], 0, 0
    for i, k in enumerate(n):
        if tot and tot + k > maxpts:
            out.append((s0, i))
            s0, tot = i, 0
        tot += k
    out.append((s0, len(n)))
    return out


def pts(D, s0, s1):
    return slice(D["off"][s0], D["off"][s1 - 1] + D["n"][s1 - 1])


def points_of(D, idx):
    return np.concatenate([np.arange(D["off"][i], D["off"][i] + D["n"][i]) for i in idx])


def exact_mmd(D, gammas, maxpts=3000):
    """Plain MMD^2 between all pairs of samples, for several kernel widths at once."""
    P, n, off = D["P"], D["n"], D["off"]
    N = len(n)
    SK = np.zeros((len(gammas), N, N))
    G = groups(n, maxpts)
    sq = (P ** 2).sum(1)
    for a, (r0, r1) in enumerate(G):
        pr = pts(D, r0, r1)
        for c0, c1 in G[a:]:
            pc = pts(D, c0, c1)
            D2 = np.maximum(sq[pr, None] + sq[None, pc] - 2 * P[pr] @ P[pc].T, 0)
            for k, g in enumerate(gammas):
                B = np.add.reduceat(np.add.reduceat(np.exp(-g * D2), off[c0:c1] - off[c0], axis=1),
                                    off[r0:r1] - off[r0], axis=0)
                SK[k, r0:r1, c0:c1] = B
                SK[k, c0:c1, r0:r1] = B.T
    out = np.empty_like(SK)
    for k in range(len(gammas)):
        d = np.diag(SK[k]) / n ** 2
        out[k] = d[:, None] + d[None, :] - 2 * SK[k] / np.outer(n, n)
    return out


def gamma0(D):
    rng = np.random.default_rng(0)
    S = D["P"][rng.choice(len(D["P"]), min(2000, len(D["P"])), replace=False)]
    d2 = sqdist(S, S)[np.triu_indices(len(S), 1)]
    return 1.0 / np.median(d2[d2 > 0])


def split(y, s):
    rng = np.random.default_rng(100 + s)
    db, q = [], []
    for c in np.unique(y):
        i = rng.permutation(np.flatnonzero(y == c))
        k = max(1, int(np.ceil(2 * len(i) / 3))) if len(i) > 1 else 1
        db += list(i[:k])
        q += list(i[k:])
    return np.sort(db), np.sort(q)


def bacc(pred, y):
    return float(np.mean([np.mean(pred[y == c] == c) for c in np.unique(y)]))


def cover(M, eps, cap, seed=1):
    """Greedy cover (Algorithm 1 of the 2018 paper); stops once more than cap landmarks are needed."""
    rng = np.random.default_rng(seed)
    L = np.empty((cap + 1, M.shape[1]))
    L[0] = M[rng.integers(len(M))]
    k, e2 = 1, eps * eps
    for x in M:
        if ((L[:k] - x) ** 2).sum(1).min() > e2:
            L[k] = x
            k += 1
            if k > cap:
                return k, None
    return k, L[:k].copy()


def whiten(L, g):
    K = gauss(L, L, g)
    for tau in (1e-10, 1e-8, 1e-6):
        try:
            return K, np.linalg.inv(np.linalg.cholesky(K + tau * np.eye(len(L))))
        except np.linalg.LinAlgError:
            continue
    raise np.linalg.LinAlgError("kernel matrix of the landmarks is singular")


def phi_all(D, L, g, tau=0.0, maxpts=6000):
    """Mean kernel vector of every sample; kernel values below tau are set to zero."""
    Phi = np.empty((len(D["n"]), len(L)))
    for s0, s1 in groups(D["n"], maxpts):
        Kx = gauss(D["P"][pts(D, s0, s1)], L, g)
        if tau > 0:
            Kx[Kx < tau] = 0.0
        Phi[s0:s1] = np.add.reduceat(Kx, D["off"][s0:s1] - D["off"][s0], axis=0) / D["n"][s0:s1, None]
    return Phi


def rff_all(D, Om, maxpts=6000):
    F = np.empty((len(D["n"]), 2 * len(Om)))
    for s0, s1 in groups(D["n"], maxpts):
        F[s0:s1] = np.add.reduceat(rff(D["P"][pts(D, s0, s1)], Om), D["off"][s0:s1] - D["off"][s0], axis=0) / D["n"][s0:s1, None]
    return F


def local_all(D, L, K, g, b=16, jitter=1e-10):
    """Local projection (Proposition 5.4) of every sample: coefficient vectors, one row per sample."""
    n = D["n"]
    b = min(b, len(L))
    A = np.zeros((len(n), len(L)))
    sid = np.repeat(np.arange(len(n)), n)
    for i in range(0, len(sid), 4000):
        sl = slice(i, min(i + 4000, len(sid)))
        D2 = sqdist(D["P"][sl], L)
        idx = np.argpartition(D2, b - 1, axis=1)[:, :b]
        kx = np.exp(-g * np.take_along_axis(D2, idx, 1))
        al = np.linalg.solve(K[idx[:, :, None], idx[:, None, :]] + jitter * np.eye(b), kx[:, :, None])[:, :, 0]
        np.add.at(A, (np.repeat(sid[sl], b), idx.ravel()), (al / n[sid[sl], None]).ravel())
    return A


def rho_of(D, idx, L, W, g):
    out = []
    for i in idx:
        Z = W @ gauss(L, D["P"][D["off"][i]:D["off"][i] + D["n"][i]], g)
        out.append(np.sqrt(max(1.0 - (Z ** 2).sum(0).mean(), 0.0)))
    return np.array(out)


def metrics(D2, E, yq, yd, error=True):
    ok = E > 1e-12
    rel = np.where(ok, np.abs(D2 - E) / np.where(ok, E, 1.0), np.nan)
    nn = D2.argmin(1)
    err = [float(np.nanmedian(rel)), float(np.nanpercentile(np.nanmedian(rel, 1), 95))] if error else [float("nan")] * 2
    return err + [float(np.mean(nn == E.argmin(1))), bacc(yd[nn], yq)]


def kmeans_landmarks(U, m, seed):
    from sklearn.cluster import MiniBatchKMeans
    rng = np.random.default_rng(seed)
    S = U[rng.choice(len(U), min(len(U), 20000), replace=False)]
    C = MiniBatchKMeans(n_clusters=m, n_init=1, random_state=seed, batch_size=4096, max_iter=100).fit(S).cluster_centers_
    return np.unique(C, axis=0)


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def cache(name):
    z = np.load(CODE / "data" / f"cache_{name}.npz")
    return z["M"], float(z["g0"])


def decisions(name):
    rows = list(csv.DictReader(open(PARTS / f"decision_{name}.csv")))
    return {int(r["split"]): r for r in rows}


# ---------------------------------------------------------------- stages
def prepare(name):
    D = realdata.load(name)
    g0 = gamma0(D)
    t0 = time.time()
    M = exact_mmd(D, [m * g0 for m in MULT])
    np.savez(CODE / "data" / f"cache_{name}.npz", M=M, g0=g0)
    print(f"{name}: exact MMD for {len(D['n'])} samples and {len(MULT)} kernel widths in {time.time() - t0:.0f}s", flush=True)


H_DEC = ["data", "split", "mult", "gamma", "database_points", "cover_quarter", "verdict", "loo_bacc"]
H_COV = ["data", "g_eps2", "cover_size", "pool"]


def decide(name):
    D = realdata.load(name)
    M, g0 = cache(name)
    y = D["y"]
    rows, cov = [], []
    for s in range(SPLITS):
        db, _ = split(y, s)
        score = []
        for k in range(len(MULT)):                  # leave-one-out 1-NN with exact MMD on the database samples
            Mk = M[k][np.ix_(db, db)].copy()
            np.fill_diagonal(Mk, np.inf)
            score.append(bacc(y[db][Mk.argmin(1)], y[db]))
        k = int(np.argmax(score))
        g = MULT[k] * g0
        Pdb = D["P"][points_of(D, db)]
        size, _ = cover(Pdb, np.sqrt(0.25 / g), AFFORD)
        rows.append([name, s, MULT[k], g, len(Pdb), size if size <= AFFORD else f">{AFFORD}",
                     "AMRep" if size <= AFFORD else "RFF", round(score[k], 4)])
        if s == 0:                                  # growth of the cover with the radius, on at most 5000 observations
            rng = np.random.default_rng(7)
            S = Pdb[rng.choice(len(Pdb), min(5000, len(Pdb)), replace=False)]
            for e2 in (4, 2, 1, 0.5, 0.25, 0.125, 0.0625):
                cov.append([name, e2, min(cover(S, np.sqrt(e2 / g), len(S))[0], len(S)), len(S)])
    write(PARTS / f"decision_{name}.csv", H_DEC, rows)
    write(PARTS / f"covers_{name}.csv", H_COV, cov)
    print(f"{name}: " + "; ".join(f"split {r[1]}: {r[2]}*g0, cover {r[5]}, {r[6]}" for r in rows), flush=True)


H_CMP = ["data", "split", "tag", "method", "length", "stored", "median_rel_error", "worst5_rel_error", "same_nn",
         "bacc", "bacc_exact"]
H_CER = ["data", "split", "tag", "length", "g_eps2", "rho_query", "median_rel_error", "pairs", "below_zero",
         "above_bound", "median_gap_over_bound"]
H_COST = ["data", "length", "points_per_sample", "ms_embed_amrep", "ms_embed_rff", "us_compare", "us_exact_pair"]


def compare(name):
    D = realdata.load(name)
    M, g0 = cache(name)
    dec = decisions(name)
    y, d = D["y"], D["P"].shape[1]
    N = len(y)
    rows, cer, cost = [], [], []
    for s in range(SPLITS):
        db, q = split(y, s)
        g = float(dec[s]["gamma"])
        E = M[MULT.index(float(dec[s]["mult"]))][np.ix_(q, db)]
        yq, yd = y[q], y[db]
        exact = bacc(yd[E.argmin(1)], yq)
        Pdb = D["P"][points_of(D, db)]
        U = np.unique(Pdb, axis=0)
        rng = np.random.default_rng(1000 + s)
        todo = [(m, "fps") for m in LENGTHS if m <= len(U)]
        if dec[s]["verdict"] == "AMRep":
            todo.append((int(dec[s]["cover_quarter"]), "quarter"))
        cq, cd = rng.choice(q, min(NCERT, len(q)), replace=False), rng.choice(db, min(NCERT, len(db)), replace=False)
        iq, idb = np.searchsorted(q, cq), np.searchsorted(db, cd)
        timed = 1024 if (1024, "fps") in todo else todo[0][0]
        for m, tag in todo:
            def add(method, D2, stored, error=True):
                rows.append([name, s, tag, method, m, stored] + metrics(D2, E, yq, yd, error) + [exact])

            if tag == "fps":
                L, r = cover_fps(U, m, seed=1)
                ge2 = g * r * r
            else:
                L, ge2 = cover(Pdb, np.sqrt(0.25 / g), AFFORD)[1], 0.25
            t0 = time.perf_counter()
            K, W = whiten(L, g)
            Phi = phi_all(D, L, g)
            S = Phi @ W.T
            t_amrep = time.perf_counter() - t0
            t0 = time.perf_counter()
            D2 = pairdist2(S[q], S[db])
            t_cmp = time.perf_counter() - t0
            add("AMRep", D2, m)
            add("cover vector", pairdist2(Phi[q], Phi[db]), m, error=False)
            rq, rd = rho_of(D, cq, L, W, g), rho_of(D, cd, L, W, g)            # certificate on a subset of the samples
            gap = (E - D2)[np.ix_(iq, idb)]
            bound = (rq[:, None] + rd[None, :]) ** 2
            cer.append([name, s, tag, m, ge2, rq.mean(), rows[-2][6], gap.size, int((gap < -1e-9).sum()),
                        int((gap > bound + 1e-9).sum()), float(np.median(gap[bound > 0] / bound[bound > 0]))])
            Lu = U[rng.choice(len(U), m, replace=False)]                       # Nystrom, landmarks sampled uniformly
            Wu = whiten(Lu, g)[1]
            Su = phi_all(D, Lu, g) @ Wu.T
            add("Nystrom uniform", pairdist2(Su[q], Su[db]), m)
            if m < len(U):                                                     # Nystrom, k-means centres as landmarks
                Lk = kmeans_landmarks(U, m, 2000 + s)
                Sk = phi_all(D, Lk, g) @ whiten(Lk, g)[1].T
                add("Nystrom k-means", pairdist2(Sk[q], Sk[db]), len(Lk))
            Om = rng.standard_normal((max(m // 2, 1), d)) * np.sqrt(2 * g)     # random Fourier features of length m
            t0 = time.perf_counter()
            F = rff_all(D, Om)
            t_rff = time.perf_counter() - t0
            add("RFF", pairdist2(F[q], F[db]), 2 * len(Om))
            if tag == "quarter" or m >= 1024 or (m, tag) == todo[0] and len(todo) < 3:
                Pt = phi_all(D, L, g, tau=0.01)
                St = Pt @ W.T
                add("AMRep threshold", pairdist2(St[q], St[db]), float((Pt > 0).sum(1).mean()))
                A = local_all(D, L, K, g)
                add("AMRep local", local_dist2(A[q], A[db], K), float((A != 0).sum(1).mean()))
            if s == 0 and tag == "fps" and m == timed:
                t0 = time.perf_counter()
                pr = [(rng.choice(q), rng.choice(db)) for _ in range(30)]
                for a, b in pr:
                    mmd2_biased(D["P"][D["off"][a]:D["off"][a] + D["n"][a]], D["P"][D["off"][b]:D["off"][b] + D["n"][b]], g)
                cost.append([name, m, float(np.median(D["n"])), 1e3 * t_amrep / N, 1e3 * t_rff / N,
                             1e6 * t_cmp / D2.size, 1e6 * (time.perf_counter() - t0) / 30])
        print(f"{name}: split {s} done, {[t[0] for t in todo]}", flush=True)
    write(PARTS / f"comparison_{name}.csv", H_CMP, rows)
    write(PARTS / f"certificate_{name}.csv", H_CER, cer)
    write(PARTS / f"cost_{name}.csv", H_COST, cost)


H_DRIFT = ["data", "split", "length", "classes_left_out", "rho_kept", "rho_left_out", "rho_left_out_full_pool",
           "err_amrep_partial_pool", "err_amrep_full_pool", "err_rff"]


def drift(name):
    D = realdata.load(name)
    y, d = D["y"], D["P"].shape[1]
    C = int(y.max()) + 1
    if C < 4:
        return
    M, g0 = cache(name)
    dec = decisions(name)
    rows = []
    for s in range(SPLITS):
        db, q = split(y, s)
        g = float(dec[s]["gamma"])
        rng = np.random.default_rng(3000 + s)
        out = rng.permutation(C)[:int(np.ceil(C / 3))]
        qo, qk, dbo = q[np.isin(y[q], out)], q[~np.isin(y[q], out)], db[np.isin(y[db], out)]
        Uk = np.unique(D["P"][points_of(D, db[~np.isin(y[db], out)])], axis=0)
        Ua = np.unique(D["P"][points_of(D, db)], axis=0)
        m = min(1024, len(Uk))
        E = M[MULT.index(float(dec[s]["mult"]))][np.ix_(qo, dbo)]
        res = {}
        for key, U in (("partial", Uk), ("full", Ua)):
            L = cover_fps(U, m, seed=1)[0]
            W = whiten(L, g)[1]
            S = phi_all(D, L, g) @ W.T
            res[key] = (metrics(pairdist2(S[qo], S[dbo]), E, y[qo], y[dbo])[0],
                        rho_of(D, rng.choice(qo, min(NCERT, len(qo)), replace=False), L, W, g).mean(),
                        rho_of(D, rng.choice(qk, min(NCERT, len(qk)), replace=False), L, W, g).mean())
        F = rff_all(D, rng.standard_normal((m // 2, d)) * np.sqrt(2 * g))
        rows.append([name, s, m, len(out), res["partial"][2], res["partial"][1], res["full"][1], res["partial"][0],
                     res["full"][0], metrics(pairdist2(F[qo], F[dbo]), E, y[qo], y[dbo])[0]])
    write(PARTS / f"drift_{name}.csv", H_DRIFT, rows)
    print(f"{name}: drift done", flush=True)


H_LMK = ["data", "split", "tag", "length", "landmarks", "rho_query", "median_rel_error", "pairs", "below_zero",
         "above_bound", "median_gap_over_bound"]


def certify(name):
    """Certificate and bound of Theorem 2.4 for the uniform and the k-means landmarks of `compare`.

    The landmark sets are rebuilt by repeating the random draws of `compare` in the same order. The stage stops if
    the error of a rebuilt embedding differs from the one that `compare` stored, so its rows refer to the same sets.
    """
    D = realdata.load(name)
    M, g0 = cache(name)
    dec = decisions(name)
    y, d = D["y"], D["P"].shape[1]
    stored = {(int(r["split"]), r["tag"], int(r["length"]), r["method"]): float(r["median_rel_error"])
              for r in csv.DictReader(open(PARTS / f"comparison_{name}.csv"))}
    rows = []
    for s in range(SPLITS):
        db, q = split(y, s)
        g = float(dec[s]["gamma"])
        E = M[MULT.index(float(dec[s]["mult"]))][np.ix_(q, db)]
        U = np.unique(D["P"][points_of(D, db)], axis=0)
        rng = np.random.default_rng(1000 + s)
        todo = [(m, "fps") for m in LENGTHS if m <= len(U)]
        if dec[s]["verdict"] == "AMRep":
            todo.append((int(dec[s]["cover_quarter"]), "quarter"))
        cq, cd = rng.choice(q, min(NCERT, len(q)), replace=False), rng.choice(db, min(NCERT, len(db)), replace=False)
        iq, idb = np.searchsorted(q, cq), np.searchsorted(db, cd)
        timed = 1024 if (1024, "fps") in todo else todo[0][0]
        for m, tag in todo:
            sets = [("uniform", U[rng.choice(len(U), m, replace=False)])]
            if m < len(U):
                sets.append(("k-means", kmeans_landmarks(U, m, 2000 + s)))
            rng.standard_normal((max(m // 2, 1), d))            # the draw of the random features in `compare`
            if s == 0 and tag == "fps" and m == timed:          # the draws of its timing loop
                for _ in range(30):
                    rng.choice(q), rng.choice(db)
            for label, L in sets:
                W = whiten(L, g)[1]
                S = phi_all(D, L, g) @ W.T
                D2 = pairdist2(S[q], S[db])
                err = metrics(D2, E, y[q], y[db])[0]
                ref = stored[(s, tag, m, "Nystrom " + label)]
                if abs(err - ref) > 1e-6 * max(abs(ref), 1e-6):
                    raise RuntimeError(f"{name} split {s} {tag} {m} {label}: error {err} differs from stored {ref}")
                rq, rd = rho_of(D, cq, L, W, g), rho_of(D, cd, L, W, g)
                gap = (E - D2)[np.ix_(iq, idb)]
                bound = (rq[:, None] + rd[None, :]) ** 2
                rows.append([name, s, tag, m, label, rq.mean(), err, gap.size, int((gap < -1e-9).sum()),
                             int((gap > bound + 1e-9).sum()), float(np.median(gap[bound > 0] / bound[bound > 0]))])
        print(f"{name}: split {s} certified, {[t[0] for t in todo]}", flush=True)
    write(PARTS / f"landmarks_{name}.csv", H_LMK, rows)


H_EXT = ["data", "kernel_width_sd", "largest_coordinate", "obs_beyond_3sd", "obs_beyond_5sd", "length", "g_eps2",
         "landmarks_beyond_3sd"]


def extent(name):
    """Extent of the standardised data in kernel widths, and where a farthest-point cover puts its landmarks.

    Kernel width and landmarks are those of the first split; the shares of observations are over the whole data set.
    """
    D = realdata.load(name)
    g = float(decisions(name)[0]["gamma"])
    db, _ = split(D["y"], 0)
    r = np.abs(D["P"]).max(1)
    U = np.unique(D["P"][points_of(D, db)], axis=0)
    m = max(k for k in LENGTHS if k <= min(len(U), 1024))
    L, rad = cover_fps(U, m, seed=1)
    write(PARTS / f"extent_{name}.csv", H_EXT, [[name, 1 / np.sqrt(g), r.max(), np.mean(r > 3), np.mean(r > 5), m,
                                                  g * rad * rad, np.mean(np.abs(L).max(1) > 3)]])
    print(f"{name}: extent done", flush=True)


def collect():
    for stem in ("decision", "covers", "comparison", "certificate", "cost", "drift", "landmarks", "extent"):
        files = [PARTS / f"{stem}_{n}.csv" for n in realdata.SETS if (PARTS / f"{stem}_{n}.csv").exists()]
        if files:
            lines = [open(files[0]).readline()] + [l for f in files for l in open(f).readlines()[1:]]
            (OUT / f"exp7_{stem}.csv").write_text("".join(lines))
            print(f"exp7_{stem}.csv: {len(lines) - 1} rows from {len(files)} data sets")


if __name__ == "__main__":
    stage = sys.argv[1]
    if stage == "collect":
        collect()
    else:
        for nm in (sys.argv[2:] or list(realdata.SETS)):
            {"prepare": prepare, "decide": decide, "compare": compare, "drift": drift, "certify": certify, "extent": extent}[stage](nm)
