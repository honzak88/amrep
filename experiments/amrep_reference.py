"""Reference implementation of AMRep used by the experiments of the paper.

This module is kept as it was when the tables of the paper were produced, so that the
experiment scripts reproduce them. It is written for clarity, not for speed. To use
AMRep in your own work, install the package `amrep` in `src/` instead; its test suite
checks the package against the routines of this module.

AMRep (Kohout and Pevny, IEEE TIFS 2018) maps a sample, a finite set of points of
R^d, to a fixed-length vector. The Euclidean distance between two such vectors
approximates the MMD between the two samples.
Notation follows Chapter 2 of the accompanying document:

    k(x, y) = exp(-g * ||x - y||^2)        Gaussian kernel, g > 0
    L                                      landmarks, one per row
    K = k(L, L)                            kernel matrix of the landmarks
    W with W^T W = (K + tau*I)^-1          whitener (inverse Cholesky factor)
    z(x) = W k(L, x)                       feature of one observation
    s(X) = mean of z over the sample       AMRep embedding of a sample X
    rho(X)^2 = 1 - mean ||z||^2            certificate of the sample
    c(X) = (mean ||z||^2 - ||s||^2)/(n-1)  sample-size term (sampling variance of s)

Only NumPy is required.
"""
import numpy as np


def sqdist(X, Y):
    """Squared Euclidean distances between the rows of X and the rows of Y."""
    return np.maximum((X ** 2).sum(1)[:, None] + (Y ** 2).sum(1)[None, :] - 2 * X @ Y.T, 0)


def gauss(X, Y, g=1.0):
    """Gaussian kernel matrix exp(-g * ||x - y||^2)."""
    return np.exp(-g * sqdist(X, Y))


def greedy_cover(M, eps, seed=0, L0=None):
    """Greedy eps-cover of the rows of M (Algorithm 1 of the 2018 paper).

    Every row of M ends up within eps of a landmark, and landmarks are more
    than eps apart. With L0 given, the cover continues from the landmarks L0,
    which yields a nested refinement.
    """
    rng = np.random.default_rng(seed)
    L = np.empty((len(M) + (0 if L0 is None else len(L0)), M.shape[1]))
    if L0 is None:
        L[0] = M[rng.integers(len(M))]
        k = 1
    else:
        L[:len(L0)] = L0
        k = len(L0)
    e2 = eps * eps
    for m in M:
        if ((L[:k] - m) ** 2).sum(1).min() > e2:
            L[k] = m
            k += 1
    return L[:k].copy()


def whitener(L, g=1.0, tau=1e-10):
    """W with W^T W = (K + tau*I)^-1, as the inverse of the lower Cholesky factor."""
    return np.linalg.inv(np.linalg.cholesky(gauss(L, L, g) + tau * np.eye(len(L))))


def embed(X, L, W, g=1.0):
    """AMRep embedding s, certificate rho and sample-size term c of the sample X."""
    Z = (W @ gauss(L, X, g)).T
    s = Z.mean(0)
    q = (Z ** 2).sum(1).mean()
    n = len(X)
    rho = float(np.sqrt(max(1.0 - q, 0.0)))
    c = float((q - s @ s) / (n - 1)) if n > 1 else float("nan")
    return s, rho, c


def mmd2_biased(X, Y, g=1.0):
    """Biased (V-statistic) estimate of the squared MMD, equation (1) of the 2018 paper."""
    return gauss(X, X, g).mean() + gauss(Y, Y, g).mean() - 2 * gauss(X, Y, g).mean()


def rff(X, Om):
    """Random Fourier features [cos, sin] / sqrt(len(Om)) for frequencies Om (one per row).

    For k(x, y) = exp(-g * ||x - y||^2) draw the rows of Om from N(0, 2*g*I).
    """
    P = X @ Om.T
    return np.hstack([np.cos(P), np.sin(P)]) / np.sqrt(len(Om))


# --- synthetic classes: three-component Gaussian mixtures ---------------------

def make_classes(d, C, rng):
    """C random three-component Gaussian mixtures in d dimensions."""
    return [(rng.uniform(0, 4, (3, d)), rng.uniform(0.2, 0.7, (3, d)), rng.dirichlet(np.ones(3) * 2))
            for _ in range(C)]


def draw(cls, n, rng):
    """A sample of n points from one mixture."""
    cent, sd, w = cls
    comp = rng.choice(3, n, p=w)
    return cent[comp] + sd[comp] * rng.standard_normal((n, cent.shape[1]))


# --- many samples of equal size: an array T of shape (samples, n, d) ---------

def chunks(n, size):
    return [slice(i, min(i + size, n)) for i in range(0, n, size)]


def pairdist2(A, B):
    """Squared Euclidean distances between the rows of A and the rows of B."""
    return np.maximum((A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T, 0)


def mmd2_fixed(Q, D, g=1.0):
    """Plain (biased) MMD^2 between every sample of Q and every sample of D."""
    def self_term(T):
        sq = (T ** 2).sum(2)
        G = np.exp(-g * np.maximum(sq[:, :, None] + sq[:, None, :] - 2 * T @ T.transpose(0, 2, 1), 0))
        return G.mean((1, 2))
    n, d = Q.shape[1], Q.shape[2]
    Pd = D.reshape(-1, d)
    cross = np.empty((len(Q), len(D)))
    for sl in chunks(len(Q), 40):
        G = gauss(Q[sl].reshape(-1, d), Pd, g)
        cross[sl] = G.reshape(sl.stop - sl.start, n, len(D), D.shape[1]).mean((1, 3))
    return self_term(Q)[:, None] + self_term(D)[None, :] - 2 * cross


def embed_fixed(T, L, W, g=1.0, tau=0.0, certificate=True):
    """AMRep embeddings of the samples in T. With tau > 0, kernel values below tau
    are set to zero before whitening (Proposition 5.3). Returns the embeddings,
    the certificates rho (NaN if not requested) and the number of non-zeros of
    the unwhitened vector phi of each sample."""
    ns, n, d = T.shape
    S = np.empty((ns, len(L))); rho = np.full(ns, np.nan); nnz = np.empty(ns)
    for sl in chunks(ns, 100):
        Kx = gauss(L, T[sl].reshape(-1, d), g)
        if tau > 0:
            Kx[Kx < tau] = 0.0
        k = sl.stop - sl.start
        phi = Kx.reshape(len(L), k, n).mean(2)
        nnz[sl] = (phi > 0).sum(0)
        S[sl] = (W @ phi).T
        if certificate:
            q = ((W @ Kx) ** 2).sum(0).reshape(k, n).mean(1)
            rho[sl] = np.sqrt(np.maximum(1 - q, 0))
    return S, rho, nnz


def local_fixed(T, L, K, g=1.0, b=4, jitter=1e-10):
    """Local projection (Proposition 5.4): every observation is projected onto the
    span of its b nearest landmarks. Returns the coefficient vectors a (one row per
    sample), rho_loc and the number of non-zero coefficients of each sample."""
    ns, n, d = T.shape
    m = len(L); b = min(b, m)
    A = np.zeros((ns, m)); p2 = np.empty(ns * n); P = T.reshape(-1, d)
    for sl in chunks(len(P), 4000):
        D2 = sqdist(P[sl], L)
        idx = np.argpartition(D2, b - 1, axis=1)[:, :b] if b < m else np.tile(np.arange(m), (D2.shape[0], 1))
        kx = np.exp(-g * np.take_along_axis(D2, idx, 1))
        Kb = K[idx[:, :, None], idx[:, None, :]] + jitter * np.eye(b)
        al = np.linalg.solve(Kb, kx[:, :, None])[:, :, 0]
        p2[sl] = 1 - (kx * al).sum(1)
        rows = np.repeat(np.arange(sl.start, sl.stop) // n, b)
        np.add.at(A, (rows, idx.ravel()), al.ravel() / n)
    return A, np.sqrt(np.maximum(p2.reshape(ns, n).mean(1), 0)), (A != 0).sum(1)


def local_dist2(Aq, Ad, K):
    """Squared local distances (a_q - a_d)^T K (a_q - a_d) between all pairs."""
    AqK = Aq @ K
    return np.maximum((AqK * Aq).sum(1)[:, None] + ((Ad @ K) * Ad).sum(1)[None, :] - 2 * AqK @ Ad.T, 0)


def rff_fixed(T, Om):
    """Random-feature mean vectors of the samples in T."""
    ns, n, d = T.shape
    return rff(T.reshape(-1, d), Om).reshape(ns, n, -1).mean(1)


def cover_fps(M, m, seed=0):
    """Farthest-point cover with exactly m landmarks: every point of M is within
    the returned radius of a landmark, and the landmarks are at least that far apart."""
    rng = np.random.default_rng(seed)
    idx = np.empty(m, dtype=int); idx[0] = rng.integers(len(M))
    dmin = ((M - M[idx[0]]) ** 2).sum(1)
    for j in range(1, m):
        idx[j] = int(dmin.argmax())
        dmin = np.minimum(dmin, ((M - M[idx[j]]) ** 2).sum(1))
    return M[idx].copy(), float(np.sqrt(dmin.max()))
