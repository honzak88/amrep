"""Constructions of the landmark set.

``kmeans_landmarks`` follows the density of the data and reaches a given accuracy
with the fewest landmarks. ``greedy_cover`` and ``farthest_point_cover`` build the
cover of the 2018 paper, which bounds the certificate of every covered sample in
advance. ``uniform_landmarks`` draws training points at random.
"""
from __future__ import annotations

import warnings

import numpy as np

from .kernels import _sq_norms

__all__ = ["kmeans_landmarks", "greedy_cover", "farthest_point_cover", "uniform_landmarks", "covering_radius"]

_BLOCK = 1 << 22          # entries of a distance matrix held at once


def _as_points(X) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("X must be a non-empty 2-D array with one observation per row")
    return X


def _nearest(X: np.ndarray, C: np.ndarray):
    """Index of the nearest row of ``C`` and the squared distance to it, for every row of ``X``."""
    c2 = _sq_norms(C)
    labels = np.empty(len(X), dtype=np.int64)
    dmin = np.empty(len(X))
    step = max(1, _BLOCK // len(C))
    for a in range(0, len(X), step):
        P = X[a:a + step]
        D = P @ C.T
        D *= -2.0
        D += c2[None, :]
        j = D.argmin(1)
        labels[a:a + step] = j
        dmin[a:a + step] = D[np.arange(len(P)), j] + _sq_norms(P)
    np.maximum(dmin, 0.0, out=dmin)
    return labels, dmin


def covering_radius(X, landmarks) -> float:
    """Largest distance from a row of ``X`` to its nearest landmark."""
    return float(np.sqrt(_nearest(_as_points(X), _as_points(landmarks))[1].max()))


def uniform_landmarks(X, n_landmarks: int, random_state=None) -> np.ndarray:
    """``n_landmarks`` distinct rows of ``X`` drawn uniformly at random (fewer if ``X`` has fewer)."""
    X = _as_points(X)
    rng = np.random.default_rng(random_state)
    perm = rng.permutation(len(X))
    take = min(len(X), 2 * n_landmarks + 16)
    while True:
        cand = X[perm[:take]]
        _, first = np.unique(cand, axis=0, return_index=True)
        if len(first) >= n_landmarks or take == len(X):
            return cand[np.sort(first)[:n_landmarks]].copy()
        take = min(len(X), 2 * take)


def kmeans_landmarks(X, n_landmarks: int, *, n_iter: int = 15, max_points: int | None = 20000,
                     tol: float = 1e-3, random_state=None) -> np.ndarray:
    """Centres of a k-means clustering of the rows of ``X``.

    Seeding is k-means++: each new centre is a point drawn with probability
    proportional to its squared distance from the centres chosen so far, and up to
    1,024 centres the best of a few such draws is taken. Lloyd iterations follow until the quantisation error improves by less than ``tol`` (relative) or
    ``n_iter`` is reached. At most ``max_points`` rows, drawn at random, take part.
    If ``X`` has no more than ``n_landmarks`` distinct rows, those rows are returned.
    """
    X = _as_points(X)
    rng = np.random.default_rng(random_state)
    if max_points is not None and len(X) > max_points:
        X = X[rng.choice(len(X), max_points, replace=False)]
    U = np.unique(X, axis=0)
    k = int(n_landmarks)
    if k < 1:
        raise ValueError("n_landmarks must be positive")
    if k >= len(U):
        if k > len(U):
            warnings.warn(f"only {len(U)} distinct points are available for {k} landmarks", stacklevel=2)
        return U
    u2 = _sq_norms(U)
    centres = np.empty((k, U.shape[1]))
    centres[0] = U[rng.integers(len(U))]
    d2 = np.maximum(u2 + centres[0] @ centres[0] - 2.0 * (U @ centres[0]), 0.0)
    trials = 2 + int(np.log(k)) if k <= 1024 else 1
    for j in range(1, k):                           # k-means++ seeding, best of a few draws per centre
        cum = np.cumsum(d2)
        cand = np.minimum(np.searchsorted(cum, rng.random(trials) * cum[-1], side="right"), len(U) - 1)
        D = U @ U[cand].T
        D *= -2.0
        D += u2[:, None]
        D += u2[cand][None, :]
        np.minimum(D, d2[:, None], out=D)           # distances to the nearest centre if the candidate is added
        best = int(D.sum(0).argmin())
        centres[j] = U[cand[best]]
        d2 = np.maximum(D[:, best], 0.0)
        d2[cand[best]] = 0.0
    previous = np.inf
    for _ in range(n_iter):
        labels, dmin = _nearest(U, centres)
        inertia = float(dmin.sum())
        counts = np.bincount(labels, minlength=k)
        sums = np.stack([np.bincount(labels, weights=U[:, j], minlength=k) for j in range(U.shape[1])], axis=1)
        filled = counts > 0
        centres[filled] = sums[filled] / counts[filled][:, None]
        empty = np.flatnonzero(~filled)
        if len(empty):
            centres[empty] = U[np.argsort(dmin)[-len(empty):]]
        if previous - inertia <= tol * inertia:
            break
        previous = inertia
    return np.unique(centres, axis=0)


def farthest_point_cover(X, n_landmarks: int, random_state=None):
    """Cover of the rows of ``X`` with exactly ``n_landmarks`` of them, chosen farthest-first.

    Returns ``(landmarks, radius)``: every row of ``X`` lies within ``radius`` of a
    landmark, and the landmarks are at least ``radius`` apart. Fewer landmarks are
    returned if ``X`` has fewer distinct rows.
    """
    X = _as_points(X)
    rng = np.random.default_rng(random_state)
    m = min(int(n_landmarks), len(X))
    if m < 1:
        raise ValueError("n_landmarks must be positive")
    def to(i):                                      # exact zeros for repeated rows, unlike the expanded form
        diff = X - X[i]
        return np.einsum("ij,ij->i", diff, diff)

    idx = np.empty(m, dtype=np.int64)
    idx[0] = rng.integers(len(X))
    dmin = to(idx[0])
    count = 1
    for j in range(1, m):
        i = int(dmin.argmax())
        if dmin[i] <= 0.0:
            break
        idx[j] = i
        np.minimum(dmin, to(i), out=dmin)
        count += 1
    return X[idx[:count]].copy(), float(np.sqrt(dmin.max()))


def greedy_cover(X, epsilon: float, *, max_landmarks: int | None = None, random_state=None) -> np.ndarray:
    """Greedy ``epsilon``-cover of the rows of ``X`` (Algorithm 1 of the 2018 paper).

    The rows are visited in their order, or in a random order if ``random_state`` is
    given, and a row becomes a landmark when it is farther than ``epsilon`` from all
    landmarks so far. Every row therefore lies within ``epsilon`` of a landmark and
    the landmarks are more than ``epsilon`` apart. The result is the same as that of
    the row-by-row algorithm; the rows are only processed in blocks.

    Raises ``ValueError`` when more than ``max_landmarks`` landmarks would be needed.
    """
    X = _as_points(X)
    if not epsilon > 0:
        raise ValueError("epsilon must be positive")
    if random_state is not None:
        X = X[np.random.default_rng(random_state).permutation(len(X))]
    e2 = float(epsilon) ** 2
    L = np.empty((256, X.shape[1]))
    k = 0
    block = 2048
    for a in range(0, len(X), block):
        P = X[a:a + block]
        if k:
            P = P[_nearest(P, L[:k])[1] > e2]
            if len(P) == 0:
                continue
        D = P @ P.T
        D *= -2.0
        p2 = _sq_norms(P)
        D += p2[:, None]
        D += p2[None, :]
        alive = np.ones(len(P), dtype=bool)
        for i in range(len(P)):
            if alive[i]:
                if k == len(L):
                    L = np.concatenate([L, np.empty_like(L)])
                L[k] = P[i]
                k += 1
                if max_landmarks is not None and k > max_landmarks:
                    raise ValueError(f"the cover needs more than {max_landmarks} landmarks; "
                                     "use a larger epsilon or allow more landmarks")
                alive &= D[i] > e2
    return L[:k].copy()
