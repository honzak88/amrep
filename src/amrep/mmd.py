"""Exact MMD between samples, for reference and for checking an embedding."""
from __future__ import annotations

import numpy as np

from ._samples import as_flat
from .kernels import gaussian_kernel, sq_dists

__all__ = ["mmd2", "pairwise_mmd2", "nearest_neighbors"]


def mmd2(X, Y, gamma: float, unbiased: bool = False) -> float:
    """Squared MMD between two samples with the kernel ``exp(-gamma * ||x - y||^2)``.

    The default is the plain (biased) estimate, the one that AMRep approximates.
    With ``unbiased=True`` the diagonal terms are left out; that estimate can be negative.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    kxx, kyy, kxy = gaussian_kernel(X, X, gamma), gaussian_kernel(Y, Y, gamma), gaussian_kernel(X, Y, gamma)
    if unbiased:
        n, m = len(X), len(Y)
        if n < 2 or m < 2:
            raise ValueError("the unbiased estimate needs at least two observations per sample")
        return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                     - 2.0 * kxy.mean())
    return float(kxx.mean() + kyy.mean() - 2.0 * kxy.mean())


def _self_terms(X: np.ndarray, offsets: np.ndarray, gamma: float) -> np.ndarray:
    return np.array([gaussian_kernel(X[a:b], X[a:b], gamma).mean() for a, b in zip(offsets[:-1], offsets[1:])])


def pairwise_mmd2(a, b=None, *, gamma: float, lengths_a=None, lengths_b=None, batch_bytes: int = 1 << 26) -> np.ndarray:
    """Plain estimate of the squared MMD between every sample of ``a`` and every sample of ``b``.

    ``a`` and ``b`` are collections of samples as accepted by :meth:`AMRep.embed`;
    with ``b`` omitted the distances are among the samples of ``a``. The cost grows
    with the product of the numbers of observations on the two sides, which is what
    an embedding avoids.
    """
    Xa, oa = as_flat(a, lengths_a)
    same = b is None
    Xb, ob = (Xa, oa) if same else as_flat(b, lengths_b)
    if Xa.shape[1] != Xb.shape[1]:
        raise ValueError("the samples of a and b must have the same number of columns")
    na, nb = np.diff(oa), np.diff(ob)
    cross = np.zeros((len(na), len(nb)))
    step = max(1, int(batch_bytes // (8 * len(Xb))))
    for i in range(0, len(Xa), step):
        G = np.add.reduceat(gaussian_kernel(Xa[i:i + step], Xb, gamma), ob[:-1], axis=1)
        first = int(np.searchsorted(oa, i, side="right")) - 1
        last = int(np.searchsorted(oa, i + len(G), side="left")) - 1
        cross[first:last + 1] += np.add.reduceat(G, np.maximum(oa[first:last + 1] - i, 0), axis=0)
    cross /= na[:, None] * nb[None, :]
    sa = np.diag(cross).copy() if same else _self_terms(Xa, oa, gamma)
    sb = sa if same else _self_terms(Xb, ob, gamma)
    D = sa[:, None] + sb[None, :] - 2.0 * cross
    np.maximum(D, 0.0, out=D)
    return D


def nearest_neighbors(queries, database, k: int = 1):
    """The ``k`` nearest rows of ``database`` for every row of ``queries``, by Euclidean distance.

    Returns ``(indices, sq_distances)``, both of shape ``(len(queries), k)``, nearest first.
    A plain search for collections that fit in memory; for large ones, any index for
    Euclidean vectors works on the embeddings.
    """
    Q = np.asarray(queries, dtype=float)
    Db = np.asarray(database, dtype=float)
    k = min(int(k), len(Db))
    idx = np.empty((len(Q), k), dtype=np.int64)
    d2 = np.empty((len(Q), k))
    step = max(1, (1 << 24) // max(len(Db), 1))
    for a in range(0, len(Q), step):
        D = sq_dists(Q[a:a + step], Db)
        part = np.argpartition(D, k - 1, axis=1)[:, :k] if k < len(Db) else np.tile(np.arange(k), (len(D), 1))
        dp = np.take_along_axis(D, part, 1)
        order = np.argsort(dp, axis=1)
        idx[a:a + step] = np.take_along_axis(part, order, 1)
        d2[a:a + step] = np.take_along_axis(dp, order, 1)
    return idx, d2
