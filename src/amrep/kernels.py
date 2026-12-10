"""Gaussian kernel, squared distances and the median heuristic for the kernel width."""
from __future__ import annotations

import numpy as np

__all__ = ["sq_dists", "gaussian_kernel", "median_gamma"]


def _sq_norms(X: np.ndarray) -> np.ndarray:
    return np.einsum("ij,ij->i", X, X)


def sq_dists(A, B=None) -> np.ndarray:
    """Squared Euclidean distances between the rows of ``A`` and the rows of ``B``.

    With ``B`` omitted, the distances are among the rows of ``A``. Applied to AMRep
    embeddings, the result approximates the squared MMD between the samples and
    never exceeds it.
    """
    A = np.asarray(A, dtype=float)
    B = A if B is None else np.asarray(B, dtype=float)
    D = A @ B.T
    D *= -2.0
    D += _sq_norms(A)[:, None]
    D += _sq_norms(B)[None, :]
    np.maximum(D, 0.0, out=D)
    return D


def gaussian_kernel(X, Y, gamma: float) -> np.ndarray:
    """Kernel matrix ``exp(-gamma * ||x - y||^2)`` between the rows of ``X`` and of ``Y``."""
    K = sq_dists(X, Y)
    K *= -float(gamma)
    np.exp(K, out=K)
    return K


def median_gamma(X, max_points: int = 2000, random_state=0) -> float:
    """Kernel width by the median heuristic: one over the median squared distance.

    The median is taken over all pairs of at most ``max_points`` observations drawn
    at random from the rows of ``X``. It is a starting point; the width that suits
    a task is usually found by trying a few multiples of it.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError("X must be a 2-D array with one observation per row")
    if len(X) > max_points:
        rng = np.random.default_rng(random_state)
        X = X[rng.choice(len(X), max_points, replace=False)]
    D = sq_dists(X)
    med = float(np.median(D[np.triu_indices(len(X), 1)])) if len(X) > 1 else 0.0
    if not med > 0:
        raise ValueError("the median squared distance is zero; pass gamma explicitly")
    return 1.0 / med
