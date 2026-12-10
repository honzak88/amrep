"""Random Fourier features: the embedding to fall back on where landmarks do not resolve the data."""
from __future__ import annotations

import numpy as np

from ._samples import as_flat, pooled, segment_sums
from .kernels import median_gamma

__all__ = ["RandomFourierFeatures"]


class RandomFourierFeatures:
    """Mean random Fourier features of a sample, for the kernel ``exp(-gamma * ||x - y||^2)``.

    The squared distance between two vectors is an estimate of the squared MMD whose
    error is two-sided, of the order of ``n_features ** -0.5``, and does not depend on
    where the data lie. There is no certificate. In the experiments on real data this
    embedding was closer to MMD than AMRep wherever the certificate of AMRep stayed
    above 0.3, and farther wherever it was at most 0.15.

    Parameters
    ----------
    n_features : int, default 1024
        Length of the vectors (even).
    gamma : float or "median"
    random_state : int, Generator or None
    """

    def __init__(self, n_features: int = 1024, *, gamma="median", random_state=None, batch_bytes: int = 1 << 22):
        self.n_features = n_features
        self.gamma = gamma
        self.random_state = random_state
        self.batch_bytes = batch_bytes

    def fit(self, X, y=None) -> "RandomFourierFeatures":
        """Draw the frequencies; ``X`` only supplies the dimension and, for ``gamma="median"``, the kernel width."""
        X = pooled(X)
        if self.n_features < 2 or self.n_features % 2:
            raise ValueError("n_features must be an even number")
        rng = np.random.default_rng(self.random_state)
        self.gamma_ = median_gamma(X, random_state=rng) if isinstance(self.gamma, str) else float(self.gamma)
        self.frequencies_ = rng.standard_normal((self.n_features // 2, X.shape[1])) * np.sqrt(2.0 * self.gamma_)
        return self

    def transform(self, samples, lengths=None) -> np.ndarray:
        """Vectors of the samples, one row per sample; inputs as for :meth:`AMRep.embed`."""
        X, offsets = as_flat(samples, lengths)
        half = len(self.frequencies_)
        out = np.zeros((len(offsets) - 1, 2 * half))
        step = max(1, int(self.batch_bytes // (24 * half)))
        for a in range(0, len(X), step):
            P = X[a:a + step] @ self.frequencies_.T
            segment_sums(np.hstack([np.cos(P), np.sin(P)]), offsets, a, out)
        out /= np.diff(offsets)[:, None] * np.sqrt(half)
        return out
