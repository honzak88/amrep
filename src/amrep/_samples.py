"""Bringing samples of different shapes into one flat array of observations."""
from __future__ import annotations

import numpy as np


def as_flat(samples, lengths=None):
    """Return ``(X, offsets)`` for a collection of samples.

    ``X`` has one observation per row and ``offsets`` has one more entry than there
    are samples: sample ``i`` is ``X[offsets[i]:offsets[i + 1]]``.

    Accepted inputs:

    * a list (or other sequence) of 2-D arrays, one per sample, with ``(n_i, d)`` rows;
    * a 3-D array ``(n_samples, n, d)`` for samples of equal size;
    * a 2-D array ``(N, d)`` together with ``lengths``, the sizes of consecutive samples;
    * a 2-D array without ``lengths``, which is taken as one sample.
    """
    if lengths is not None:
        X = np.asarray(samples, dtype=float)
        if X.ndim != 2:
            raise ValueError("with lengths, samples must be a 2-D array of observations")
        lengths = np.asarray(lengths)
        if lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer):
            raise ValueError("lengths must be a 1-D array of integers")
        if int(lengths.sum()) != len(X):
            raise ValueError("lengths must sum to the number of observations")
    elif isinstance(samples, np.ndarray):
        if samples.ndim == 3:
            ns, n, d = samples.shape
            X = np.ascontiguousarray(samples, dtype=float).reshape(ns * n, d)
            lengths = np.full(ns, n, dtype=np.int64)
        elif samples.ndim == 2:
            X = np.asarray(samples, dtype=float)
            lengths = np.array([len(X)], dtype=np.int64)
        else:
            raise ValueError("an array of samples must be 2-D (one sample) or 3-D (samples of equal size)")
    else:
        parts = [np.asarray(s, dtype=float) for s in samples]
        if not parts:
            raise ValueError("no samples given")
        for s in parts:
            if s.ndim != 2:
                raise ValueError("every sample must be a 2-D array with one observation per row; "
                                 "reshape one-dimensional data to (n, 1)")
        if len({s.shape[1] for s in parts}) != 1:
            raise ValueError("all samples must have the same number of columns")
        lengths = np.array([len(s) for s in parts], dtype=np.int64)
        X = parts[0] if len(parts) == 1 else np.concatenate(parts)
    if len(lengths) == 0:
        raise ValueError("no samples given")
    if (lengths <= 0).any():
        raise ValueError("every sample needs at least one observation")
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return X, offsets


def pooled(X):
    """All observations of ``X`` as one 2-D array; ``X`` is a 2-D array or a collection of samples."""
    if isinstance(X, np.ndarray) and X.ndim == 2:
        return np.asarray(X, dtype=float)
    return as_flat(X)[0]


def segment_sums(M: np.ndarray, offsets: np.ndarray, start: int, out: np.ndarray) -> None:
    """Add to ``out`` the sums of the rows of ``M`` per sample.

    ``M`` holds the rows ``start .. start + len(M)`` of the flat array described by
    ``offsets``; ``out`` has one row per sample.
    """
    stop = start + len(M)
    first = int(np.searchsorted(offsets, start, side="right")) - 1
    last = int(np.searchsorted(offsets, stop, side="left")) - 1
    starts = np.maximum(offsets[first:last + 1] - start, 0)
    out[first:last + 1] += np.add.reduceat(M, starts, axis=0)
