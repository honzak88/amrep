"""Small synthetic data for the examples and tests."""
from __future__ import annotations

import numpy as np

__all__ = ["mixture_classes", "draw_sample", "mixture_samples"]


def mixture_classes(n_classes: int, dim: int, random_state=None, spread: float = 4.0):
    """Random three-component Gaussian mixtures, one per class, as used in the synthetic experiments."""
    rng = np.random.default_rng(random_state)
    return [(rng.uniform(0, spread, (3, dim)), rng.uniform(0.2, 0.7, (3, dim)), rng.dirichlet(np.ones(3) * 2))
            for _ in range(n_classes)]


def draw_sample(cls, n: int, random_state=None) -> np.ndarray:
    """``n`` observations from one mixture of :func:`mixture_classes`."""
    rng = np.random.default_rng(random_state)
    centres, sd, weights = cls
    comp = rng.choice(len(weights), n, p=weights)
    return centres[comp] + sd[comp] * rng.standard_normal((n, centres.shape[1]))


def mixture_samples(n_classes: int = 4, samples_per_class: int = 50, sample_size=(20, 100), dim: int = 2,
                    random_state=None):
    """Samples of varying size from ``n_classes`` Gaussian mixtures.

    Returns ``(samples, labels, classes)``: a list of ``(n_i, dim)`` arrays, the class
    of each sample, and the mixtures themselves (to draw more with :func:`draw_sample`).
    ``sample_size`` is a number or a ``(low, high)`` range.
    """
    rng = np.random.default_rng(random_state)
    classes = mixture_classes(n_classes, dim, rng)
    lo, hi = (sample_size, sample_size) if np.isscalar(sample_size) else sample_size
    samples, labels = [], []
    for c, cls in enumerate(classes):
        for _ in range(samples_per_class):
            samples.append(draw_sample(cls, int(rng.integers(lo, hi + 1)), rng))
            labels.append(c)
    return samples, np.array(labels), classes
