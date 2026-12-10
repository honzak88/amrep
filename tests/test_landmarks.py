import numpy as np
import pytest

import amrep


def naive_cover(X, eps):
    L = []
    for x in X:
        if not L or min(((x - l) ** 2).sum() for l in L) > eps * eps:
            L.append(x)
    return np.array(L)


def test_greedy_cover_equals_the_row_by_row_algorithm():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 2))
    for eps in (0.15, 0.4, 1.5):
        L = amrep.greedy_cover(X, eps)
        assert np.array_equal(L, naive_cover(X, eps))
        assert amrep.covering_radius(X, L) <= eps
        d = amrep.sq_dists(L)
        assert d[np.triu_indices(len(L), 1)].min() > eps * eps


def test_greedy_cover_limits_and_shuffling():
    X = np.random.default_rng(0).normal(size=(2000, 3))
    with pytest.raises(ValueError):
        amrep.greedy_cover(X, 0.05, max_landmarks=10)
    with pytest.raises(ValueError):
        amrep.greedy_cover(X, 0.0)
    shuffled = amrep.greedy_cover(X, 0.5, random_state=1)
    assert amrep.covering_radius(X, shuffled) <= 0.5


def test_farthest_point_cover():
    X = np.random.default_rng(0).normal(size=(3000, 3))
    L, radius = amrep.farthest_point_cover(X, 64, random_state=0)
    assert len(L) == 64 and np.isclose(radius, amrep.covering_radius(X, L))
    d = amrep.sq_dists(L)
    assert np.sqrt(d[np.triu_indices(64, 1)].min()) >= radius - 1e-9
    few, r0 = amrep.farthest_point_cover(np.repeat(X[:5], 10, axis=0), 20)
    assert len(few) == 5 and r0 == 0.0


def test_kmeans_landmarks():
    rng = np.random.default_rng(0)
    centres = rng.normal(scale=6, size=(20, 4))
    X = centres[rng.integers(20, size=6000)] + rng.normal(scale=0.3, size=(6000, 4))
    L = amrep.kmeans_landmarks(X, 20, random_state=0)
    assert L.shape == (20, 4) and len(np.unique(L, axis=0)) == 20

    def distortion(P):
        return amrep.sq_dists(X, P).min(1).mean()
    assert distortion(L) < 0.5 * distortion(amrep.uniform_landmarks(X, 20, random_state=0))
    assert distortion(L) < 1.3 * 4 * 0.3 ** 2                      # one centre per cluster
    with pytest.warns(UserWarning):
        assert len(amrep.kmeans_landmarks(X[:7], 50)) == 7


def test_uniform_landmarks_are_distinct_training_points():
    X = np.repeat(np.random.default_rng(0).normal(size=(40, 2)), 5, axis=0)
    L = amrep.uniform_landmarks(X, 30, random_state=0)
    assert len(L) == 30 == len(np.unique(L, axis=0))
    assert (amrep.sq_dists(L, X).min(1) < 1e-12).all()
    assert len(amrep.uniform_landmarks(X, 100, random_state=0)) == 40
