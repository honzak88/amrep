import numpy as np
import pytest

import amrep


def test_mmd2_against_the_definition():
    rng = np.random.default_rng(0)
    X, Y, g = rng.normal(size=(9, 2)), rng.normal(loc=0.5, size=(13, 2)), 0.7
    k = lambda a, b: np.exp(-g * ((a - b) ** 2).sum())
    kxx = np.array([[k(a, b) for b in X] for a in X])
    kyy = np.array([[k(a, b) for b in Y] for a in Y])
    kxy = np.array([[k(a, b) for b in Y] for a in X])
    assert np.isclose(amrep.mmd2(X, Y, g), kxx.mean() + kyy.mean() - 2 * kxy.mean())
    unbiased = (kxx.sum() - 9) / 72 + (kyy.sum() - 13) / 156 - 2 * kxy.mean()
    assert np.isclose(amrep.mmd2(X, Y, g, unbiased=True), unbiased)
    assert amrep.mmd2(X, X, g) < 1e-12 and np.isclose(amrep.mmd2(X, Y, g), amrep.mmd2(Y, X, g))


def test_pairwise_mmd2(data, exact):
    s, g = data["samples"], data["gamma"]
    for i, j in [(0, 0), (0, 1), (5, 40), (47, 3)]:
        assert np.isclose(exact[i, j], amrep.mmd2(s[i], s[j], g), atol=1e-12)
    two = amrep.pairwise_mmd2(s[:6], s[10:21], gamma=g, batch_bytes=1)
    assert np.allclose(two, exact[:6, 10:21], atol=1e-12)
    flat = amrep.pairwise_mmd2(np.concatenate(s[:6]), gamma=g, lengths_a=[len(x) for x in s[:6]])
    assert np.allclose(flat, exact[:6, :6], atol=1e-12)


def test_nearest_neighbors():
    rng = np.random.default_rng(0)
    Q, D = rng.normal(size=(30, 5)), rng.normal(size=(200, 5))
    idx, d2 = amrep.nearest_neighbors(Q, D, k=3)
    full = amrep.sq_dists(Q, D)
    assert np.array_equal(idx, np.argsort(full, axis=1)[:, :3])
    assert np.allclose(d2, np.sort(full, axis=1)[:, :3])
    assert amrep.nearest_neighbors(Q, D[:2], k=5)[0].shape == (30, 2)


def test_random_features_estimate_mmd(data, exact):
    s, g = data["samples"][:12], data["gamma"]
    est = np.mean([amrep.sq_dists(amrep.RandomFourierFeatures(2000, gamma=g, random_state=r).fit(data["train"]).transform(s))
                   for r in range(20)], axis=0)
    assert np.abs(est - exact[:12, :12]).max() < 0.01
    v = amrep.RandomFourierFeatures(64, random_state=0).fit(data["train"]).transform(s)
    assert v.shape == (12, 64)
    with pytest.raises(ValueError):
        amrep.RandomFourierFeatures(7).fit(data["train"])


def test_choose_n_landmarks(data):
    val = data["samples"]
    model, report = amrep.choose_n_landmarks(data["train"], val, candidates=(4, 16, 64, 256, 1024), gamma=data["gamma"],
                                             random_state=0)
    assert len(report) == 4                          # 256 landmarks meet the target, 1,024 are not tried
    assert report[-1]["accepted"] and all(not r["accepted"] for r in report[:-1])
    assert model.n_landmarks_ == report[-1]["n_landmarks"]
    assert np.isclose(model.certificate(val).mean(), report[-1]["rho_mean"])
    rhos = [r["rho_mean"] for r in report]
    assert rhos == sorted(rhos, reverse=True)
    none, rep2 = amrep.choose_n_landmarks(data["train"], val, candidates=(2, 4), gamma=data["gamma"], target=1e-6,
                                           random_state=0)
    assert not rep2[-1]["accepted"] and none.n_landmarks_ == 4
    auto, rep3 = amrep.choose_n_landmarks(data["train"], val, candidates=(8, 32), random_state=0)   # median kernel width
    assert len({m["n_landmarks"] for m in rep3}) == len(rep3)


def test_interpret_certificate():
    assert amrep.interpret_certificate(0.1).startswith("accept")
    assert amrep.interpret_certificate([0.2, 0.25]).startswith("grey zone")
    assert amrep.interpret_certificate(np.array([0.5])).startswith("reject")
