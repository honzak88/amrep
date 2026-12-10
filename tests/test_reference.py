"""The package against the reference implementation that produced the stored results of the experiments."""
import pathlib
import sys

import numpy as np
import pytest

import amrep

EXPERIMENTS = pathlib.Path(__file__).resolve().parents[1] / "experiments"
if not (EXPERIMENTS / "amrep_reference.py").exists():
    pytest.skip("the experiments folder is not available", allow_module_level=True)
sys.path.insert(0, str(EXPERIMENTS))
import amrep_reference as ref  # noqa: E402


def test_embedding_and_certificate(data):
    g = data["gamma"]
    L = ref.greedy_cover(data["train"], 0.5, seed=0)
    W = ref.whitener(L, g)
    model = amrep.AMRep(gamma=g, landmarks=L).fit(data["train"])
    emb = model.embed(data["samples"])
    for i, x in enumerate(data["samples"]):
        s, rho, _ = ref.embed(x, L, W, g)
        assert np.allclose(emb.vectors[i], s, atol=1e-10) and np.isclose(emb.rho[i], rho, atol=1e-9)


def test_equal_size_samples(data):
    g = data["gamma"]
    rng = np.random.default_rng(0)
    T = np.stack([amrep.datasets.draw_sample(data["classes"][i % 4], 30, rng) for i in range(20)])
    L, _ = ref.cover_fps(data["train"], 40, seed=0)
    S, rho, _ = ref.embed_fixed(T, L, ref.whitener(L, g), g)
    emb = amrep.AMRep(gamma=g, landmarks=L).fit(data["train"]).embed(T)
    assert np.allclose(emb.vectors, S, atol=1e-10) and np.allclose(emb.rho, rho, atol=1e-9)
    assert np.allclose(amrep.pairwise_mmd2(T[:8], T[8:], gamma=g), ref.mmd2_fixed(T[:8], T[8:], g), atol=1e-12)


def test_exact_mmd_and_random_features(data):
    g, s = data["gamma"], data["samples"]
    assert np.isclose(amrep.mmd2(s[0], s[30], g), ref.mmd2_biased(s[0], s[30], g))
    rf = amrep.RandomFourierFeatures(128, gamma=g, random_state=0).fit(data["train"])
    assert np.allclose(rf.transform(s[4])[0], ref.rff(s[4], rf.frequencies_).mean(0), atol=1e-13)


def test_covers_have_the_same_properties(data):
    eps = 0.6
    mine, theirs = amrep.greedy_cover(data["train"], eps), ref.greedy_cover(data["train"], eps, seed=0)
    for L in (mine, theirs):
        assert amrep.covering_radius(data["train"], L) <= eps
    assert abs(len(mine) - len(theirs)) <= 0.15 * len(theirs)
    a, ra = amrep.farthest_point_cover(data["train"], 30, random_state=0)
    b, rb = ref.cover_fps(data["train"], 30, seed=0)
    assert np.array_equal(a, b) and np.isclose(ra, rb)
