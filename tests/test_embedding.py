"""The statements that make AMRep usable: lower bound, certificate, exactness, refinement."""
import numpy as np
import pytest
from scipy import linalg

import amrep

TOL = 1e-9


@pytest.mark.parametrize("how", ["kmeans", "cover", "uniform"])
@pytest.mark.parametrize("m", [8, 64])
def test_distance_is_a_lower_bound_and_certificate_bounds_the_gap(data, exact, how, m):
    model = amrep.AMRep(m, gamma=data["gamma"], landmarks=how, random_state=0).fit(data["train"])
    emb = model.embed(data["samples"])
    lower, upper = amrep.mmd2_bounds(emb)
    assert emb.vectors.shape == (len(data["samples"]), model.n_components_)
    assert ((emb.rho >= 0) & (emb.rho <= 1)).all()
    assert (lower <= exact + TOL).all()
    assert (exact <= upper + TOL).all()
    assert np.allclose(lower, amrep.sq_dists(emb.vectors))


def test_exact_when_every_observation_is_a_landmark(data, exact):
    points = np.unique(np.concatenate(data["samples"]), axis=0)
    model = amrep.AMRep(len(points), gamma=data["gamma"], landmarks=points, jitter=0.0).fit(points)
    emb = model.embed(data["samples"])
    assert np.abs(amrep.sq_dists(emb.vectors) - exact).max() < 1e-5
    assert emb.rho.max() < 1e-2


def test_more_landmarks_never_lower_the_distance(data):
    big = amrep.uniform_landmarks(data["train"], 120, random_state=3)
    d_small = amrep.sq_dists(amrep.AMRep(gamma=data["gamma"], landmarks=big[:30]).fit(data["train"]).transform(data["samples"]))
    d_big = amrep.sq_dists(amrep.AMRep(gamma=data["gamma"], landmarks=big).fit(data["train"]).transform(data["samples"]))
    assert (d_small <= d_big + 1e-7).all()


def test_transform_embed_and_features_agree(data):
    model = amrep.AMRep(40, gamma=data["gamma"], random_state=0).fit(data["train"])
    emb = model.embed(data["samples"])
    assert np.allclose(model.transform(data["samples"]), emb.vectors, atol=1e-13)
    assert np.allclose(model.certificate(data["samples"]), emb.rho, atol=1e-13)
    x = data["samples"][5]
    z = model.features(x)
    assert np.allclose(z.mean(0), emb.vectors[5], atol=1e-12)
    assert np.isclose(np.sqrt(max(1 - (z ** 2).sum(1).mean(), 0)), emb.rho[5], atol=1e-10)
    assert (emb.sizes == [len(s) for s in data["samples"]]).all()


def test_order_of_observations_does_not_matter(data):
    model = amrep.AMRep(40, gamma=data["gamma"], random_state=0).fit(data["train"])
    x = data["samples"][0]
    a, b = model.embed(x), model.embed(x[::-1].copy())
    assert np.allclose(a.vectors, b.vectors, atol=1e-13) and np.allclose(a.rho, b.rho, atol=1e-12)


def test_block_size_does_not_change_the_result(data):
    kw = dict(gamma=data["gamma"], landmarks=amrep.uniform_landmarks(data["train"], 50, random_state=0))
    a = amrep.AMRep(batch_bytes=1 << 28, **kw).fit(data["train"]).embed(data["samples"])
    b = amrep.AMRep(batch_bytes=1, **kw).fit(data["train"]).embed(data["samples"])
    assert np.allclose(a.vectors, b.vectors, atol=1e-12) and np.allclose(a.rho, b.rho, atol=1e-10)


def test_certificate_from_a_subset_of_observations(data):
    rng = np.random.default_rng(5)
    big = [amrep.datasets.draw_sample(c, 600, rng) for c in data["classes"]] + [data["samples"][0]]
    model = amrep.AMRep(16, gamma=data["gamma"], random_state=0).fit(data["train"])
    full, part = model.embed(big), model.embed(big, max_obs=150, random_state=0)
    assert np.allclose(full.vectors, part.vectors, atol=1e-13)          # the embedding uses every observation
    assert np.isclose(full.rho[-1], part.rho[-1], atol=1e-12)           # small sample: nothing is left out
    assert np.abs(full.rho[:-1] - part.rho[:-1]).max() < 0.05
    assert not np.allclose(full.rho[:-1], part.rho[:-1], atol=1e-12)


def test_fallback_when_the_factorisation_fails(data, exact, monkeypatch):
    def fail(*args, **kwargs):
        raise linalg.LinAlgError("forced")
    monkeypatch.setattr(linalg, "cholesky", fail)
    model = amrep.AMRep(30, gamma=data["gamma"], random_state=0).fit(data["train"])
    assert not model._triangular and model.jitter_ == 0.0
    emb = model.embed(data["samples"])
    lower, upper = amrep.mmd2_bounds(emb)
    assert (lower <= exact + TOL).all() and (exact <= upper + TOL).all()
    monkeypatch.undo()
    ref = amrep.AMRep(gamma=data["gamma"], landmarks=model.landmarks_).fit(data["train"]).embed(data["samples"])
    assert np.abs(amrep.sq_dists(ref.vectors) - lower).max() < 1e-6     # same distances, another basis


def test_cover_reports_its_radius_and_bound(data):
    model = amrep.AMRep(50, gamma=data["gamma"], landmarks="cover", random_state=0).fit(data["train"])
    assert np.isclose(model.covering_radius_, amrep.covering_radius(data["train"], model.landmarks_))
    assert np.isclose(model.rho_bound_, np.sqrt(1 - np.exp(-2 * data["gamma"] * model.covering_radius_ ** 2)))
    covered = [data["train"][i:i + 20] for i in range(0, 400, 20)]       # samples of training observations
    assert (model.certificate(covered) <= model.rho_bound_ + 1e-9).all()
    eps = 1.2 * model.covering_radius_
    greedy = amrep.AMRep(500, gamma=data["gamma"], landmarks="cover", epsilon=eps).fit(data["train"])
    assert amrep.covering_radius(data["train"], greedy.landmarks_) <= eps + 1e-12
    with pytest.raises(ValueError):
        amrep.AMRep(5, gamma=data["gamma"], landmarks="cover", epsilon=0.1).fit(data["train"])


def test_median_gamma_is_the_default(data):
    model = amrep.AMRep(20, random_state=0).fit(data["train"])
    d = amrep.sq_dists(data["train"])
    assert np.isclose(model.gamma_, 1 / np.median(d[np.triu_indices(len(d), 1)]), rtol=0.2)
