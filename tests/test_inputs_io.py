import numpy as np
import pytest

import amrep


@pytest.fixture(scope="module")
def model(data):
    return amrep.AMRep(32, gamma=data["gamma"], random_state=0).fit(data["train"])


def test_three_ways_to_pass_samples(model):
    rng = np.random.default_rng(0)
    T = rng.normal(size=(7, 25, 3))
    a = model.embed(T)
    b = model.embed([t for t in T])
    c = model.embed(T.reshape(-1, 3), lengths=np.full(7, 25))
    for other in (b, c):
        assert np.allclose(a.vectors, other.vectors, atol=1e-13) and np.allclose(a.rho, other.rho, atol=1e-12)
    one = model.embed(T[3])
    assert one.vectors.shape == (1, model.n_components_) and np.allclose(one.vectors[0], a.vectors[3], atol=1e-13)


def test_fit_accepts_samples(data):
    a = amrep.AMRep(16, gamma=1.0, landmarks="cover", random_state=0).fit(data["samples"])
    b = amrep.AMRep(16, gamma=1.0, landmarks="cover", random_state=0).fit(np.concatenate(data["samples"]))
    assert np.array_equal(a.landmarks_, b.landmarks_)


def test_errors(model, data):
    with pytest.raises(RuntimeError):
        amrep.AMRep().transform(data["samples"])
    with pytest.raises(ValueError):
        model.transform([np.zeros((0, 3))])
    with pytest.raises(ValueError):
        model.transform([np.zeros((4, 2))])
    with pytest.raises(ValueError):
        model.transform([np.zeros(3)])
    with pytest.raises(ValueError):
        model.transform(np.zeros((10, 3)), lengths=[4, 5])
    with pytest.raises(ValueError):
        amrep.AMRep(gamma=-1.0).fit(data["train"])
    with pytest.raises(ValueError):
        amrep.AMRep(landmarks="nearest").fit(data["train"])
    with pytest.raises(ValueError):
        amrep.AMRep(epsilon=0.5).fit(data["train"])
    with pytest.raises(ValueError):
        amrep.AMRep().fit(np.full((5, 2), np.nan))


def test_sketch_equals_batch_embedding(model, data):
    x = np.concatenate(data["samples"][:3])
    whole = model.embed(x)
    sk = model.sketch()
    for part in np.array_split(x, 7):
        sk.update(part)
    sk.update(x[0])                                   # a single observation
    again = model.embed(np.concatenate([x, x[:1]]))
    assert sk.n == len(x) + 1
    assert np.allclose(sk.vector, again.vectors[0], atol=1e-12) and np.isclose(sk.rho, again.rho[0], atol=1e-10)
    left, right = model.sketch().update(x[:40]), model.sketch().update(x[40:])
    merged = left.copy().merge(right)
    assert np.allclose(merged.vector, whole.vectors[0], atol=1e-12) and np.isclose(merged.rho, whole.rho[0], atol=1e-10)
    assert left.n == 40                               # copy() left the original untouched
    emb = merged.embedding()
    assert emb.vectors.shape == (1, model.n_components_) and emb.sizes[0] == len(x)
    other = amrep.AMRep(8, gamma=2.0, random_state=1).fit(data["train"])
    with pytest.raises(ValueError):
        left.merge(other.sketch().update(x[:5]))
    with pytest.raises(ValueError):
        model.sketch().vector


def test_save_and_load(model, data, tmp_path):
    path = tmp_path / "model.npz"
    model.save(path)
    loaded = amrep.AMRep.load(path)
    a, b = model.embed(data["samples"]), loaded.embed(data["samples"])
    assert np.array_equal(a.vectors, b.vectors) and np.array_equal(a.rho, b.rho)
    assert loaded.fingerprint_ == model.fingerprint_ and loaded.gamma_ == model.gamma_
    cover = amrep.AMRep(16, gamma=1.0, landmarks="cover", random_state=0).fit(data["train"])
    cover.save(path)
    assert np.isclose(amrep.AMRep.load(path).rho_bound_, cover.rho_bound_)


def test_parameters(model):
    params = model.get_params()
    assert params["n_landmarks"] == 32 and params["landmarks"] == "kmeans"
    clone = amrep.AMRep().set_params(**params)
    assert clone.get_params() == params and "32" in repr(model)
    with pytest.raises(ValueError):
        clone.set_params(colour="blue")
