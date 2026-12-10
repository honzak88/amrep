import numpy as np
import pytest

import amrep


@pytest.fixture(scope="session")
def data():
    """Samples of varying size from four mixtures in three dimensions, and separate training observations."""
    samples, labels, classes = amrep.datasets.mixture_samples(4, 12, (15, 60), dim=3, random_state=0)
    rng = np.random.default_rng(1)
    train = np.concatenate([amrep.datasets.draw_sample(c, 400, rng) for c in classes])
    return {"samples": samples, "labels": labels, "classes": classes, "train": train, "gamma": 0.8}


@pytest.fixture(scope="session")
def exact(data):
    return amrep.pairwise_mmd2(data["samples"], gamma=data["gamma"])
