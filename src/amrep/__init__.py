"""AMRep: one fixed-length vector per sample, whose Euclidean distances approximate MMD.

A sample is a set of observations in ``R^d``. :class:`AMRep` maps each sample to a
vector such that the distance between two vectors approximates the maximum mean
discrepancy (MMD) between the two samples with a Gaussian kernel. The distance never
exceeds MMD, and every sample carries a certificate that bounds the error of each
comparison it enters.

    >>> import amrep
    >>> model = amrep.AMRep(n_landmarks=256, random_state=0).fit(training_observations)
    >>> emb = model.embed(samples)                       # emb.vectors, emb.rho
    >>> d2 = amrep.sq_dists(emb.vectors)                 # approximates squared MMD, from below
    >>> print(amrep.interpret_certificate(emb.rho))      # can the approximation be trusted here?

Rules that keep the results right:

* Vectors are comparable only if they come from the same fitted model.
* Fit on observations that represent the data to be embedded, and judge the
  certificate on samples that did not take part in fitting.
* The kernel treats all coordinates alike: bring the features to comparable
  scales first, with statistics taken from the training data.
* Read the certificate before trusting distances. A mean ``rho`` of at most 0.15
  (``amrep.ACCEPT``) is the tested range. Above 0.3 (``amrep.REJECT``) use more
  landmarks (:func:`choose_n_landmarks`) or :class:`RandomFourierFeatures`.
* ``sq_dists`` returns squared distances. They are lower bounds on the squared
  MMD; :func:`mmd2_bounds` gives the interval for every pair.
* A 2-D array passed without ``lengths`` is one sample, not one sample per row.
"""
from . import datasets
from .kernels import gaussian_kernel, median_gamma, sq_dists
from .landmarks import covering_radius, farthest_point_cover, greedy_cover, kmeans_landmarks, uniform_landmarks
from .mmd import mmd2, nearest_neighbors, pairwise_mmd2
from .model import AMRep, Embeddings, Sketch, mmd2_bounds
from .rff import RandomFourierFeatures
from .selection import ACCEPT, REJECT, choose_n_landmarks, interpret_certificate

__version__ = "0.1.0"

__all__ = [
    "AMRep", "Embeddings", "Sketch", "RandomFourierFeatures",
    "sq_dists", "mmd2_bounds", "mmd2", "pairwise_mmd2", "nearest_neighbors",
    "choose_n_landmarks", "interpret_certificate", "ACCEPT", "REJECT",
    "kmeans_landmarks", "greedy_cover", "farthest_point_cover", "uniform_landmarks", "covering_radius",
    "gaussian_kernel", "median_gamma", "datasets", "__version__",
]
