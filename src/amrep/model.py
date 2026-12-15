"""The AMRep embedding: one fixed-length vector per sample, with a certificate."""
from __future__ import annotations

import hashlib
from typing import NamedTuple

import numpy as np
from scipy import linalg

from ._samples import as_flat, pooled, segment_sums
from .kernels import _sq_norms, gaussian_kernel, median_gamma, sq_dists
from .landmarks import farthest_point_cover, greedy_cover, kmeans_landmarks, uniform_landmarks

__all__ = ["AMRep", "Embeddings", "Sketch", "mmd2_bounds"]


class Embeddings(NamedTuple):
    """Result of :meth:`AMRep.embed`.

    Attributes
    ----------
    vectors : ndarray of shape (n_samples, n_components)
        One embedding per sample. The squared Euclidean distance between two rows
        approximates the squared MMD between the two samples and never exceeds it.
    rho : ndarray of shape (n_samples,)
        Certificate of each sample, between 0 and 1. For two samples with
        certificates ``r1`` and ``r2`` and embedding distance ``d``, the squared MMD
        lies between ``d**2`` and ``d**2 + (r1 + r2)**2``.
    sizes : ndarray of shape (n_samples,)
        Number of observations of each sample.
    """

    vectors: np.ndarray
    rho: np.ndarray
    sizes: np.ndarray


def mmd2_bounds(a: Embeddings, b: Embeddings | None = None):
    """Lower and upper bounds on the squared MMD between all pairs of embedded samples.

    Returns ``(lower, upper)``, two arrays of shape ``(len(a.vectors), len(b.vectors))``.
    ``lower`` is the squared distance of the embeddings, ``upper`` adds
    ``(rho_i + rho_j) ** 2``. The bounds hold for the plain (biased) estimate of MMD
    and for every choice of landmarks.
    """
    b = a if b is None else b
    lower = sq_dists(a.vectors, b.vectors)
    return lower, lower + (np.asarray(a.rho)[:, None] + np.asarray(b.rho)[None, :]) ** 2


def _whitener(K: np.ndarray, jitter: float):
    """``W`` with ``W.T @ W`` equal to the inverse of ``K`` (plus a jitter on the diagonal).

    The inverse Cholesky factor is used; if the factorisation fails even with a
    jitter of ``1e-6``, the eigendecomposition is used and directions with
    negligible eigenvalues are left out, which shortens the embedding. Either way
    the embedding distance stays a lower bound on MMD and the certificate stays valid.
    """
    m = len(K)
    for tau in [float(jitter)] + [t for t in (1e-10, 1e-8, 1e-6) if t > jitter]:
        try:
            A = K.copy()
            A[np.diag_indices(m)] += tau
            C = linalg.cholesky(A, lower=True, overwrite_a=True, check_finite=False)
            W, info = linalg.lapack.dtrtri(C, lower=1, overwrite_c=1)
            if info == 0 and np.isfinite(W).all():
                return np.tril(W), tau
        except linalg.LinAlgError:
            pass
    w, U = linalg.eigh(K, check_finite=False)
    keep = w > 1e-10 * w[-1]
    return (U[:, keep] / np.sqrt(w[keep])).T.copy(), 0.0


class AMRep:
    """Fixed-landmark approximation of the maximum mean discrepancy (MMD).

    A sample, a set of observations in ``R^d``, is mapped to one vector. The
    Euclidean distance between two such vectors approximates the MMD between the
    two samples with the Gaussian kernel ``exp(-gamma * ||x - y||^2)``: it never
    exceeds it, and each sample comes with a certificate ``rho`` that bounds the
    error of every comparison the sample enters.

    Parameters
    ----------
    n_landmarks : int, default 256
        Number of landmarks, which is also the length of the vectors. For
        ``landmarks="cover"`` with ``epsilon`` it is the largest number allowed.
    gamma : float or "median", default "median"
        Kernel width. ``"median"`` takes one over the median squared distance of
        the training observations.
    landmarks : {"kmeans", "cover", "uniform"} or ndarray, default "kmeans"
        How the landmarks are chosen from the training observations. ``"kmeans"``
        places them at the centres of a k-means clustering. ``"cover"`` builds a
        cover: farthest-first with exactly ``n_landmarks`` landmarks, or, if
        ``epsilon`` is given, the greedy cover of that radius. ``"uniform"`` draws
        training observations at random. An array is used as the landmark set as it is.
    epsilon : float, optional
        Radius of the greedy cover; only with ``landmarks="cover"``.
    jitter : float, default 1e-10
        Added to the diagonal of the kernel matrix of the landmarks; raised
        automatically if the matrix is too ill-conditioned to factorise.
    max_fit_points : int or None, default 20000
        At most this many training observations, drawn at random, are used for
        k-means and for uniform landmarks. A cover always uses all of them.
    random_state : int, Generator or None
        Seed for the choice of landmarks.
    batch_bytes : int, default 4 MiB
        Size of the blocks of kernel values that are processed at a time. Small
        blocks stay in the processor cache, which is what makes embedding fast;
        there is rarely a reason to change this.

    Attributes
    ----------
    landmarks_ : ndarray of shape (n_landmarks_, d)
    gamma_ : float
    n_landmarks_ : int
    n_components_ : int
        Length of the vectors; equals ``n_landmarks_`` unless the kernel matrix was
        numerically rank-deficient.
    whitener_ : ndarray of shape (n_components_, n_landmarks_)
    jitter_ : float
    covering_radius_ : float or None
        For cover landmarks, the radius within which every training observation has a landmark.
    rho_bound_ : float or None
        For cover landmarks, the bound ``sqrt(1 - exp(-2 * gamma * radius**2))`` on the
        certificate of every sample whose observations lie within the covering radius.

    Examples
    --------
    >>> model = AMRep(n_landmarks=64, random_state=0).fit(training_observations)
    >>> emb = model.embed(samples)                      # vectors and certificates
    >>> d2 = amrep.sq_dists(emb.vectors)                # approximates squared MMD, from below
    """

    def __init__(self, n_landmarks: int = 256, *, gamma="median", landmarks="kmeans", epsilon: float | None = None,
                 jitter: float = 1e-10, max_fit_points: int | None = 20000, random_state=None,
                 batch_bytes: int = 1 << 22):
        self.n_landmarks = n_landmarks
        self.gamma = gamma
        self.landmarks = landmarks
        self.epsilon = epsilon
        self.jitter = jitter
        self.max_fit_points = max_fit_points
        self.random_state = random_state
        self.batch_bytes = batch_bytes

    # ------------------------------------------------------------------ parameters

    _PARAMS = ("n_landmarks", "gamma", "landmarks", "epsilon", "jitter", "max_fit_points", "random_state",
               "batch_bytes")

    def get_params(self, deep: bool = True) -> dict:
        """Constructor parameters as a dictionary, as in scikit-learn; ``deep`` is accepted and ignored."""
        return {k: getattr(self, k) for k in self._PARAMS}

    def set_params(self, **params) -> "AMRep":
        """Set constructor parameters by name and return the model; it must be fitted again afterwards."""
        for k, v in params.items():
            if k not in self._PARAMS:
                raise ValueError(f"unknown parameter {k!r}")
            setattr(self, k, v)
        return self

    def __repr__(self) -> str:
        how = "array" if isinstance(self.landmarks, np.ndarray) else repr(self.landmarks)
        fitted = f", fitted: {self.n_landmarks_} landmarks, gamma={self.gamma_:.4g}" if hasattr(self, "whitener_") else ""
        return f"AMRep(n_landmarks={self.n_landmarks}, gamma={self.gamma!r}, landmarks={how}{fitted})"

    # ------------------------------------------------------------------ fitting

    def fit(self, X, y=None) -> "AMRep":
        """Choose the landmarks from the training observations and prepare the embedding.

        ``X`` is a 2-D array with one observation per row, or a collection of samples
        (see :meth:`embed`), whose observations are pooled. The landmarks are fixed
        from here on; embeddings are comparable only if they come from the same
        fitted model.
        """
        X = pooled(X)
        if X.ndim != 2 or len(X) == 0:
            raise ValueError("X must hold at least one observation")
        if not np.isfinite(X).all():
            raise ValueError("X contains NaN or infinite values")
        rng = np.random.default_rng(self.random_state)
        if isinstance(self.gamma, str):
            if self.gamma != "median":
                raise ValueError("gamma must be a positive number or 'median'")
            gamma = median_gamma(X, random_state=rng)
        else:
            gamma = float(self.gamma)
            if not gamma > 0:
                raise ValueError("gamma must be positive")
        radius = None
        how = self.landmarks
        if isinstance(how, str):
            sub = X
            if how in ("kmeans", "uniform") and self.max_fit_points is not None and len(X) > self.max_fit_points:
                sub = X[rng.choice(len(X), self.max_fit_points, replace=False)]
            if how == "kmeans":
                L = kmeans_landmarks(sub, self.n_landmarks, max_points=None, random_state=rng)
            elif how == "uniform":
                L = uniform_landmarks(sub, self.n_landmarks, random_state=rng)
            elif how == "cover":
                if self.epsilon is None:
                    L, radius = farthest_point_cover(X, self.n_landmarks, random_state=rng)
                else:
                    L = greedy_cover(X, self.epsilon, max_landmarks=self.n_landmarks)
                    radius = float(self.epsilon)
            else:
                raise ValueError("landmarks must be 'kmeans', 'cover', 'uniform' or an array")
        else:
            L = np.array(how, dtype=float)
            if L.ndim != 2 or L.shape[1] != X.shape[1]:
                raise ValueError("an array of landmarks must have one landmark per row and as many columns as X")
            L = L[np.sort(np.unique(L, axis=0, return_index=True)[1])]
        if self.epsilon is not None and not (isinstance(how, str) and how == "cover"):
            raise ValueError("epsilon is used only with landmarks='cover'")
        return self._prepare(L, gamma, radius)

    def _prepare(self, L: np.ndarray, gamma: float, radius: float | None, whitener=None) -> "AMRep":
        L = np.ascontiguousarray(L, dtype=float)
        if whitener is None:
            W, tau = _whitener(gaussian_kernel(L, L, gamma), self.jitter)
        else:
            W, tau = np.ascontiguousarray(whitener, dtype=float), float(self.jitter)
        self.landmarks_ = L
        self.gamma_ = float(gamma)
        self.whitener_ = W
        # a triangular whitener is applied in place with half the arithmetic of a general product
        self._triangular = W.shape[0] == W.shape[1] and not np.triu(W, 1).any()
        self.jitter_ = tau
        self.n_landmarks_ = len(L)
        self.n_components_ = len(W)
        self.n_features_in_ = L.shape[1]
        self.covering_radius_ = radius
        self.rho_bound_ = None if radius is None else float(np.sqrt(-np.expm1(-2.0 * gamma * radius ** 2)))
        self._scaled = 2.0 * gamma * L
        self._gl2 = gamma * _sq_norms(L)
        h = hashlib.sha1()
        h.update(np.float64(gamma).tobytes())
        h.update(L.tobytes())
        self.fingerprint_ = h.hexdigest()
        return self

    def _check(self, X: np.ndarray) -> None:
        if not hasattr(self, "whitener_"):
            raise RuntimeError("this AMRep instance is not fitted yet; call fit first")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"observations have {X.shape[1]} columns, the model was fitted with {self.n_features_in_}")

    # ------------------------------------------------------------------ embedding

    def _kernel(self, X: np.ndarray) -> np.ndarray:
        """Kernel values between the rows of ``X`` and the landmarks."""
        K = X @ self._scaled.T                       # 2 * gamma * <x, l>
        K -= (self.gamma_ * _sq_norms(X))[:, None]
        K -= self._gl2[None, :]
        np.minimum(K, 0.0, out=K)                    # the exponent is -gamma * ||x - l||^2 <= 0
        np.exp(K, out=K)
        return K

    def features(self, X) -> np.ndarray:
        """Whitened features of single observations, one row per row of ``X``.

        The embedding of a sample is the mean of the features of its observations.
        """
        X = np.atleast_2d(np.asarray(X, dtype=float))
        self._check(X)
        return self._whiten(self._kernel(X))

    def _whiten(self, K: np.ndarray) -> np.ndarray:
        """``K @ whitener_.T`` for a C-ordered array of kernel values; ``K`` may be overwritten."""
        if self._triangular and K.flags.c_contiguous:
            # K.T is Fortran-ordered and whitener_.T is the upper-triangular factor in Fortran order,
            # so BLAS computes whitener_ @ K.T in the memory of K
            return linalg.blas.dtrmm(1.0, self.whitener_.T, K.T, side=0, lower=0, trans_a=1, overwrite_b=1).T
        return K @ self.whitener_.T

    def _run(self, samples, lengths, certificate: bool, max_obs, random_state):
        X, offsets = as_flat(samples, lengths)
        self._check(X)
        sizes = np.diff(offsets)
        ns, m = len(sizes), self.n_landmarks_
        phi = np.zeros((ns, m))
        qsum = np.zeros(ns)
        count = sizes.astype(float)
        mask = None
        sid = None
        if certificate:
            sid = np.repeat(np.arange(ns), sizes)
            if max_obs is not None and (sizes > max_obs).any():
                rng = np.random.default_rng(random_state)
                rank = np.empty(len(X))
                rank[np.lexsort((rng.random(len(X)), sid))] = np.arange(len(X))
                mask = rank - offsets[:-1][sid] < max_obs
                count = np.minimum(sizes, max_obs).astype(float)
        step = max(1, int(self.batch_bytes // (16 * max(m, 1))))
        Wt = self.whitener_.T
        for a in range(0, len(X), step):
            K = self._kernel(X[a:a + step])
            segment_sums(K, offsets, a, phi)
            if certificate:
                rows = slice(a, a + len(K))
                if mask is not None:
                    pick = mask[rows]
                    K = K[pick]
                    ids = sid[rows][pick]
                else:
                    ids = sid[rows]
                if len(K):
                    Z = self._whiten(K)
                    qsum += np.bincount(ids, weights=np.einsum("ij,ij->i", Z, Z), minlength=ns)
        phi /= sizes[:, None]
        vectors = phi @ Wt
        rho = np.sqrt(np.clip(1.0 - qsum / count, 0.0, 1.0)) if certificate else None
        return vectors, rho, sizes

    def transform(self, samples, lengths=None) -> np.ndarray:
        """Embeddings of the samples, one row per sample, without certificates.

        This is the fast path. See :meth:`embed` for the accepted inputs.
        """
        return self._run(samples, lengths, False, None, None)[0]

    def embed(self, samples, lengths=None, *, max_obs: int | None = None, random_state=None) -> Embeddings:
        """Embeddings and certificates of the samples.

        Parameters
        ----------
        samples : list of 2-D arrays, 3-D array, or 2-D array
            A list with one ``(n_i, d)`` array per sample; or an array of shape
            ``(n_samples, n, d)`` for samples of equal size; or one ``(N, d)`` array
            of observations with ``lengths``. A 2-D array without ``lengths`` is one sample.
        lengths : 1-D array of int, optional
            Sizes of consecutive samples in a flat 2-D array of observations.
        max_obs : int, optional
            The certificate costs more than the embedding. With ``max_obs`` it is
            estimated from at most that many observations of each sample, drawn at
            random; the embedding always uses all observations.
        random_state : int, Generator or None
            Seed for that draw.

        Returns
        -------
        Embeddings
            ``vectors``, ``rho`` and ``sizes``.
        """
        return Embeddings(*self._run(samples, lengths, True, max_obs, random_state))

    def certificate(self, samples, lengths=None, *, max_obs: int | None = None, random_state=None) -> np.ndarray:
        """Certificates ``rho`` of the samples; see :meth:`embed`."""
        return self._run(samples, lengths, True, max_obs, random_state)[1]

    def sketch(self) -> "Sketch":
        """An empty running embedding of one sample, to be updated as observations arrive."""
        if not hasattr(self, "whitener_"):
            raise RuntimeError("this AMRep instance is not fitted yet; call fit first")
        return Sketch(self)

    # ------------------------------------------------------------------ persistence

    def save(self, path) -> None:
        """Write the fitted model (landmarks, kernel width, whitener) to an ``.npz`` file."""
        if not hasattr(self, "whitener_"):
            raise RuntimeError("this AMRep instance is not fitted yet; call fit first")
        np.savez(path, landmarks=self.landmarks_, gamma=self.gamma_, whitener=self.whitener_, jitter=self.jitter_,
                 covering_radius=np.nan if self.covering_radius_ is None else self.covering_radius_,
                 batch_bytes=self.batch_bytes)

    @classmethod
    def load(cls, path) -> "AMRep":
        """Read a model written by :meth:`save`. Its embeddings equal those of the saved model."""
        with np.load(path) as z:
            L, gamma, W = z["landmarks"], float(z["gamma"]), z["whitener"]
            radius = float(z["covering_radius"])
            model = cls(len(L), gamma=gamma, landmarks=L, jitter=float(z["jitter"]), batch_bytes=int(z["batch_bytes"]))
        return model._prepare(L, gamma, None if np.isnan(radius) else radius, whitener=W)


class Sketch:
    """Running embedding of one sample.

    Observations can be added one at a time or in batches, and two sketches of the
    same model can be merged; the result equals the embedding of all observations
    seen. Create one with :meth:`AMRep.sketch`.
    """

    def __init__(self, model: AMRep):
        self.model = model
        self.n = 0
        self._sum = np.zeros(model.n_components_)
        self._q = 0.0

    def update(self, X) -> "Sketch":
        """Add the observations in the rows of ``X`` (or a single observation)."""
        Z = self.model.features(X)
        self._sum += Z.sum(0)
        self._q += float(np.einsum("ij,ij->", Z, Z))
        self.n += len(Z)
        return self

    def merge(self, other: "Sketch") -> "Sketch":
        """Add the observations seen by another sketch of the same model."""
        if other.model.fingerprint_ != self.model.fingerprint_:
            raise ValueError("sketches of different models cannot be merged")
        self._sum += other._sum
        self._q += other._q
        self.n += other.n
        return self

    def copy(self) -> "Sketch":
        """An independent sketch of the same model with the same observations seen so far."""
        s = Sketch(self.model)
        s.n, s._sum, s._q = self.n, self._sum.copy(), self._q
        return s

    @property
    def vector(self) -> np.ndarray:
        """Embedding of the observations seen so far."""
        if self.n == 0:
            raise ValueError("the sketch has seen no observations")
        return self._sum / self.n

    @property
    def rho(self) -> float:
        """Certificate of the observations seen so far."""
        if self.n == 0:
            raise ValueError("the sketch has seen no observations")
        return float(np.sqrt(min(max(1.0 - self._q / self.n, 0.0), 1.0)))

    def embedding(self) -> Embeddings:
        """The sketch as an :class:`Embeddings` with one row."""
        return Embeddings(self.vector[None, :], np.array([self.rho]), np.array([self.n]))

    def __repr__(self) -> str:
        return f"Sketch(n={self.n})"
