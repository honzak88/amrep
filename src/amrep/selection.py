"""Choosing the number of landmarks by the certificate, and reading a certificate."""
from __future__ import annotations

import numpy as np

from ._samples import pooled
from .model import AMRep

__all__ = ["choose_n_landmarks", "interpret_certificate", "ACCEPT", "REJECT"]

ACCEPT = 0.15      # mean certificate up to which the embedding was within 5 % of squared MMD in the experiments
REJECT = 0.30      # mean certificate above which random features were closer to MMD in the experiments


def interpret_certificate(rho) -> str:
    """What the mean certificate of fresh samples said in the experiments on real data.

    ``rho`` is a certificate or an array of them; the mean is used. Returns one of
    ``"accept"``, ``"grey zone"`` and ``"reject"``, followed by a sentence of advice.
    The thresholds are empirical and the criterion is sufficient, not necessary: a
    certificate above 0.15 means that accuracy is not assured, not that it is absent.
    """
    r = float(np.mean(rho))
    if r <= ACCEPT:
        return (f"accept (mean rho = {r:.3f} <= {ACCEPT}): in the experiments on real data the squared distance was then "
                "within 5 % of the squared MMD")
    if r <= REJECT:
        return (f"grey zone (mean rho = {r:.3f}): errors of a few per cent are typical but not assured; "
                "add landmarks if you can")
    return (f"reject (mean rho = {r:.3f} > {REJECT}): the landmarks do not represent these samples; rebuild them "
            "from data like these, add landmarks, or use random Fourier features if the value of MMD matters")


def choose_n_landmarks(X, validation, *, candidates=(64, 256, 1024, 4096), target: float = ACCEPT,
                       lengths=None, max_obs: int | None = None, **params):
    """Fit models with growing numbers of landmarks until the certificate meets ``target``.

    Parameters
    ----------
    X : training observations (or samples to be pooled), as for :meth:`AMRep.fit`.
    validation : samples that did not contribute to ``X``, as for :meth:`AMRep.embed`.
    candidates : numbers of landmarks to try, in increasing order.
    target : accept the first model whose mean certificate on ``validation`` is at most this.
    lengths, max_obs : passed to :meth:`AMRep.embed` for ``validation``.
    **params : further parameters of :class:`AMRep` (``gamma``, ``landmarks``, ``random_state``, ...).

    Returns
    -------
    model : AMRep
        The first model that meets the target, or the last one tried if none does.
    report : list of dict
        One entry per model tried: ``n_landmarks``, ``rho_mean``, ``rho_max``, ``accepted``.
    """
    X = pooled(X)
    if "gamma" not in params or isinstance(params["gamma"], str):
        from .kernels import median_gamma
        params["gamma"] = median_gamma(X)              # the same kernel width for every candidate
    report, model = [], None
    for m in sorted(int(c) for c in candidates):
        model = AMRep(m, **params).fit(X)
        rho = model.certificate(validation, lengths, max_obs=max_obs)
        ok = bool(rho.mean() <= target)
        report.append({"n_landmarks": model.n_landmarks_, "rho_mean": float(rho.mean()), "rho_max": float(rho.max()),
                       "accepted": ok})
        if ok or model.n_landmarks_ < m:               # met the target, or the training data have no more points
            break
    return model, report
