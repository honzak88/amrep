# AGENTS.md

Instructions for coding agents that use `amrep` in a project or work inside this repository. People in a hurry can
read it too: it is the shortest correct account of how to use the package.

## What the package does

A *sample* is a set of observations, an array of shape `(n, d)`. `amrep` maps every sample to one vector of fixed
length so that the Euclidean distance between two vectors approximates the maximum mean discrepancy (MMD, Gaussian
kernel) between the two samples. The distance never exceeds MMD, and every sample comes with a certificate `rho`
between 0 and 1 that bounds the error.

Use it when many samples are compared with one another: nearest-neighbour search over sets, clustering or
classifying sets, monitoring a stream for drift. For one comparison of two samples, compute MMD directly with
`amrep.mmd2(X, Y, gamma)`.

## Install

```
pip install amrep
```

The import name is `amrep`. It needs Python 3.9 or later, NumPy and SciPy, and nothing else.

## Minimal correct usage

This block runs as it stands. Replace the synthetic data by your own list of `(n_i, d)` arrays.

```python
import numpy as np
import amrep

# 200 samples, each an (n_i, 2) array with 20 to 100 observations
samples, labels, _ = amrep.datasets.mixture_samples(n_classes=4, samples_per_class=50, random_state=0)

# keep some samples out of fitting; the certificate is judged on those
fit_samples, new_samples = samples[::2], samples[1::2]

model = amrep.AMRep(n_landmarks=256, random_state=0).fit(np.concatenate(fit_samples))

emb = model.embed(new_samples)                  # emb.vectors: (100, 256), emb.rho: (100,)
print(amrep.interpret_certificate(emb.rho))     # starts with "accept", "grey zone" or "reject"

d2 = amrep.sq_dists(emb.vectors)                # squared distances, each at most the squared MMD
lower, upper = amrep.mmd2_bounds(emb)           # lower <= squared MMD <= upper, for every pair
idx, dist2 = amrep.nearest_neighbors(emb.vectors, emb.vectors, k=5)
```

## Rules that keep the results right

Breaking one of these gives numbers that look plausible and are wrong.

1. **One fitted model per comparison.** Vectors from two different fitted models are not comparable, not even
   with the same parameters and data. Fit once, save the model (`model.save("model.npz")`,
   `amrep.AMRep.load("model.npz")`) and embed everything with it.
2. **Fit on representative observations.** The landmarks are chosen from the data passed to `fit`. Pass
   observations pooled from samples like the ones that will be embedded later.
3. **Bring the features to comparable scales first.** The kernel treats all coordinates alike. Standardise with
   the mean and standard deviation of the training data, and apply the same transformation to every sample.
4. **Read the certificate before trusting distances**, on samples that did not take part in fitting:

   | Mean `rho` | Meaning | What to do |
   |---|---|---|
   | at most 0.15 (`amrep.ACCEPT`) | the tested range: squared distances were within 5 % of the squared MMD | use the vectors |
   | 0.15 to 0.3 | accuracy is not assured | add landmarks, or check a subset against `amrep.pairwise_mmd2` |
   | above 0.3 (`amrep.REJECT`) | the landmarks do not cover the data | add landmarks; if that does not help, use random Fourier features |

5. **Distances are squared and one-sided.** `sq_dists` returns squared distances. They are lower bounds on the
   squared MMD; `mmd2_bounds` gives the interval. Take a square root only if you need MMD itself.
6. **A 2-D array without `lengths` is one sample**, not one sample per row. Pass a list of arrays, a 3-D array
   `(n_samples, n, d)`, or a flat `(N, d)` array with `lengths=[n_1, n_2, ...]`.
7. **Keep the kernel width fixed across methods.** When comparing with exact MMD or with random features, pass
   `gamma=model.gamma_`. A different width is a different distance.
8. **Set `random_state`** when results must be reproducible; k-means landmarks depend on it.

## When the certificate is too large

```python
# try growing numbers of landmarks until the mean certificate of held-out samples is at most 0.15
model, report = amrep.choose_n_landmarks(np.concatenate(fit_samples), new_samples,
                                         candidates=(64, 256, 1024), random_state=0)
print(report[-1])                               # n_landmarks, rho_mean, rho_max, accepted

# if no number of landmarks is accepted: the same interface, a two-sided error and no certificate
rff = amrep.RandomFourierFeatures(n_features=1024, gamma=model.gamma_, random_state=0).fit(np.concatenate(fit_samples))
rff_vectors = rff.transform(new_samples)
```

## Other tasks

| Task | Call |
|---|---|
| Vectors only, without certificates (faster) | `model.transform(samples)` |
| Certificates of large samples, estimated from 200 observations each | `model.embed(samples, max_obs=200)` |
| A sample that arrives over time | `s = model.sketch(); s.update(X); s.vector, s.rho, s.n` |
| Combine parts of one sample collected in different places | `s.merge(other_sketch)` |
| Exact squared MMD, to check a subset | `amrep.pairwise_mmd2(samples, gamma=model.gamma_)` |
| A larger collection than fits a plain search | put `emb.vectors` into any index for Euclidean vectors |

`help(amrep.AMRep)` and the docstrings of the other names in `amrep.__all__` are the reference. The
[README](https://github.com/honzak88/amrep#readme) explains each step at more length, and the report
[arXiv:2612.22417](https://arxiv.org/abs/2612.22417) has the proofs and the measurements.

## Working in this repository

- `src/amrep/` is the package, `tests/` its test suite, `examples/` six runnable scripts.
- Install for development with `pip install -e ".[test]"` and run `pytest` from the repository root. All tests
  must pass before a change is finished.
- The package depends on NumPy and SciPy only. Do not add a dependency to it.
- `experiments/` holds the code and the stored results of the report. It runs on its own reference
  implementation, `experiments/amrep_reference.py`, which is kept as it was when the tables were made. Do not
  change that file or the stored results, and do not make the experiments import the package. The data sets are
  not in the repository; `experiments/README.md` says how to obtain them.
- The numbers quoted in the README were measured. Change one only after running the script that produces it.
- A release is a new `version` in `pyproject.toml` and the same `__version__` in `src/amrep/__init__.py`.
