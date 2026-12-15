# AMRep

**One fixed-length vector per sample, whose Euclidean distances approximate the maximum mean discrepancy (MMD),
with an error certificate for every sample.**

A *sample* here is a set of observations in R^d: the packets of a network connection, the frames of a recording,
the patches of an image, a bag of instances. MMD is a distance between two such samples
([defined below](#what-mmd-is)), but computing it means comparing every observation of one with every observation
of the other. AMRep maps each sample to a vector once; after that, two samples are compared by the Euclidean
distance of their vectors.

<p align="center">
  <img src="https://raw.githubusercontent.com/honzak88/amrep/main/docs/sets-to-vectors.png" width="640"
       alt="Two sets of observations, drawn as clouds of points, and below them the two fixed-length vectors that represent them">
</p>

- The distance of two vectors **never exceeds** the MMD of the two samples (Gaussian kernel, plain estimate).
- Every sample comes with a **certificate** ρ between 0 and 1. For two samples, `d² ≤ MMD² ≤ d² + (ρ₁ + ρ₂)²`,
  so the error of each comparison is bounded without computing MMD.
- The vectors have a fixed length, can be updated as observations arrive, merged, stored, and searched with any
  tool for Euclidean vectors.

AMRep was introduced for fingerprinting network traffic by J. Kohout and T. Pevný (IEEE TIFS, 2018). This
repository holds an implementation for general use and the code of a follow-up study, which proves the
statements above, places the method among other estimators of MMD, and tests it on thirteen real data sets. The
study is written up in a report, [arXiv:2612.22417](https://arxiv.org/abs/2612.22417).

## What it is for

Use AMRep when the objects you compare are sets of observations, and what tells two objects apart is how their
observations are distributed, not any single observation. Once every set is a vector, what works on vectors works
on sets:

- **Nearest-neighbour search and retrieval.** Find the stored samples most similar to a query. Every sample is
  embedded once; a query then costs one embedding and a search among vectors, with any index for Euclidean
  distance, instead of a comparison of its observations with the observations of every stored sample. This is the
  use the method was built for.
- **Classification of sets (multiple-instance learning).** A bag of instances becomes one vector, so a
  nearest-neighbour classifier, or any other model that takes vectors, can be trained on bags. The
  [bird-song example](#a-real-case-finding-similar-bird-song-recordings) below is such a problem.
- **Clustering and maps of many samples.** The distances between all pairs of N samples need N embeddings instead
  of N² comparisons of sets.
- **Monitoring a stream.** The vector of a sample can be updated as observations arrive and merged across
  machines. Its distance to a reference vector scores how far the current data have moved (a score, not a
  calibrated test), and a rising certificate says that the data have left what the landmarks cover.

Sets of this kind occur in many places:

| Data | A sample is | Typical question |
|---|---|---|
| Network traffic | the packets of a flow, or all communication of a host with one server, each described by size, duration and timing | which application produced this traffic; which flows or servers behave alike (the original application) |
| Audio and speech | the segments or frames of a recording | which recordings sound alike; who or what is heard |
| Sensor data and time series | the readings of a recording, or its pairs of consecutive values | which activity, device or regime produced it |
| Images | the regions or patches of an image | which images show the same kind of content |
| Molecules and proteins | the conformations of a molecule, the windows of a sequence | which molecules are active (the classic multiple-instance problems) |

The experiments in this repository cover the last four kinds, on thirteen public data sets; network traffic was
evaluated in the 2018 paper. AMRep did not work equally well on all of them. Whether it works on your data is
decided by the certificate: see [When to use it, and when not](#when-to-use-it-and-when-not).

## What MMD is

The maximum mean discrepancy is a distance between probability distributions that is computed from samples. A
kernel `k` assigns to every observation `x` a feature `φ(x)` such that `k(x, y) = ⟨φ(x), φ(y)⟩`. A sample is
represented by the mean of the features of its observations, and the MMD of two samples `X = {x₁, …, xₙ}` and
`Y = {y₁, …, yₘ}` is the distance between their two means:

```math
\mathrm{MMD}^2(X, Y) = \frac{1}{n^2}\sum_{i,j} k(x_i, x_j) \;-\; \frac{2}{nm}\sum_{i,j} k(x_i, y_j) \;+\; \frac{1}{m^2}\sum_{i,j} k(y_i, y_j)
```

With the Gaussian kernel `k(x, y) = exp(-γ‖x − y‖²)` used here, two distributions have MMD zero only if they are
equal, so the value measures how differently two samples are distributed; it is the statistic of the kernel
two-sample test. The formula above is the plain (biased) estimate, which is what this package approximates and
what `amrep.mmd2` computes exactly. The standard reference is

> A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf and A. Smola.
> [A kernel two-sample test](https://www.jmlr.org/papers/v13/gretton12a.html).
> *Journal of Machine Learning Research* 13(25):723–773, 2012.

## What is in this repository

| Path | Content |
|---|---|
| [`src/amrep/`](https://github.com/honzak88/amrep/tree/main/src/amrep) | The Python package: an implementation of AMRep for general use (NumPy and SciPy only) |
| [`examples/`](https://github.com/honzak88/amrep/tree/main/examples) | Six short scripts that show how to use the package, one of them on real data |
| [`tests/`](https://github.com/honzak88/amrep/tree/main/tests) | Test suite of the package (pytest) |
| [`benchmarks/`](https://github.com/honzak88/amrep/tree/main/benchmarks) | Timing of the package against the reference implementation |
| [`experiments/`](https://github.com/honzak88/amrep/tree/main/experiments) | Code and results of every experiment of the follow-up study, with its own [README](https://github.com/honzak88/amrep/blob/main/experiments/README.md) |
| [`docs/`](https://github.com/honzak88/amrep/tree/main/docs) | The picture at the top of this README |
| [`AGENTS.md`](https://github.com/honzak88/amrep/blob/main/AGENTS.md) | Instructions for coding agents that use the package or work in the repository |

The package and the experiments are independent. The experiments use a plain reference implementation
(`experiments/amrep_reference.py`) that is kept as it was when the stored results were produced; the test
suite checks the package against it.

## Installation

```
pip install amrep
```

Python 3.9 or later with NumPy and SciPy. The package was tested with Python 3.10 (NumPy 2.2, SciPy 1.15) and
Python 3.13 (NumPy 2.5, SciPy 1.18); older versions are untested.

For the examples, the tests and the experiments, clone the repository and install from it:

```
git clone https://github.com/honzak88/amrep.git
cd amrep
pip install -e ".[test]"
```

### Using it with a coding agent

[`AGENTS.md`](https://github.com/honzak88/amrep/blob/main/AGENTS.md) is written for coding agents such as Claude Code: what the package does, a usage block
that runs as it stands, and the rules that keep the results right. An agent that works inside a clone of this
repository reads it by itself. In your own project, point the agent to it, for example:

```
Install amrep with pip. Before using it, read
https://raw.githubusercontent.com/honzak88/amrep/main/AGENTS.md and follow the rules there.
Then embed my sets of observations with amrep and find the nearest neighbours of each set.
```

The same rules are in the package itself: `help(amrep)` prints them.

## Quick start

```python
import numpy as np
import amrep

# 200 samples of 20 to 100 two-dimensional observations, and separate training observations
samples, labels, classes = amrep.datasets.mixture_samples(n_classes=4, samples_per_class=50,
                                                          sample_size=(20, 100), dim=2, random_state=0)
train = np.concatenate([amrep.datasets.draw_sample(c, 500, random_state=i) for i, c in enumerate(classes)])

model = amrep.AMRep(n_landmarks=256, gamma=2.0, random_state=0).fit(train)   # fixes the landmarks
emb = model.embed(samples)                         # emb.vectors: (200, 256), emb.rho: (200,)

print(amrep.interpret_certificate(emb.rho))        # can the approximation be trusted on these samples?
d2 = amrep.sq_dists(emb.vectors)                   # approximates squared MMD between all pairs, from below
lower, upper = amrep.mmd2_bounds(emb)              # lower <= squared MMD <= upper, for every pair
```

[`examples/01_quickstart.py`](https://github.com/honzak88/amrep/blob/main/examples/01_quickstart.py) runs this and checks it against exact MMD:

```
accept (mean rho = 0.024 <= 0.15): in the experiments on real data the squared distance was then within 5 % of the squared MMD
relative error of the squared distance: median 0.01%, largest 3.67%
the embedding distance never exceeds MMD: largest excess 8.9e-16
samples   0 and  60 (classes 0 and 1): 0.2559 <= MMD^2 <= 0.2629   (exact: 0.2560)
```

## When to use it, and when not

These are the conclusions of the follow-up study (Chapter 7 of the [report](https://arxiv.org/abs/2612.22417)). The evidence is in
[`experiments/`](https://github.com/honzak88/amrep/tree/main/experiments): the scripts,
their stored results, and `exp7_check.py`, which recomputes the numbers quoted below from the result files.

**Use AMRep** when
1. many samples are compared with one another (nearest-neighbour search, clustering, retrieval),
2. the landmarks can be built from data that look like the samples to come, and
3. the mean certificate of fresh samples is small at a number of landmarks you can afford.

**Do not use it** for a single pair of samples or a calibrated two-sample test, without representative training
data, or when the certificate stays high: random Fourier features are then closer to MMD.

What decides is the certificate, which is computed from the vectors alone. In the experiments on thirteen real
data sets:

| Mean ρ of fresh samples | Observed | What to do |
|---|---|---|
| ρ ≤ 0.15 | Squared distance within 5 % of squared MMD in all 263 cases, and closer to it than random Fourier features of the same length in every one | Use AMRep |
| 0.15 < ρ ≤ 0.3 | Median error 3 %, up to 28 % | Add landmarks if you can |
| ρ > 0.3 | Random Fourier features closer to MMD in 190 of 197 cases | Use random features, or rebuild the landmarks |

The thresholds are empirical, and the criterion is sufficient, not necessary: a certificate above 0.15 means that
accuracy is not assured, not that it is absent. The bound `MMD² ≤ d² + (ρ₁ + ρ₂)²` is a theorem and holds always;
its proof is in Chapter 2 of the [report](https://arxiv.org/abs/2612.22417), and the test suite checks it numerically.
Neither the number of coordinates of the data nor the size of a cover predicts which case applies.

## A real case: finding similar bird-song recordings

The data are 548 ten-second field recordings of bird song
([Briggs et al., 2012](https://doi.org/10.1121/1.4707424)). Each recording is a set of 2 to 43 sound segments, a
segment is described by 38 acoustic features, and the label says whether a Brown Creeper is heard (in 197 of the
recordings). The task is retrieval: for a new recording, find the most similar one in a database and take its
label. With MMD as the similarity, every segment of the query is compared with every segment of the database.
With AMRep, every recording becomes one vector.

![Error against MMD, agreement with the nearest recording of exact MMD, and balanced accuracy, for AMRep and random Fourier features with 16 to 1,024 numbers per recording](https://raw.githubusercontent.com/honzak88/amrep/main/examples/06_bird_recordings.png)

The recordings were split twenty times at random into a database (365 recordings) and queries (183). The
landmarks (k-means, the default), the width of the kernel (the median heuristic, the default) and the scaling of
the features come from the database only. Thin lines are the splits, lines with markers their means. The numbers
below are means over the splits.

- **The same answer as exact MMD.** With 1,024 numbers per recording, AMRep returns the recording that exact MMD
  returns for 97.5 % of the queries, random Fourier features of the same length for 80.7 %. AMRep was ahead in all
  twenty splits at every length.
- **The same accuracy with short vectors.** Exact MMD predicts the label with a balanced accuracy of 0.944. AMRep
  reaches 0.942 with 16 numbers per recording; random Fourier features reach 0.887 with 16 and need 512 to get
  to 0.944.
- **Errors of similar size, different in kind.** Up to 128 numbers the two embeddings are about equally far from MMD
  (12.5 % for both at 64); at 1,024 the error of AMRep is half that of random features (1.5 % against 3.0 %). An
  AMRep distance is never larger than MMD, while random features err in both directions.
- **The certificate says so without exact MMD.** The mean certificate of the queries falls from 0.50 with 16
  landmarks to 0.145 with 1,024, which is under the threshold of 0.15 from the table above.
- **A simple summary comes close on the label, not on the neighbours.** The plain mean of the segments, 38 numbers
  and no kernel, gives a balanced accuracy of 0.935 and agrees with the nearest recording of MMD for 46 % of the
  queries.
- **Time.** This collection is small, so exact MMD is cheap as well: 0.12 s for all 183 queries on two cores.
  Building 256 landmarks took 0.25 s, embedding all 548 recordings 0.06 s and the search under a millisecond.
  The gain in time comes with larger collections (see [Speed](#speed)); at this size the gain is one vector per
  recording that keeps the neighbours of MMD and works with any tool for Euclidean vectors.

This data set was chosen as a case where AMRep applies: it is one of the seven of the thirteen data sets in
[`experiments/`](https://github.com/honzak88/amrep/tree/main/experiments) on which the certificate came down to 0.15 with at most 4,096 landmarks.
[`examples/06_bird_recordings.py`](https://github.com/honzak88/amrep/blob/main/examples/06_bird_recordings.py) reproduces the measurements and the figure.

## Using the package

### Fitting

```python
model = amrep.AMRep(n_landmarks=256, gamma="median", landmarks="kmeans", random_state=0).fit(X)
```

`X` holds training observations, one per row (or a collection of samples, which is pooled). Fitting fixes the
landmarks; **vectors are comparable only if they come from the same fitted model**.

- `gamma` is the width of the kernel `exp(-gamma * ||x - y||²)`. The default takes one over the median squared
  distance of the training observations. Choose the width for your task, not for the approximation; a narrower
  kernel needs more landmarks.
- `landmarks` chooses the construction:

  | Value | Landmarks | Use it when |
  |---|---|---|
  | `"kmeans"` (default) | centres of a k-means clustering | always, unless one of the cases below applies; reaches a given accuracy with the fewest landmarks |
  | `"cover"` | a cover of the training observations: farthest-first with `n_landmarks`, or the greedy cover of radius `epsilon` (Algorithm 1 of the 2018 paper) | a bound is needed before any sample is seen (`model.rho_bound_`), for example for rare samples; not for data spread over hundreds of kernel widths |
  | `"uniform"` | training observations drawn at random | the cheapest construction is wanted |
  | an array | the rows of the array | you have your own landmarks |

### Embedding

```python
emb = model.embed(samples)            # vectors, certificates and sizes
vectors = model.transform(samples)    # vectors only: the fast path
```

Samples can be passed as a list of 2-D arrays with one `(n_i, d)` array per sample, as a 3-D array
`(n_samples, n, d)` when all samples have the same size, or as one flat `(N, d)` array with
`lengths=[n_1, n_2, ...]`. A 2-D array without `lengths` is one sample.

The certificate costs more than the vector: about `n · m²` operations for a sample of `n` observations and `m`
landmarks, against `n · m · d + m²` for the vector. For large samples, `model.embed(samples, max_obs=200)`
estimates each certificate from at most 200 observations of the sample.

### Comparing

```python
d2 = amrep.sq_dists(emb_a.vectors, emb_b.vectors)       # squared distances, a lower bound on squared MMD
lower, upper = amrep.mmd2_bounds(emb_a, emb_b)          # with the certificates: lower <= squared MMD <= upper
idx, dist2 = amrep.nearest_neighbors(queries.vectors, database.vectors, k=5)
```

`amrep.mmd2(X, Y, gamma)` and `amrep.pairwise_mmd2(samples, gamma=...)` compute exact MMD, to check an embedding
on a subset of the data.

The two bounds hold up to rounding error. With thousands of landmarks and a wide kernel the kernel matrix of the
landmarks is close to singular, and in a test with 4,096 landmarks the bounds were off by up to 3e-11.

### How many landmarks

Take the smallest number for which the certificate of samples that did not contribute landmarks is at most 0.15:

```python
model, report = amrep.choose_n_landmarks(X_train, held_out_samples, candidates=(64, 256, 1024, 4096), gamma=0.5)
```

`report` lists the mean and the largest certificate for every number tried
([`examples/03_choosing_landmarks.py`](https://github.com/honzak88/amrep/blob/main/examples/03_choosing_landmarks.py)).

### Streaming and merging

```python
sketch = model.sketch()               # running embedding of one sample
sketch.update(new_observations)       # as they arrive
sketch.merge(other_sketch)            # observations collected elsewhere with the same model
sketch.vector, sketch.rho, sketch.n
```

A certificate that rises over time says that the data have moved away from the landmarks
([`examples/04_streaming_and_drift.py`](https://github.com/honzak88/amrep/blob/main/examples/04_streaming_and_drift.py)).

### Saving

```python
model.save("model.npz")
model = amrep.AMRep.load("model.npz")
```

### When the certificate says no

```python
rff = amrep.RandomFourierFeatures(n_features=1024, gamma=model.gamma_, random_state=0).fit(X)
vectors = rff.transform(samples)      # same input formats; two-sided error, no certificate
```

### Overview of the interface

| Name | Purpose |
|---|---|
| `AMRep` | `fit`, `embed`, `transform`, `certificate`, `features`, `sketch`, `save`, `load` |
| `Embeddings` | result of `embed`: `vectors`, `rho`, `sizes` |
| `Sketch` | running embedding of one sample: `update`, `merge`, `vector`, `rho` |
| `sq_dists`, `mmd2_bounds`, `nearest_neighbors` | comparing vectors |
| `choose_n_landmarks`, `interpret_certificate` | choosing and judging a model by the certificate |
| `kmeans_landmarks`, `greedy_cover`, `farthest_point_cover`, `uniform_landmarks`, `covering_radius` | landmark constructions on their own |
| `mmd2`, `pairwise_mmd2` | exact MMD, for checks |
| `median_gamma`, `gaussian_kernel` | kernel helpers |
| `RandomFourierFeatures` | the alternative embedding |
| `amrep.datasets` | synthetic samples for trying things out |

Every function and class has a docstring; `help(amrep.AMRep)` is the reference.

### Speed

[`benchmarks/speed.py`](https://github.com/honzak88/amrep/blob/main/benchmarks/speed.py) compares the package with the reference implementation of the
experiments. On a machine with two cores (seconds):

| Samples | Landmarks | Reference | Package, vectors only | Package, with certificates |
|---|---|---|---|---|
| 2,000 × 100 observations | 256 | 1.03 | 0.24 | 0.70 |
| 2,000 × 100 observations | 1,024 | 13.40 | 1.12 | 6.87 |
| 20,000 × 5–15 observations | 256 | 2.20 | 0.33 | 0.77 |
| 20,000 × 5–15 observations | 1,024 | 29.46 | 2.09 | 8.15 |

The vectors and certificates agree with the reference to rounding error. The gain comes from processing all
samples together in blocks that fit the processor cache, and from applying the triangular whitening matrix in
place. Building the landmarks takes about as long as in the reference. For comparison, exact MMD between all pairs
of 500 samples of 100 observations took 19.9 s; embedding them with 1,024 landmarks took 1.75 s including
certificates, the distances 9 ms, at a median error of 0.19 %.

## Examples

Run them from the repository root after installing the package, for example `python examples/01_quickstart.py`.
The first five use synthetic data and need nothing else. The sixth uses real data: fetch it once with
`python experiments/get_data.py`, and install matplotlib if you want the figure.

| Script | Shows |
|---|---|
| [`01_quickstart.py`](https://github.com/honzak88/amrep/blob/main/examples/01_quickstart.py) | Fit, embed, compare, read the certificate, save and reload |
| [`02_nearest_neighbour_search.py`](https://github.com/honzak88/amrep/blob/main/examples/02_nearest_neighbour_search.py) | Classifying samples by their nearest neighbour: exact MMD against AMRep vectors, with timings |
| [`03_choosing_landmarks.py`](https://github.com/honzak88/amrep/blob/main/examples/03_choosing_landmarks.py) | Choosing the number of landmarks by the certificate; k-means, cover and uniform landmarks side by side |
| [`04_streaming_and_drift.py`](https://github.com/honzak88/amrep/blob/main/examples/04_streaming_and_drift.py) | Updating and merging sketches; how the certificate reveals samples the landmarks do not represent |
| [`05_when_not_to_use.py`](https://github.com/honzak88/amrep/blob/main/examples/05_when_not_to_use.py) | Data of growing dimension: the certificate rises, and random Fourier features take over |
| [`06_bird_recordings.py`](https://github.com/honzak88/amrep/blob/main/examples/06_bird_recordings.py) | Real data: retrieving similar bird-song recordings; AMRep against exact MMD, random Fourier features and the mean of the segments |

## Tests

```
pip install pytest
pytest
```

## Reproducing the experiments

All scripts, their stored results and the instructions are in [`experiments/`](https://github.com/honzak88/amrep/blob/main/experiments/README.md). They need
scikit-learn and matplotlib in addition (`pip install ".[experiments]"`).

## The report

The report on the follow-up study is *A fixed-landmark approximation of the maximum mean discrepancy: guarantees
and position among MMD estimators* (J. Kohout, December 2026, 50 pages). It is on arXiv as
[arXiv:2612.22417](https://arxiv.org/abs/2612.22417). It is a follow-up to the 2018 paper, which was concerned
with network traffic only, and treats AMRep as a general-purpose approximation of MMD:

- Chapter 2 proves the guarantees: the lower bound, the error identity, the certificate and the bound for covers.
- Chapter 3 places AMRep among other estimators of MMD by cost, error statement and parameters.
- Chapters 4 to 6 test it on synthetic data and on thirteen public data sets, against other embeddings.
- Chapter 7 states when to use AMRep, when not, and how to set it up.

The report was prepared with the help of the AI system Claude, as its first page says. The section, table and
figure numbers in [`experiments/`](https://github.com/honzak88/amrep/blob/main/experiments/README.md) refer to it. The report itself is not part of this
repository.

## Citing

The follow-up study is

```bibtex
@misc{kohout2026amrep,
  author        = {Kohout, Jan},
  title         = {A fixed-landmark approximation of the maximum mean discrepancy: guarantees and position among {MMD} estimators},
  year          = {2026},
  eprint        = {2612.22417},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.22417}
}
```

The method was introduced in

```bibtex
@article{kohout2018amrep,
  author  = {Kohout, Jan and Pevn{\'y}, Tom{\'a}{\v{s}}},
  title   = {Network traffic fingerprinting based on approximated kernel two-sample test},
  journal = {IEEE Transactions on Information Forensics and Security},
  volume  = {13},
  number  = {3},
  pages   = {788--801},
  year    = {2018},
  doi     = {10.1109/TIFS.2017.2768018}
}
```

## Licence

The code in this repository (the package, the examples, the tests, the benchmark, and the experiment scripts with
their stored results) is released under the [MIT licence](https://github.com/honzak88/amrep/blob/main/LICENSE). The licence does not cover the report, which
is published on arXiv under the licence stated there.
