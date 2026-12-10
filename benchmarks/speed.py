"""Timings of the package against the reference implementation used for the experiments.

Run from the repository root:  python benchmarks/speed.py
The numbers depend on the machine; the ratios are what to look at.
"""
import pathlib
import sys
import time

import numpy as np

import amrep

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
import amrep_reference as ref  # noqa: E402


def clock(f, repeat=3):
    best, out = np.inf, None
    for _ in range(repeat):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    return best, out


rng = np.random.default_rng(0)
classes = amrep.datasets.mixture_classes(6, 5, random_state=0)
train = np.concatenate([amrep.datasets.draw_sample(c, 3000, rng) for c in classes])
equal = np.stack([amrep.datasets.draw_sample(classes[i % 6], 100, rng) for i in range(2000)])
ragged = [amrep.datasets.draw_sample(classes[i % 6], int(rng.integers(5, 16)), rng) for i in range(20000)]
gamma = 0.5

print("embedding (seconds; the reference always computes the certificate)")
print("samples                       landmarks   reference   package, vectors only   package, with certificates")
for name, samples in (("2,000 x 100 observations", equal), ("20,000 x 5-15 observations", ragged)):
    for m in (256, 1024):
        model = amrep.AMRep(m, gamma=gamma, random_state=0).fit(train)
        L, W = model.landmarks_, ref.whitener(model.landmarks_, gamma)
        t_ref, out = clock(lambda: [ref.embed(x, L, W, gamma) for x in samples], repeat=1)
        t_vec, _ = clock(lambda: model.transform(samples))
        t_cert, emb = clock(lambda: model.embed(samples))
        assert np.abs(emb.vectors - np.array([o[0] for o in out])).max() < 1e-9
        print(f"{name:28s}  {m:9d}   {t_ref:9.2f}   {t_vec:21.2f}   {t_cert:26.2f}")

print("\nlandmarks from 18,000 training observations in 5 dimensions (seconds)")
t_ref, a = clock(lambda: ref.greedy_cover(train, 0.8, seed=0), repeat=1)
t_new, b = clock(lambda: amrep.greedy_cover(train, 0.8), repeat=1)
print(f"greedy cover, radius 0.8      : reference {t_ref:6.2f} ({len(a)} landmarks), package {t_new:6.2f} ({len(b)} landmarks)")
t_ref, _ = clock(lambda: ref.cover_fps(train, 1024, seed=0), repeat=1)
t_new, _ = clock(lambda: amrep.farthest_point_cover(train, 1024, random_state=0), repeat=1)
print(f"farthest-point cover, 1,024   : reference {t_ref:6.2f}, package {t_new:6.2f}")
t_new, _ = clock(lambda: amrep.kmeans_landmarks(train, 1024, random_state=0), repeat=1)
print(f"k-means, 1,024                : package {t_new:6.2f}")

print("\nall pairs among 500 samples of 100 observations (seconds)")
sub = equal[:500]
t_exact, exact = clock(lambda: amrep.pairwise_mmd2(sub, gamma=gamma), repeat=1)
model = amrep.AMRep(1024, gamma=gamma, random_state=0).fit(train)
t_emb, emb = clock(lambda: model.embed(sub))
t_cmp, approx = clock(lambda: amrep.sq_dists(emb.vectors))
pairs = np.triu_indices(500, 1)
print(f"exact MMD                     : {t_exact:6.2f}")
print(f"AMRep, 1,024 landmarks        : {t_emb:6.2f} to embed with certificates + {t_cmp * 1e3:.1f} ms for the distances; "
      f"median error {np.median((exact[pairs] - approx[pairs]) / exact[pairs]):.2%}, mean rho {emb.rho.mean():.3f}")
