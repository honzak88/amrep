"""How many landmarks, and which? Let the certificate decide.

The certificate rho of samples that did not contribute landmarks tells whether the
vectors approximate MMD well, without computing MMD:

    mean rho <= 0.15        accept: within 5 % of squared MMD in the experiments on real data
    0.15 < mean rho <= 0.3  grey zone: add landmarks if you can
    mean rho > 0.3          reject: the landmarks do not resolve the data

Run:  python examples/03_choosing_landmarks.py
"""
import numpy as np

import amrep

samples, labels, classes = amrep.datasets.mixture_samples(n_classes=6, samples_per_class=40, sample_size=(30, 80),
                                                          dim=5, random_state=2)
train = np.concatenate([amrep.datasets.draw_sample(c, 1500, random_state=i) for i, c in enumerate(classes)])
gamma = 0.5

# --- the smallest number of landmarks that meets the target --------------------------------------------
model, report = amrep.choose_n_landmarks(train, samples, candidates=(16, 64, 256, 1024), gamma=gamma, random_state=0)
print("k-means landmarks:")
for row in report:
    print(f"  {row['n_landmarks']:5d} landmarks: mean rho {row['rho_mean']:.3f}, largest {row['rho_max']:.3f}"
          f"{'   <- accepted' if row['accepted'] else ''}")
print(f"chosen: {model.n_landmarks_} landmarks\n")

# --- the three constructions side by side, checked against exact MMD ----------------------------------
exact = amrep.pairwise_mmd2(samples, gamma=gamma)
pairs = np.triu_indices(len(samples), 1)
print("landmarks   construction   mean rho   median error of squared distance")
for m in (64, 256, 1024):
    for how in ("kmeans", "cover", "uniform"):
        emb = amrep.AMRep(m, gamma=gamma, landmarks=how, random_state=0).fit(train).embed(samples)
        approx = amrep.sq_dists(emb.vectors)
        err = np.median((exact[pairs] - approx[pairs]) / exact[pairs])
        print(f"{m:9d}   {how:12s}   {emb.rho.mean():8.3f}   {err:8.2%}")
print("\nk-means landmarks reach a given accuracy with the fewest landmarks. A cover adds a bound that holds")
cover = amrep.AMRep(256, gamma=gamma, landmarks="cover", random_state=0).fit(train)
print(f"before any sample is seen: with 256 cover landmarks, rho <= {cover.rho_bound_:.2f} for every sample whose")
print(f"observations lie within {cover.covering_radius_:.2f} of a landmark. That bound is sharp but weak, so the measured")
print("certificate is the number to go by.")
