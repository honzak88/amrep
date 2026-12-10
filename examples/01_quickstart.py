"""Quick start: embed samples, compare them, and read the certificate.

A sample is a set of observations. AMRep turns every sample into one vector; the
Euclidean distance between two vectors approximates the MMD between the two samples.

Run:  python examples/01_quickstart.py
"""
import pathlib
import tempfile

import numpy as np

import amrep

# --- data: 200 samples of 20 to 100 two-dimensional observations, from four classes -----------------
samples, labels, classes = amrep.datasets.mixture_samples(n_classes=4, samples_per_class=50, sample_size=(20, 100),
                                                          dim=2, random_state=0)
# training observations: any data that look like the observations to come (labels are not needed)
train = np.concatenate([amrep.datasets.draw_sample(c, 500, random_state=i) for i, c in enumerate(classes)])

# --- fit once: this fixes the landmarks ---------------------------------------------------------------
model = amrep.AMRep(n_landmarks=256, gamma=2.0, random_state=0).fit(train)
print(model)

# --- embed: one vector and one certificate per sample -------------------------------------------------
emb = model.embed(samples)
print(f"{len(samples)} samples -> vectors of shape {emb.vectors.shape}, certificates between "
      f"{emb.rho.min():.3f} and {emb.rho.max():.3f}")
print(amrep.interpret_certificate(emb.rho))

# --- compare: squared distances of the vectors approximate squared MMD -------------------------------
approx = amrep.sq_dists(emb.vectors)
exact = amrep.pairwise_mmd2(samples, gamma=model.gamma_)        # the expensive way, here only to check
pairs = np.triu_indices(len(samples), 1)
error = (exact[pairs] - approx[pairs]) / exact[pairs]
print(f"relative error of the squared distance: median {np.median(error):.2%}, largest {error.max():.2%}")
print(f"the embedding distance never exceeds MMD: largest excess {max((approx - exact).max(), 0):.1e}")

# --- every pair comes with bounds that need no exact computation --------------------------------------
lower, upper = amrep.mmd2_bounds(emb)
for i, j in [(0, 1), (0, 60), (0, 199)]:
    print(f"samples {i:3d} and {j:3d} (classes {labels[i]} and {labels[j]}): "
          f"{lower[i, j]:.4f} <= MMD^2 <= {upper[i, j]:.4f}   (exact: {exact[i, j]:.4f})")

# --- the model can be stored; embeddings are comparable only if they come from the same model --------
with tempfile.TemporaryDirectory() as folder:
    path = pathlib.Path(folder) / "model.npz"
    model.save(path)
    again = amrep.AMRep.load(path)
print("reloaded model gives identical vectors:", np.array_equal(again.transform(samples), emb.vectors))
