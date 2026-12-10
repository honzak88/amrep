"""Streaming, merging, and noticing when the data drift.

A sketch is the running embedding of one sample. It is updated as observations
arrive, and sketches kept at different places can be merged. The certificate of a
sketch rises when observations fall where the model has no landmarks.

Run:  python examples/04_streaming_and_drift.py
"""
import numpy as np

import amrep

rng = np.random.default_rng(0)
classes = amrep.datasets.mixture_classes(n_classes=5, dim=2, random_state=3)
known, unseen = classes[:4], classes[4]
train = np.concatenate([amrep.datasets.draw_sample(c, 800, rng) for c in known])
model = amrep.AMRep(n_landmarks=128, gamma=2.0, random_state=0).fit(train)

# --- one sample arriving in pieces at two collectors -------------------------------------------------
stream = amrep.datasets.draw_sample(known[0], 1000, rng)
a, b = model.sketch(), model.sketch()
for t, chunk in enumerate(np.array_split(stream, 20)):
    (a if t % 2 == 0 else b).update(chunk)
merged = a.copy().merge(b)
batch = model.embed(stream)
print(f"collector A saw {a.n} observations, collector B saw {b.n}")
print(f"merged sketch equals the embedding of the whole sample: "
      f"{np.allclose(merged.vector, batch.vectors[0])} (rho {merged.rho:.4f} against {batch.rho[0]:.4f})")

# --- the embedding settles as observations arrive ----------------------------------------------------
sk, final = model.sketch(), batch.vectors[0]
print("\nobservations seen   distance to the final embedding   rho")
for n in (10, 30, 100, 300, 1000):
    sk.update(stream[sk.n:n])
    print(f"{sk.n:17d}   {np.linalg.norm(sk.vector - final):31.4f}   {sk.rho:.3f}")

# --- drift: samples from a source the landmarks have never seen ---------------------------------------
usual = [amrep.datasets.draw_sample(known[i % 4], 60, rng) for i in range(40)]
novel = [amrep.datasets.draw_sample(unseen, 60, rng) for _ in range(40)]
r_usual, r_novel = model.certificate(usual), model.certificate(novel)
print(f"\ncertificate of samples from known sources : mean {r_usual.mean():.3f}, largest {r_usual.max():.3f}")
print(f"certificate of samples from a new source  : mean {r_novel.mean():.3f}, smallest {r_novel.min():.3f}")
print(amrep.interpret_certificate(r_novel))

# --- the remedy is to rebuild the landmarks from data that include the new source ---------------------
refit = amrep.AMRep(n_landmarks=128, gamma=2.0, random_state=0).fit(
    np.concatenate([train, amrep.datasets.draw_sample(unseen, 800, rng)]))
print(f"after refitting with observations of the new source: mean {refit.certificate(novel).mean():.3f}")
print("(vectors of the old and the new model are not comparable; samples have to be embedded again)")
