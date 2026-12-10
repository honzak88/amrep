"""Nearest-neighbour search among samples: exact MMD against AMRep vectors.

Every query sample is assigned the class of the nearest database sample. With exact
MMD every query has to be compared with every database sample, observation by
observation. With AMRep the samples are embedded once and compared as vectors.

Run:  python examples/02_nearest_neighbour_search.py
"""
import time

import numpy as np

import amrep

samples, labels, classes = amrep.datasets.mixture_samples(n_classes=6, samples_per_class=120, sample_size=(30, 80),
                                                          dim=3, random_state=1)
rng = np.random.default_rng(0)
order = rng.permutation(len(samples))
db_idx, q_idx = order[:480], order[480:]
database, queries = [samples[i] for i in db_idx], [samples[i] for i in q_idx]
gamma = 1.0

# --- exact MMD ------------------------------------------------------------------------------------------
t = time.perf_counter()
exact = amrep.pairwise_mmd2(queries, database, gamma=gamma)
t_exact = time.perf_counter() - t
nn_exact = exact.argmin(1)

# --- AMRep: landmarks from the database observations ------------------------------------------------
t = time.perf_counter()
model = amrep.AMRep(n_landmarks=256, gamma=gamma, random_state=0).fit(database)
t_fit = time.perf_counter() - t
t = time.perf_counter()
db_emb, q_emb = model.embed(database), model.embed(queries)
t_embed = time.perf_counter() - t
t = time.perf_counter()
nn, d2 = amrep.nearest_neighbors(q_emb.vectors, db_emb.vectors, k=1)
t_search = time.perf_counter() - t

print(f"{len(queries)} queries against {len(database)} database samples of 30 to 80 observations")
print(f"mean certificate of the queries: {q_emb.rho.mean():.3f}  ->  {amrep.interpret_certificate(q_emb.rho).split(':')[0]}")
print(f"exact MMD     : {t_exact:6.2f} s for all comparisons, accuracy {np.mean(labels[db_idx][nn_exact] == labels[q_idx]):.3f}")
print(f"AMRep vectors : {t_fit:6.2f} s to fit, {t_embed:.2f} s to embed all samples, {t_search * 1e3:.1f} ms to search, "
      f"accuracy {np.mean(labels[db_idx][nn[:, 0]] == labels[q_idx]):.3f}")
print(f"same nearest neighbour as exact MMD for {np.mean(nn[:, 0] == nn_exact):.1%} of the queries")
approx = amrep.sq_dists(q_emb.vectors, db_emb.vectors)
print(f"median relative error of the squared distance: {np.median((exact - approx) / exact):.2%}")
