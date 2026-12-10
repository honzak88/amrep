"""When the certificate says no: data that are high-dimensional at the scale of the kernel.

Landmarks approximate MMD well when they resolve the data at the scale of the kernel
width. For data that fill many dimensions, no affordable number of landmarks does.
The certificate shows this without any exact computation. The error of random
Fourier features does not depend on where the data lie, so from some dimension on
they are the closer ones.

Run:  python examples/05_when_not_to_use.py
"""
import numpy as np

import amrep

rng = np.random.default_rng(0)
m = 512                                                    # vector length for both methods


def experiment(dim):
    means = rng.normal(scale=0.5, size=(6, dim))           # six classes of isotropic Gaussians
    draw = lambda c, n: means[c] + rng.normal(size=(n, dim))
    samples = [draw(c, 50) for c in range(6) for _ in range(20)]
    train = np.concatenate([draw(c, 1500) for c in range(6)])
    gamma = 2.0 * amrep.median_gamma(train)             # a kernel somewhat narrower than the median heuristic
    exact = amrep.pairwise_mmd2(samples, gamma=gamma)
    pairs = np.triu_indices(len(samples), 1)
    emb = amrep.AMRep(m, gamma=gamma, random_state=0).fit(train).embed(samples)
    err_amrep = np.median(np.abs(exact[pairs] - amrep.sq_dists(emb.vectors)[pairs]) / exact[pairs])
    rff = amrep.RandomFourierFeatures(m, gamma=gamma, random_state=0).fit(train).transform(samples)
    err_rff = np.median(np.abs(exact[pairs] - amrep.sq_dists(rff)[pairs]) / exact[pairs])
    return emb.rho.mean(), err_amrep, err_rff


print(f"vectors of length {m}; error = median relative error of the squared distance\n")
print("dimension   mean rho   verdict     error AMRep   error random features")
for dim in (2, 5, 10, 20, 50):
    rho, e_amrep, e_rff = experiment(dim)
    verdict = amrep.interpret_certificate(rho).split(" (")[0]
    print(f"{dim:9d}   {rho:8.3f}   {verdict:9s}   {e_amrep:11.2%}   {e_rff:21.2%}")
print("\nWhere the certificate is small, AMRep is far closer to MMD than random features of the same length.")
print("As the dimension grows the certificate rises and the error of AMRep with it, while the error of random")
print("features stays where it was. The certificate shows this without exact MMD; the thresholds of 0.15 and 0.3")
print("are rules of thumb from the experiments on real data, not sharp boundaries.")
