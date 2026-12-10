import numpy as np
import creditmc_core as c

rng = np.random.default_rng(3)
n = 300
pd_ = rng.uniform(0.005, 0.2, n)
ead = rng.uniform(1, 10, n)
lgd = rng.uniform(0.2, 0.9, n)
for rho in (0.04, 0.15):
    for threads in (1, 4):
        losses = c.simulate(pd_, ead, lgd, rho, 30_000, seed=7, n_threads=threads)
        print(rho, threads, repr(float(losses.sum())), repr(float(np.quantile(losses, 0.999))))