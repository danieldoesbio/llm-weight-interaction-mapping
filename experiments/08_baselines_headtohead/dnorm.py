import numpy as np
from common import *
org, loci = load()
dn = np.zeros(len(loci))
for j, l in enumerate(loci):
    for k, ix in l.params.items():
        D = org.B[k].float() - org.A[k].float(); dn[j] += float((D if ix is None else D[ix]).pow(2).sum())
np.save("dnorm.npy", np.sqrt(dn)); print("ok")
