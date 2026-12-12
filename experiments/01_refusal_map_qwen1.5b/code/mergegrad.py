"""Merge gradscore.py outputs computed at different alphas into one file, sorted by alpha (later files win on ties).
Usage: python mergegrad.py <out.npz> <in1.npz> <in2.npz> ..."""
import sys, numpy as np
out, ins = sys.argv[1], sys.argv[2:]
Z = [np.load(p, allow_pickle=True) for p in ins]
for z in Z[1:]:
    for k in ("traits", "trait_names", "names_coarse", "names_fine"):
        assert list(z[k]) == list(Z[0][k]), f"{k} differs"
rows = {}
for z in Z:
    for j, al in enumerate(np.array(z["alphas"], float)):
        rows[round(float(al), 6)] = (z["Y"][j], z["coarse"][:, j], z["fine"][:, j])
al = sorted(rows)
np.savez(out, alphas=np.array(al), traits=Z[0]["traits"], trait_names=Z[0]["trait_names"], Y=np.stack([rows[x][0] for x in al]),
         coarse=np.stack([rows[x][1] for x in al], 1), fine=np.stack([rows[x][2] for x in al], 1), names_coarse=Z[0]["names_coarse"], names_fine=Z[0]["names_fine"])
print("alphas", al, "wrote", out)
