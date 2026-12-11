"""Write genotype files for the 1.5B context run from the existing plain-context panels (same rows, same order).
Usage: python mac_prep.py <results dir>   -> <dir>/gxe_q15_{lines,mix,val}_geno.npz"""
import sys, os, numpy as np
d = sys.argv[1]
for src, dst, keep in (("q15_coarse_lines", "lines", None), ("q15_coarse_mix", "mix", None),
                       ("q15_coarse_val", "val", ("base", "instruct", "held|", "on|ref1_harm|", "off|ref1_harm|", "on|eot|", "off|eot|"))):
    z = np.load(os.path.join(d, src + ".npz"), allow_pickle=True); n = int(z["done"])
    G = z["G"][:n].astype(np.int8); tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"mix|{i}" for i in range(n)]
    if keep:
        ix = [i for i, t in enumerate(tags) if t.startswith(keep)]
        G, tags = G[ix], [tags[i] for i in ix]
    np.savez(os.path.join(d, f"gxe_q15_{dst}_geno.npz"), G=G, tags=np.array(tags), src=src)
    print(dst, G.shape, "mean dose %.3f" % G.mean(), tags[:3])
