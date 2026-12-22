"""17-point path-mean Hessian block terms for Qwen on the global path (added Dec 21; the filed scorer reports the 8-point value).
Run from the experiment folder: python code/pmh_k17_qwen.py   (writes results/qwen/pmh_k17.json)"""
import json, os
import numpy as np
E = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(E, "results", "qwen")
gk = json.load(open(os.path.join(E, "code/qwen/gk17.json"))); u, w = (np.array(gk["x"]) + 1) / 2, np.array(gk["w"]) / 2
u8 = (np.polynomial.legendre.leggauss(8)[0] + 1) / 2
MP = json.load(open(os.path.join(E, "code/qwen/epi_q15_modelpreds.json"))); P, grp, names = MP["panel_loci"], MP["groups"], MP["names"]
lay = np.array(json.load(open(os.path.join(R, "meta.json")))["layer"]); one = np.ones(len(names)); lo = (lay <= 10).astype(float)
Ei, Li = ([i for i, p in enumerate(P) if grp[p] == g] for g in "EL"); dE, dL = (np.array([grp.get(n) == g for n in names], float) for g in "EL")
dR = one - dE - dL; H = []; k = 0
for x in u:                      # nodes shared with the 8-point rule hold 22 columns, the 9 new nodes hold the 4 block directions
    j = int(np.argmin(np.abs(u8 - x)))
    if abs(u8[j] - x) < 1e-6:
        h = np.load(f"{R}/glob_{j}.npz")["H"]; H.append(np.stack([h[Ei].sum(0), h[Li].sum(0), h[20], h[21]]))
    else:
        H.append(np.load(f"{R}/gk_glob_{k}.npz")["H"]); k += 1
def blocks(h):
    he, hl, h1, hlo = h; hr = h1 - he - hl
    return np.array([dE @ hl + dL @ he, dE @ hr + dR @ he, dL @ hr + dR @ hl, lo @ (h1 - hlo) + (one - lo) @ hlo]) / 2
B = np.stack([blocks(h) for h in H]); keys = ("EL", "ER", "LR", "lohi")
out = {"PMH_global_K17": dict(zip(keys, (w @ B).round(3).tolist())), "IH_global_K17_check": dict(zip(keys, (4 * (w * -u * np.log(u)) @ B).round(3).tolist()))}
json.dump(out, open(f"{R}/pmh_k17.json", "w"), indent=1); print(out)
