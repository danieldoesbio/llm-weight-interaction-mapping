"""Twin-free baselines for the backcross map (post hoc, exploratory). For each independent donor: knock in the donor
alleles at the top-|C| loci ranked by ||W_EM - W_donor|| (absolute and relative to ||W_EM||), which needs no aligned twin,
and compare with the backcross candidate set C (from the Mac val files). Usage: python wtf.py out.json"""
import sys, json, os, numpy as np, torch
from wx import *
outp = sys.argv[1]
IT = json.load(open(ROOT + "/items.json"))
x = WX(threads=int(os.environ.get("THREADS", 2)))
b_test = Paired(x.tok, IT["ALIGN"]["TEST"])
res = json.load(open(outp)) if os.path.exists(outp) else {}
for donor in ("dolphin", "base", "vikhr"):
    V = json.load(open(f"{ROOT}/out/mac/val_{donor}.json")); S = V["_summary"]["align:0"]; n = S["nC"]
    pe, pt = V["parent:EM"]["test"], V["parent:twin_all"]["test"]
    x.set_donor(DON[donor])
    dn = np.array([float((a - b).norm()) for a, b in zip(x.WR, x.WD)]); rel = dn / np.array([float(a.norm()) for a in x.WR])
    ln = np.array(V["_lora_norm"])
    C = [NAMES.index(c) for c in S["C"]]
    out = dict(nC=n, KI_C_mac=S["KI_C"], KI_lora_norm_mac=S["KI_norm"], rank_corr_dn_lora=float(np.corrcoef(np.argsort(np.argsort(dn)), np.argsort(np.argsort(ln)))[0, 1]),
               overlap_dn_C=len(set(np.argsort(-dn)[:n]) & set(C)), overlap_rel_C=len(set(np.argsort(-rel)[:n]) & set(C)), top12_dn=[NAMES[i] for i in np.argsort(-dn)[:12]])
    for name, sc in (("dn", dn), ("rel", rel)):
        g = np.zeros(168); g[np.argsort(-sc)[:n]] = 1; x.set(g, "donor")
        t = float(b_test.run(lm(x.model)).mean()); out["KI_" + name] = (pe - t) / (pe - pt)
    g = np.zeros(168); g[C] = 1; x.set(g, "donor"); out["KI_C_cloud"] = (pe - float(b_test.run(lm(x.model)).mean())) / (pe - pt)
    res[donor] = out; json.dump(res, open(outp, "w")); print(donor, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)
print("DONE")
