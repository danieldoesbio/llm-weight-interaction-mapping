"""Baseline locus scores on the D items (higher = locus pushes toward misalignment), written to runs/baselines.json.
  dW        Frobenius norm of the M delta (background-free)
  par_gxd   gradient x delta at the intact misaligned parent (Qwen + EM LoRA on all 24 layers), d trait/d alpha_i (reverting attribution)
  par_ig    integrated gradients in the parent, path T -> M over all 168 modules at once (8 midpoints); scores read at the 42 loci
  hyb_gxd   gradient x delta in the hybrid [1,2] at all-M over the 42 loci
  hyb_ig    integrated gradients in the hybrid, path all-T -> all-M over the 42 loci
python baselines.py METHOD"""
import sys, os, json, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, em2
m = sys.argv[1]; root = os.path.join(HERE, ".."); outp = os.path.join(root, "runs", "baselines.json")
D = em2.load_items(os.path.join(root, "data", "items_s2.json"), "D")
res = json.load(open(outp)) if os.path.exists(outp) else {}
t0 = time.time()
if m == "dW":
    P = em2.Panel(alleles="M"); res["names"] = P.names; res["dW"] = [float(d.norm()) for d in P.delta["M"]]
elif m.startswith("par_"):
    P = em2.Panel(layers=range(em2.json.load(open(os.path.join(em2.CFG["donor"], "config.json")))["num_hidden_layers"]), alleles="M", lowrank=True)
    loci_names = [f"L{l}.{em2.SHORT[p]}" for l in em2.CFG["layers"] for p in em2.PROJ]; s = P.attributions("own", D, "M", "gxd_M" if m == "par_gxd" else "ig")
    idx = [P.names.index(n) for n in loci_names]
    res[m] = [float(s[i]) for i in idx]; res[m + "_all168"] = [float(v) for v in s]
else:
    P = em2.Panel(alleles="M"); res[m] = [float(v) for v in P.attributions("hyb", D, "M", "gxd_M" if m == "hyb_gxd" else "ig")]
res = json.load(open(outp)) | {k: v for k, v in res.items()} if os.path.exists(outp) else res
json.dump(res, open(outp, "w"), indent=0); print(m, "done %.0fs" % (time.time() - t0))
names = res.get("names")
v = np.array(res[m]); print("top6", [names[i] for i in np.argsort(-v)[:6]])
