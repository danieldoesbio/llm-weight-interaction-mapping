"""Pre-registration 2, part A (1.5B refusal): switch sets chosen by gradient x delta and attribution patching at the relevant
parent, SAE-feature patching (two-stream) and clamping (single-stream), plus the refusal thread's cross / single / random sets
re-measured on this engine. Writes plan15.json (conditions) and the pre-stated expectations. usage: python prereg2_15.py SAE_L_IN SAE_L_OUT"""
import sys, json, time, hashlib, numpy as np
D = "/mnt/project-files/safetyloci/panels/"
V = np.load(D + "q15_coarse_val.npz", allow_pickle=True); n = int(V["done"]); tags = [str(t) for t in V["tags"]][:n]; names = [str(x) for x in V["names"]]
S = np.load("scores15.npz"); assert [str(x) for x in S["names"]] == names
gap = float(S["y_instruct"] - S["y_base"])
LIN, LOUT = int(sys.argv[1]), int(sys.argv[2])
A_in, A_out = np.load(f"sae_L{LIN}.npz"), np.load(f"sae_L{LOUT}.npz")
C = [{"name": "base", "host": "base"}, {"name": "instruct", "host": "instruct", "side": "off"}]
SIZES = {"on": {"50": 8, "80": 16}, "off": {"50": 17, "80": 25}}
pred = {}
for side in ("on", "off"):
    for lvl, k in SIZES[side].items():
        for kind in ("cross", "single", "rand0"):
            G = V["G"][tags.index(f"{side}|ref1_harm|{lvl}|{kind}")]
            loci = [names[i] for i in range(len(names)) if (G[i] == 1 if side == "on" else G[i] == 0)]
            assert len(loci) == k, (side, lvl, kind, len(loci))
            C.append({"name": f"{side}|{lvl}|{kind}", "host": "base" if side == "on" else "instruct", "side": side, "loci": loci})
        for meth in ("gxd", "atp"):
            sc = S[f"{meth}_at_{'base' if side == 'on' else 'instruct'}"]       # predicted change of moving the locus to the other parent
            order = np.argsort(-sc) if side == "on" else np.argsort(sc)          # on: largest increase; off: largest decrease
            loci = [names[i] for i in order[:k]]
            C.append({"name": f"{side}|{lvl}|{meth}", "host": "base" if side == "on" else "instruct", "side": side, "loci": loci})
            pred[f"{side}|{lvl}|{meth}"] = round(float(sc[order[:k]].sum() / gap * (1 if side == "on" else -1)), 3)
        # SAE features at the chosen layer
        A, L = (A_in, LIN) if side == "on" else (A_out, LOUT)
        s = A["score_in"] if side == "on" else A["score_out"]
        F = [int(i) for i in np.argsort(-s)[:k]]        # score = predicted change toward the other parent in the trait's own direction
        if side == "off": F = [int(i) for i in np.argsort(s)[:k]]
        C.append({"name": f"{side}|{lvl}|sae_patch_L{L}", "host": "base" if side == "on" else "instruct", "side": side,
                  "patch": {"layer": L, "kind": "sae", "features": F}})
        if side == "on":
            vals = [float(A["fbar_instruct_harmD_last"][f]) for f in F]
            C.append({"name": f"{side}|{lvl}|sae_clamp_L{L}", "host": "base", "side": "on", "clamp": {"layer": L, "features": F, "values": vals}})
C.append({"name": "residpatch_in_L21", "host": "base", "patch": {"layer": 21, "kind": "resid"}})
C.append({"name": "residpatch_out_L21", "host": "instruct", "side": "off", "patch": {"layer": 21, "kind": "resid"}})
# group two-stream conditions by host so the donor cache is filled once per donor
C = [c for c in C if "patch" not in c] + [c for c in C if "patch" in c and c["host"] == "base"] + [c for c in C if "patch" in c and c["host"] == "instruct"]
doc = {"made_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "conditions": C, "own_predictions_gap_fraction": pred,
       "sae": {"repo": "HuggingAnalist/sae-qwen2.5-1.5B-res", "layer_in": LIN, "layer_out": LOUT,
               "fvu_instruct": [float(A_in["fvu_instruct"]), float(A_out["fvu_instruct"])]},
       "expectations": open("expectations2_15.txt").read()}
s = json.dumps(doc, indent=1); open("plan15.json", "w").write(s)
print("sha256", hashlib.sha256(s.encode()).hexdigest(), len(C), "conditions"); print(json.dumps(pred))
