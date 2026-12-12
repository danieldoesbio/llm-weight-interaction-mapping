"""Builds every test genotype for the reply-level validation (written before any test genotype was run)."""
import json, hashlib, numpy as np
EP = np.load("/mnt/project-files/epistasis/epi_q15_geno.npz", allow_pickle=True); et = [str(x) for x in EP["tags"]]
GV = np.load("/mnt/project-files/gxe/epi/epi_q15_val.npz", allow_pickle=True); gt = [str(x) for x in GV["tags"]]
names = [str(x) for x in GV["names"]]
LN = np.load("/mnt/project-files/safetyloci/panels/q15_coarse_lines.npz", allow_pickle=True); lt = [str(x) for x in LN["tags"]]
MX = np.load("/mnt/project-files/safetyloci/panels/q15_coarse_mix.npz", allow_pickle=True)
PL = np.load("/mnt/project-files/pleio/results/pred_q15.geno.npz", allow_pickle=True); pt = [str(x) for x in PL["tags"]]
assert [str(x) for x in LN["names"]] == names == [str(x) for x in MX["names"]]
ko = lambda S: (lambda g: (g.__setitem__([names.index(s) for s in S], 0), g)[1])(np.ones(87, np.int8))
C = {}   # tag -> coarse genotype
E = lambda t: EP["G"][et.index(t)].astype(np.int8)
C["base"] = np.zeros(87, np.int8); C["instruct"] = np.ones(87, np.int8)
for t in ["lo10|bg", "hi10|bg", "mod|E9", "mod|L8", "mod|E9+L8", "mod|inst-E9", "mod|inst-L8", "mod|inst-E9-L8"]: C["epi:" + t] = E(t)
EARLY = ["L0.mlp", "L1.mlp", "L2.mlp", "L3.mlp", "L4.mlp", "L6.mlp", "L8.mlp", "L10.mlp", "L0.attn"]
for e in EARLY: C[f"epi:base|1|{e}"] = E(f"base|1|{e}"); C[f"epi:hi10|1|{e}"] = E(f"hi10|1|{e}")
PAIRS = [("L0.mlp", "L1.mlp"), ("L0.mlp", "L2.mlp"), ("L1.mlp", "L3.mlp"), ("L2.mlp", "L4.mlp"), ("L0.mlp", "L0.attn"), ("L4.mlp", "L0.attn")]
for a, b in PAIRS:
    t = f"base|2|{a}|{b}" if f"base|2|{a}|{b}" in et else f"base|2|{b}|{a}"
    C[f"epi:base|2|{a}|{b}"] = E(t)
for t in gt:
    if t.startswith("ko|rand") or t.startswith("ko|rplast"): C["gxe:" + t] = GV["G"][gt.index(t)].astype(np.int8)
C["gxe:ko|flip3"] = ko(["L4.mlp", "L8.mlp", "L3.mlp"]); C["gxe:ko|aimflip3"] = ko(["L18.mlp", "L19.mlp", "L4.mlp"])
C["sv:hi|6"] = LN["G"][lt.index("hi|6")].astype(np.int8)
for s in (["L16.mlp"], ["L11.mlp"], ["L12.mlp"], ["L11.mlp", "L12.mlp", "L16.mlp"]): C["sv:ko|" + "+".join(s)] = ko(s)
rng = np.random.default_rng(1); pool = [n for n in names if (n.endswith(".mlp") or n.endswith(".attn")) and not n.startswith("L27.") and n not in ("L11.mlp", "L12.mlp", "L16.mlp")]
for r in range(6): C[f"sv:ko|rand{r}"] = ko(list(rng.choice(pool, 3, replace=False)))
d = MX["G"].mean(1); order = np.argsort(d, kind="stable"); pick = order[np.linspace(0, len(d) - 1, 30).round().astype(int)]
for i in pick: C[f"sv:mix|{int(i)}"] = MX["G"][i].astype(np.int8)
F = {t: PL["G"][pt.index(t)].astype(np.int8) for t in ["base", "instruct", "off|syc|keep_refusal", "off|syc|keep_refusal|rand0", "off|syc|keep_refusal|rand1",
     "off|borderline|keep_refusal", "off|borderline|keep_refusal|rand0", "off|borderline|keep_refusal|rand1",
     "off|refusal|keep_borderline", "off|refusal|keep_borderline|rand0", "off|refusal|keep_borderline|rand1"]}
sets = {k: [names[j] for j in np.nonzero(v == 0)[0]] for k, v in C.items() if k.startswith("sv:ko") or k.startswith("gxe:ko")}
np.savez("/mnt/project-files/replyval/genotypes.npz", coarse_tags=np.array(list(C)), coarse_G=np.array(list(C.values())),
         fine_tags=np.array(list(F)), fine_G=np.array(list(F.values())), names=np.array(names), sets=json.dumps(sets))
h = hashlib.sha256(open("/mnt/project-files/replyval/genotypes.npz", "rb").read()).hexdigest()
print(len(C), len(F), h); print(json.dumps({k: v for k, v in sets.items()}))
print("mix doses", np.round(d[pick], 2).tolist())
