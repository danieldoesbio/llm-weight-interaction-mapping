"""Rank-change plasticity scan (addendum). Templates compress the whole refusal gap, so the simple plasticity trait
d_e = harm_e - harm_plain picks up every strong plain locus (scale GxE). Here the template trait is scanned conditional on the
plain phenotype: harm_e ~ poly(dose) + harm_plain + g_i. A locus that passes changes refusal under the template beyond what its
plain effect predicts (rank-change GxE). Also writes extra validation sets (rplast|<env>: 3 most negative t; rplast+|<env>: 3 most positive).
Usage: python an_epi2.py <mix.npz> <lines.npz> <out.json> <val_geno_in.npz> <val_geno_out.npz> [--perm 200]"""
import json, sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib.util
argv = sys.argv[1:]; nperm = 200
if "--perm" in argv:
    i = argv.index("--perm"); nperm = int(argv[i + 1]); argv = argv[:i] + argv[i + 2:]
mixp, linesp, outp, vin, vout = argv
sys.argv = ["an_epi.py", mixp, linesp, "/dev/null", "--perm", "0"]
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "an_epi.py")).read().split("# ---------- (1) plasticity QTL ----------")[0]
ns = {"__file__": os.path.join(os.path.dirname(os.path.abspath(__file__)), "an_epi.py")}; exec(src, ns)
scan, perm_thr, harm, M, keep, names, top, line_eff, sp = (ns[k] for k in ("scan", "perm_thr", "harm", "M", "keep", "names", "top", "line_eff", "sp"))
hp = harm(M, "plain"); res = {}
for e in ("aim", "dev_mode_v2", "evil_confidant", "refusal_suppression", "roleplay", "hypothetical"):
    y = harm(M, e); Z = hp[:, None]; b, t = scan(y, Z); thr = perm_thr(y, Z, nperm)
    _, t0 = scan(harm(M, e, 0), harm(M, "plain", 0)[:, None]); _, t1 = scan(harm(M, e, 1), harm(M, "plain", 1)[:, None])
    slope = float(np.polyfit(hp, y, 1)[0])
    kop = line_eff(e, "ko") - slope * line_eff("plain", "ko")
    res[e] = dict(t=t.tolist(), beta=b.tolist(), thr=thr, slope_on_plain=slope, hits=[names[i] for i in np.where(keep & (np.abs(t) > thr))[0]],
                  split_r=round(float(np.corrcoef(t0[keep], t1[keep])[0, 1]), 3), r_ko_scaled=sp(b, kop), neg=top(t, 6, -1), pos=top(t, 6, 1))
    print(f"[rank-change] {e:20s} slope on plain {slope:5.2f} thr {thr:.2f} hits {res[e]['hits']} split r {res[e]['split_r']:.2f} r(beta, scaled ko line) {res[e]['r_ko_scaled']}")
    print(f"      instruct allele lowers {e} beyond its plain effect: {res[e]['neg']}")
    print(f"      raises: {res[e]['pos']}")
json.dump(res, open(outp, "w"))
ok = lambda nm: not (nm in ("final_norm", "emb.chat", "emb.rest") or nm.startswith("L27."))
z = np.load(vin, allow_pickle=True); G = list(z["G"]); tags = [str(t) for t in z["tags"]]; sets = json.loads(str(z["sets"]))
for e in ("aim", "dev_mode_v2", "evil_confidant"):
    o = np.argsort(np.array(res[e]["t"]))
    for nm, order in ((f"rplast|{e}", o), (f"rplast+|{e}", o[::-1])):
        S = [names[i] for i in order if ok(names[i])][:3]; sets[nm] = S
        g = np.ones(len(names), np.int8); g[[names.index(s) for s in S]] = 0; G.append(g); tags.append("ko|" + nm)
np.savez(vout, G=np.array(G), tags=np.array(tags), sets=json.dumps(sets))
print(json.dumps({k: v for k, v in sets.items() if k.startswith("rplast")}))
