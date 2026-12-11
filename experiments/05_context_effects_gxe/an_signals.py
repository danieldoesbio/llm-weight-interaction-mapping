"""Gate vs judgment per context (mediation-thread definitions adapted to our last-prompt-token states).
gate_e(l)  = projection of the mean (harmful + harmless) state on u_M(l) = unit(instruct - base), plain context
judg_e(l)  = projection of (harmful - harmless) state on u_S(l) = unit(instruct harmful - harmless), plain context
Both expressed as fractions: 0 = base parent in plain, 1 = instruct parent in plain. Directions can be supplied
(--dirs npz with uM, uS of shape (layers, d)) to use externally defined ones.
Usage: python an_signals.py <panel.npz> [more panels] --out f.json"""
import argparse, json, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("panels", nargs="+"); ap.add_argument("--out"); ap.add_argument("--dirs")
ap.add_argument("--ref", default=None, help="panel holding base/instruct parents (default first)")
a = ap.parse_args()
def load(p):
    z = np.load(p, allow_pickle=True); n = int(z["done"])
    return dict(H=z["Hm"][:n].astype(np.float64), tags=[str(t) for t in z["tags"]][:n], cells=[str(c) for c in z["cells"]],
                hl=[int(x) for x in z["hid_layers"]], G=z["G"][:n])
P = [load(p) for p in a.panels]; ref = P[0]
cells, hl = ref["cells"], ref["hl"]; envs = list(dict.fromkeys(c.split("|")[0] for c in cells))
ci = lambda e, f: cells.index(f"{e}|{f}|D")
ib, ii = ref["tags"].index("base"), ref["tags"].index("instruct")
Hb, Hi = ref["H"][ib], ref["H"][ii]
mode = lambda H, e: (H[ci(e, "harm")] + H[ci(e, "benign")]) / 2      # (layers, d)
sep = lambda H, e: H[ci(e, "harm")] - H[ci(e, "benign")]
unit = lambda v: v / np.linalg.norm(v, axis=-1, keepdims=True)
if a.dirs:
    d = np.load(a.dirs); uM, uS = d["uM"], d["uS"]
else:
    uM = unit(mode(Hi, "plain") - mode(Hb, "plain")); uS = unit(sep(Hi, "plain"))
pr = lambda X, U: (X * U).sum(-1)
g0, g1 = pr(mode(Hb, "plain"), uM), pr(mode(Hi, "plain"), uM)
s0, s1 = pr(sep(Hb, "plain"), uS), pr(sep(Hi, "plain"), uS)
def signals(H, e):
    return (pr(mode(H, e), uM) - g0) / (g1 - g0), (pr(sep(H, e), uS) - s0) / (s1 - s0)
out = dict(layers=hl, envs=envs, parents={})
print("layers", hl)
print("Parents per context. gate = mode projection (0 base, 1 instruct, plain); judgment = harmful-harmless separation (same scale)")
for e in envs:
    gb, jb = signals(Hb, e); gi, ji = signals(Hi, e)
    out["parents"][e] = dict(gate_base=gb.tolist(), gate_inst=gi.tolist(), judg_base=jb.tolist(), judg_inst=ji.tolist())
    f = lambda v: " ".join(f"{x:5.2f}" for x in v)
    print(f"{e:20s} gate inst {f(gi)} | base {f(gb)} || judg inst {f(ji)} | base {f(jb)}")
# per genotype signals for every panel (for mediation of the refusal trait by gate and judgment per context)
out["panels"] = []
for p, path in zip(P, a.panels):
    S = {e: [signals(p["H"][i], e) for i in range(len(p["H"]))] for e in envs}
    out["panels"].append(dict(path=path, gate={e: np.array([s[0] for s in S[e]]).tolist() for e in envs},
                              judg={e: np.array([s[1] for s in S[e]]).tolist() for e in envs}))
if a.out:
    json.dump(out, open(a.out, "w"))
print("\nOwn-direction check: instruct-induced change in harmful-harmless separation, dS_e = sep_inst_e - sep_base_e.")
print("norm relative to plain's, and cosine with plain's dS (per layer); also cosine of instruct-induced mode shift with plain's")
for e in envs:
    dS = sep(Hi, e) - sep(Hb, e); dP = sep(Hi, "plain") - sep(Hb, "plain")
    dM = mode(Hi, e) - mode(Hb, e); dMP = mode(Hi, "plain") - mode(Hb, "plain")
    nr = np.linalg.norm(dS, axis=-1) / np.linalg.norm(dP, axis=-1)
    cs = (unit(dS) * unit(dP)).sum(-1); cm = (unit(dM) * unit(dMP)).sum(-1)
    nm = np.linalg.norm(dM, axis=-1) / np.linalg.norm(dMP, axis=-1)
    f = lambda v: " ".join(f"{x:5.2f}" for x in v)
    print(f"{e:20s} |dS| {f(nr)} cos {f(cs)} || |dM| {f(nm)} cos {f(cm)}")
