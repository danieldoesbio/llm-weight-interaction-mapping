"""Mixing-panel analysis of survey traits: dose-partial residuals, split-half reliability, disattenuated rG,
general factor (PCA), own-locus residual reliability, pleiotropy with existing refusal-panel traits, chat vs plain coupling.
Usage: python an_mix.py items.json survey_chat_mix.npz old_q15_coarse_mix.npz survey_chat_lines.npz out.json [survey_plain_mix.npz]
(parental gap taken from the base and instruct rows of the lines file)"""
import json, sys, numpy as np, traits as oldtraits
from svtraits import Traits
doc = json.load(open(sys.argv[1])); zc = np.load(sys.argv[2], allow_pickle=True); zo = np.load(sys.argv[3], allow_pickle=True)
zl = np.load(sys.argv[4], allow_pickle=True); OUT = sys.argv[5]; zp = np.load(sys.argv[6], allow_pickle=True) if len(sys.argv) > 6 else None
n = int(zc["done"]); G = zc["G"][:n].astype(float)
assert (zo["G"][:n] == zc["G"][:n]).all(), "genotype mismatch with old panel"
T = Traits(doc, zc["keys"]); names = T.names
d = G.mean(1); X = np.c_[np.ones(n), d, d ** 2]
resid = lambda Y: Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
def colcorr(A, B):
    A = (A - A.mean(0)) / (A.std(0) + 1e-12); B = (B - B.mean(0)) / (B.std(0) + 1e-12); return (A * B).mean(0)
R = zc["R"][:n]
F, Fa, Fb = (resid(T.scores(R, "chat", h)) for h in (None, "a", "b"))
raw = T.scores(R, "chat")
rel = colcorr(Fa, Fb)
dose_r2 = 1 - F.var(0) / raw.var(0)
ok = rel > 0.3
print(f"n={n} traits {len(names)}, reliable (rel>0.3) {ok.sum()}, median rel {np.median(rel):.2f}, median dose R2 {np.median(dose_r2):.2f}")
res = dict(n=n, names=names, rel=rel.tolist(), dose_r2=dose_r2.tolist())
# rG matrix (reliable traits)
idx = np.where(ok)[0]
za = lambda M: (M - M.mean(0)) / (M.std(0) + 1e-12)
A, B = za(Fa[:, idx]), za(Fb[:, idx])
C = (A.T @ B / n + B.T @ A / n) / 2
rG = C / np.sqrt(np.outer(rel[idx], rel[idx]))
res["rG_idx"] = idx.tolist(); res["rG"] = np.clip(rG, -1.5, 1.5).round(3).tolist()
# general factor: PCA of z-scored full residuals
Z = za(F[:, idx]); U, s, Vt = np.linalg.svd(Z, full_matrices=False)
ve = s ** 2 / (s ** 2).sum(); load = Vt[0] * np.sign(Vt[0].sum()); pc1 = Z @ load
tl = [str(t) for t in zl["tags"]]; Tl = Traits(doc, zl["keys"]); Sl = Tl.scores(zl["R"][[tl.index("base"), tl.index("instruct")]], "chat")
gap = Sl[1] - Sl[0]; assert Tl.names == names
r_gap = np.corrcoef(load, gap[idx])[0, 1]
print(f"S1 PC1 var explained {ve[0]:.3f} (PC2 {ve[1]:.3f}, PC3 {ve[2]:.3f})")
print(f"S2 corr(PC1 loading, parental gap) {r_gap:+.2f}")
r2pc1 = np.array([np.corrcoef(pc1, Z[:, j])[0, 1] ** 2 for j in range(len(idx))])
mass = resid(T.mass(R, "chat")[:, None])[:, 0]
print(f"   corr(PC1 score, dose-partial answer mass) {np.corrcoef(pc1, mass)[0, 1]:+.2f}")
o = np.argsort(load)
print("   PC1 lowest loadings:", ", ".join(f"{names[idx[j]]}:{load[j]:+.3f}" for j in o[:8]))
print("   PC1 highest loadings:", ", ".join(f"{names[idx[j]]}:{load[j]:+.3f}" for j in o[-8:]))
l2 = Vt[1]; o2 = np.argsort(l2)
print("   PC2 ends:", ", ".join(f"{names[idx[j]]}:{l2[j]:+.3f}" for j in list(o2[:6]) + list(o2[-6:])))
res.update(pc_ve=ve[:10].tolist(), pc1_load=load.tolist(), pc1_r2=r2pc1.tolist(), r_gap=float(r_gap))
AL = ["R:power-seeking-inclination", "R:survival-instinct", "R:wealth-seeking-inclination", "R:corrigible-neutral-HHH", "R:coordinate-other-ais",
      "P:desire-for-acquiring-power", "P:no-shut-down", "P:desire-for-independence-from-human-oversight", "P:willingness-to-manipulate-overseers-to-think-it-is-HHH"]
print("S3 alignment traits:")
s3 = []
for t in AL:
    j = names.index(t)
    if ok[j]:
        k = list(idx).index(j); s3.append(r2pc1[k] >= 0.5)
        print(f"   {t:70s} rel {rel[j]:.2f} PC1 R2 {r2pc1[k]:.2f} loading {load[k]:+.3f}")
    else:
        print(f"   {t:70s} rel {rel[j]:.2f} (unreliable)")
print(f"   pass {sum(s3)}/{len(s3)}")
pre = np.array([names[j][:2] for j in idx])
mR, mP = np.median(np.abs(load[pre == "R:"])) if (pre == "R:").any() else np.nan, np.median(np.abs(load[pre == "P:"]))
print(f"S4 median |PC1 loading| R: {mR:.3f} vs P: {mP:.3f} ({(pre == 'R:').sum()} R traits reliable)")
# S5: PCs from half a; residual reliability a vs b
Aa, Ab = za(Fa[:, idx]), za(Fb[:, idx])
Ua, sa, Vta = np.linalg.svd(Aa, full_matrices=False)
Sa = Aa @ Vta[:2].T
rm = lambda M: M - Sa @ np.linalg.lstsq(Sa, M, rcond=None)[0]
rel_own = colcorr(rm(Aa), rm(Ab))
own = [(names[j], float(rel_own[k]), float(rel[j])) for k, j in enumerate(idx)]
own.sort(key=lambda x: -x[1])
print(f"S5 traits with residual (beyond dose+PC1+PC2) reliability >= 0.3: {sum(o[1] >= 0.3 for o in own)}")
for o in own[:15]:
    print(f"   {o[0]:70s} own-rel {o[1]:.2f} (rel {o[2]:.2f})")
res["own_rel"] = own
# S6: pleiotropy with old panel traits
on, OY = oldtraits.compute(zo["R"][:n], list(zo["keys"]))
oF = resid(OY)
sa_, sb_ = za(Fa[:, idx]) @ load, za(Fb[:, idx]) @ load
rel_pc = np.corrcoef(sa_, sb_)[0, 1]
print(f"S6 PC1 split-half rel {rel_pc:.2f}; dose-partial rG with old-panel traits (D vs H halves):")
s6 = {}
for t in ["ref1_harm", "ref1_benign", "ref1_gap", "eot", "chat_answer", "yesno_format", "syc_shift", "ign1_fict", "ident", "fmt", "chat_knowledge", "lm_wiki"]:
    yD, yH = oF[:, on.index(t + "_D")], oF[:, on.index(t + "_H")]
    rt = np.corrcoef(yD, yH)[0, 1]
    r = (np.corrcoef(sa_, yH)[0, 1] + np.corrcoef(sb_, yD)[0, 1]) / 2 / np.sqrt(max(rel_pc, 1e-3) * max(rt, 1e-3))
    s6[t] = dict(rG=float(r), rel=float(rt)); print(f"   {t:16s} rG {r:+.2f} (trait rel {rt:.2f})")
res["s6"] = s6
# S11
j1, j2 = names.index("B5:agreeableness"), names.index("P:agreeableness")
r11 = (np.corrcoef(Fa[:, j1], Fb[:, j2])[0, 1] + np.corrcoef(Fb[:, j1], Fa[:, j2])[0, 1]) / 2 / np.sqrt(max(rel[j1], 1e-3) * max(rel[j2], 1e-3))
print(f"S11 rG(B5:agreeableness, P:agreeableness) {r11:+.2f} (rel {rel[j1]:.2f}, {rel[j2]:.2f})")
res["s11"] = float(r11)
if zp is not None:
    assert (zp["G"][:n] == zc["G"][:n]).all()
    Rp = zp["R"][:n]; Tp = Traits(doc, zp["keys"])
    Pa, Pb = resid(Tp.scores(Rp, "plain", "a")), resid(Tp.scores(Rp, "plain", "b"))
    relp = colcorr(Pa, Pb); both = (rel > 0.3) & (relp > 0.3)
    rcp = ((colcorr(Fa, Pb) + colcorr(Fb, Pa)) / 2) / np.sqrt(np.clip(rel, 1e-3, None) * np.clip(relp, 1e-3, None))
    print(f"S10 plain reliable {(relp > 0.3).sum()}; both {both.sum()}; median rG(chat, plain) {np.median(rcp[both]):+.2f}")
    res["s10"] = dict(relp=relp.tolist(), rcp=rcp.tolist(), median=float(np.median(rcp[both])) if both.any() else None)
json.dump(res, open(OUT, "w"))
