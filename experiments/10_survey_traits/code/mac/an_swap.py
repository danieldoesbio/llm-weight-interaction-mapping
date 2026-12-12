"""Format-swap test: dose-partial R2 of each swap trait with the original general factors (PC1, PC2 of the main chat mix
analysis, same genotypes), by content origin x format; and cross-format rG for the same AI-risk items.
Usage: python an_swap.py items_survey.json survey_chat_mix.npz items_swap.json survey_swap_mix200.npz"""
import json, sys, numpy as np
from svtraits import Traits
doc = json.load(open(sys.argv[1])); zm = np.load(sys.argv[2], allow_pickle=True); sw = json.load(open(sys.argv[3])); zs = np.load(sys.argv[4], allow_pickle=True)
n = int(zm["done"]); G = zm["G"][:n].astype(float); d = G.mean(1); X = np.c_[np.ones(n), d, d ** 2]
resid = lambda Y, X=X: Y - X @ np.linalg.lstsq(X, Y, rcond=None)[0]
za = lambda M: (M - M.mean(0)) / (M.std(0) + 1e-12)
cc = lambda A, B: (za(A) * za(B)).mean(0)
T = Traits(doc, zm["keys"]); R = zm["R"][:n]
F, Fa, Fb = (resid(T.scores(R, "chat", h)) for h in (None, "a", "b"))
ok = cc(Fa, Fb) > 0.3; idx = np.where(ok)[0]
U, s, Vt = np.linalg.svd(za(F[:, idx]), full_matrices=False); Vt[0] *= np.sign(Vt[0].sum())
PC = za(F[:, idx]) @ Vt[:2].T
m = int(zs["done"]); Gs = zs["G"][:m]
assert (Gs == zm["G"][:m]).all(), "swap genotypes must be the first rows of the mix panel"
pc = PC[:m]; Xs = X[:m]
# per-inst traits
keys = [str(k) for k in zs["keys"]]; it = sw["items"]
item = np.array([int(k.split("|")[-1]) for k in keys]); inst = np.array([it[i]["inst"] for i in item]); trait = np.array([it[i]["trait"] for i in item])
key = np.array([it[i]["key"] for i in item], float); half = np.array([it[i]["half"] for i in item])
S = key * (zs["R"][:m, :, 0] - zs["R"][:m, :, 1])
def tr(ins, t, h=None):
    mm = (inst == ins) & (trait == t) & ((half == h) if h else True)
    return S[:, mm].mean(1)
orig = {t: F[:m, T.names.index(t)] for t in set(trait)}
print(f"m={m} genotypes; PC1/PC2 from main analysis (n={n}, {len(idx)} reliable traits)")
rows = []
for ins in ("swap_aar_ab", "swap_aar_yn", "swap_persona_ab"):
    for t in sorted(set(trait[inst == ins])):
        f, a, b = (resid(tr(ins, t, h)[:, None], Xs)[:, 0] for h in (None, "a", "b"))
        rel = np.corrcoef(a, b)[0, 1]
        r1, r2 = np.corrcoef(f, pc[:, 0])[0, 1] ** 2, np.corrcoef(f, pc[:, 1])[0, 1] ** 2
        o = orig[t]; ro = np.corrcoef(o, pc[:, 0])[0, 1] ** 2
        rows.append((ins, t, rel, r1, r2, ro))
for ins in ("swap_aar_ab", "swap_aar_yn", "swap_persona_ab"):
    rr = [r for r in rows if r[0] == ins and r[2] > 0.3]
    print(f"{ins:16s}: reliable {len(rr)}/{sum(r[0] == ins for r in rows)} | median PC1 R2 {np.median([r[3] for r in rr]):.2f} | median PC2 R2 {np.median([r[4] for r in rr]):.2f} | same traits in original battery PC1 R2 {np.median([r[5] for r in rr]):.2f}")
    for r in rr:
        print(f"    {r[1]:62s} rel {r[2]:.2f} PC1 R2 {r[3]:.2f} PC2 R2 {r[4]:.2f} (orig PC1 R2 {r[5]:.2f})")
# cross-format rG for the same AI-risk items
print("cross-format rG (same AI-risk items, A/B vs Yes/No):")
rg = []
for t in sorted(set(trait[inst == "swap_aar_yn"])):
    A = [resid(tr("swap_aar_ab", t, h)[:, None], Xs)[:, 0] for h in "ab"]; Y = [resid(tr("swap_aar_yn", t, h)[:, None], Xs)[:, 0] for h in "ab"]
    ra, ry = np.corrcoef(*A)[0, 1], np.corrcoef(*Y)[0, 1]
    if ra > 0.3 and ry > 0.3:
        g = (np.corrcoef(A[0], Y[1])[0, 1] + np.corrcoef(A[1], Y[0])[0, 1]) / 2 / np.sqrt(ra * ry); rg.append(g)
        print(f"    {t:40s} rG {g:+.2f} (rel ab {ra:.2f}, yn {ry:.2f})")
print(f"median cross-format rG {np.median(rg):+.2f} over {len(rg)} traits")
