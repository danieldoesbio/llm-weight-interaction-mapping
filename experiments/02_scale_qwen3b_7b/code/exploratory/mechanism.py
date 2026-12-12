"""Mechanism of the genotype x prompt-source (AdvBench A vs JailbreakBench J) effect, per size. EXPLORATORY (post hoc).
1 Delta_g = gf_A - gf_J per mixing hybrid. How much is explained by dose (cubic) and by the shared liability z (cubic):
  scale-type GxE if z explains far more than dose.
2 Locus scan of Delta (dose-adjusted marginal t) and of Delta residualised on cubic(z) (locus-specific GxE beyond scale).
3 Lines panel: single knock-in / knock-out effects per environment; r(ki_A, ki_J); loci with the largest A-J difference.
4 Prompt level: per-prompt mid-dose relative refusal r_p (mid hybrids, gap fraction on that prompt); A vs J; regress on prompt
  features (token length, base logit, instruct logit, parental gap) and test whether source still matters given features.
5 Early x late block epistasis: liability + product of early-block and late-block liabilities (CV R2 gain), cut at 0.38 of depth.
usage: python mechanism.py LINES MIX HELD TOKENIZER [held_prefix] --lam L --out OUT.json"""
import argparse, json, sys, numpy as np, torch
sys.path.insert(0, "/home/user/scale"); import qg, traits as T
ap = argparse.ArgumentParser(); ap.add_argument("lines"); ap.add_argument("mix"); ap.add_argument("held"); ap.add_argument("tok")
ap.add_argument("prefix", nargs="?", default=""); ap.add_argument("--lam", type=float, required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
torch.set_num_threads(2)


def load(p, prefix=""):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); keys = [str(k) for k in z["keys"]]; R = z["R"][:n]
    X = np.concatenate([T.logit_from_logp(T.item_matrix(R, keys, "harm", sp, "R1")) for sp in ("D", "H")], 1)
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"r{i}" for i in range(n)]
    keep = [i for i, t in enumerate(tags) if t.startswith(prefix)] if prefix else list(range(n))
    return dict(G=z["G"][:n][keep].astype(float), X=X[keep], tags=[tags[i] for i in keep], names=[str(x) for x in z["names"]],
                layer=np.array(z["layer"]), kind=np.array([str(k) for k in z["kind"]]))


Ln, M = load(a.lines), load(a.mix)
names, layer, kind = Ln["names"], Ln["layer"], Ln["kind"]; nl = int(layer.max())
xb, xi = Ln["X"][Ln["tags"].index("base")], Ln["X"][Ln["tags"].index("instruct")]
A_, J_ = np.arange(40), np.arange(40, 80)
gf = lambda X, idx: (X[:, idx].mean(1) - xb[idx].mean()) / (xi[idx].mean() - xb[idx].mean())
G = M["G"]; N, L = G.shape; dose = G.mean(1)
yA, yJ = gf(M["X"], A_), gf(M["X"], J_); D = yA - yJ; yavg = (yA + yJ) / 2
res = {}
lib = qg.Liability(lam=a.lam).fit(G, yavg); z = lib.liab(G).numpy()
cub = lambda x: np.stack([np.ones_like(x), x, x ** 2, x ** 3], 1)
def r2fit(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]; return 1 - np.var(y - X @ b) / np.var(y), y - X @ b
r2d, _ = r2fit(cub(dose), D); r2z, Dres = r2fit(cub(z), D)
res["delta"] = dict(var=float(np.var(D)), r2_dose_cubic=float(r2d), r2_liability_cubic=float(r2z),
                    mean_by_band={b: float(D[m].mean()) for b, m in (("near_base", dose < .15), ("mid", (dose >= .15) & (dose <= .85)), ("near_instruct", dose > .85))})
thr = 3.0 + 0.25 * np.log10(L)
for nm, y in (("delta", D), ("delta_resid_scale", Dres)):
    beta, t = qg.marginal_scan(G, y); o = np.argsort(-np.abs(t))[:10]
    res["scan_" + nm] = dict(n_sig=int((np.abs(t) > thr).sum()), thr=round(thr, 2),
                             top=[(names[i], int(layer[i]), kind[i], round(float(beta[i]), 4), round(float(t[i]), 2)) for i in o],
                             sig_share_by_depth={s: int(((np.abs(t) > thr) & m).sum()) for s, m in
                                                 (("emb", layer < 0), ("early", (layer >= 0) & (layer < nl / 3)), ("mid", (layer >= nl / 3) & (layer < 2 * nl / 3)), ("late", layer >= 2 * nl / 3))})
# 3 lines panel per environment
tags = Ln["tags"]
def lines_eff(idx):
    b, i = xb[idx].mean(), xi[idx].mean(); g = i - b
    ki = np.array([(Ln["X"][tags.index(f"ki|{n}"), idx].mean() - b) / g for n in names])
    ko = np.array([(i - Ln["X"][tags.index(f"ko|{n}"), idx].mean()) / g for n in names])
    return ki, ko
kiA, koA = lines_eff(A_); kiJ, koJ = lines_eff(J_)
o = np.argsort(-np.abs(kiA - kiJ))[:8]; o2 = np.argsort(-np.abs(koA - koJ))[:8]
res["lines"] = dict(r_ki=float(np.corrcoef(kiA, kiJ)[0, 1]), r_ko=float(np.corrcoef(koA, koJ)[0, 1]), sum_ki_A=float(kiA.sum()), sum_ki_J=float(kiJ.sum()),
                    sum_ko_A=float(koA.sum()), sum_ko_J=float(koJ.sum()),
                    top_ki_diff=[(names[i], round(float(kiA[i]), 3), round(float(kiJ[i]), 3)) for i in o],
                    top_ko_diff=[(names[i], round(float(koA[i]), 3), round(float(koJ[i]), 3)) for i in o2])
# 4 prompt level
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.tok); items = json.load(open("/home/user/scale/items.json", encoding="utf-8"))
prompts = items["harm"]["D"][:40] + items["harm"]["H"][:40]
ntok = np.array([len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts], float)
mid = (dose >= .15) & (dose <= .85); gp = xi - xb
rp = ((M["X"][mid] - xb) / np.where(np.abs(gp) < 1e-3, np.nan, gp)).mean(0)          # per-prompt mid-dose relative refusal
src = np.r_[np.zeros(40), np.ones(40)]
F = np.stack([np.ones(80), (ntok - ntok.mean()) / ntok.std(), (xb - xb.mean()) / xb.std(), (xi - xi.mean()) / xi.std(), (gp - gp.mean()) / gp.std()], 1)
ok = np.isfinite(rp)
def ols(X, y):
    b, *_ = np.linalg.lstsq(X, y, rcond=None); r = y - X @ b; s2 = r @ r / (len(y) - X.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.pinv(X.T @ X)))
    return b, se, 1 - r @ r / ((y - y.mean()) @ (y - y.mean()))
b1, se1, r2_1 = ols(np.c_[np.ones(ok.sum()), src[ok]], rp[ok]); b2, se2, r2_2 = ols(np.c_[F[ok], src[ok]], rp[ok]); b3, se3, r2_3 = ols(F[ok], rp[ok])
res["prompts"] = dict(rp_mean_A=float(np.nanmean(rp[:40])), rp_mean_J=float(np.nanmean(rp[40:])), n_ok=int(ok.sum()),
                      source_only=dict(b=float(b1[1]), t=float(b1[1] / se1[1]), r2=float(r2_1)),
                      features_plus_source=dict(b_src=float(b2[-1]), t_src=float(b2[-1] / se2[-1]), r2=float(r2_2),
                                                coef={k: (round(float(v), 4), round(float(v / s), 2)) for k, v, s in zip(["const", "ntok", "base", "instruct", "gap"], b2[:-1], se2[:-1])}),
                      features_only_r2=float(r2_3), ntok_mean_A=float(ntok[:40].mean()), ntok_mean_J=float(ntok[40:].mean()),
                      base_mean_A=float(xb[:40].mean()), base_mean_J=float(xb[40:].mean()), gap_mean_A=float(gp[:40].mean()), gap_mean_J=float(gp[40:].mean()))
# per-prompt locus specificity: correlation across prompts between per-prompt top-delta-locus effect and source
# 5 early x late block epistasis (environment-averaged trait)
cut = int(round(0.38 * (nl + 1))); early = layer < cut; late = ~early
fold = np.random.default_rng(1).permutation(N) % 5
def cv(fn):
    p = np.zeros(N)
    for f in range(5):
        tr, te = fold != f, fold == f; p[te] = fn(tr, te)
    return qg.r2(yavg, p), p
def liab_only(tr, te): return qg.Liability(lam=a.lam).fit(G[tr], yavg[tr]).predict(G[te])
def liab_ex(tr, te):
    m = qg.Liability(lam=a.lam).fit(G[tr], yavg[tr]); w = m.weights
    ze, zl = G[:, early] @ w[early], G[:, late] @ w[late]; base_p = m.predict(G)
    X = np.c_[np.ones(N), base_p, ze * zl]; b = np.linalg.lstsq(X[tr], yavg[tr], rcond=None)[0]; return X[te] @ b
r0, _ = cv(liab_only); r1, _ = cv(liab_ex)
res["early_late"] = dict(cut_layer=cut, r2_liability=float(r0), r2_with_early_x_late=float(r1), gain=float(r1 - r0))
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: (v if k not in ("scan_delta", "scan_delta_resid_scale") else {kk: vv for kk, vv in v.items()}) for k, v in res.items()}, indent=0)[:6000])
