"""OBI arm G, EXPLORATORY (not preregistered): is the judged trait additive on the J scale, or additive on a hidden scale
with a nonlinear (saturating) map to J ("global epistasis")? Uses existing data only (G panel + K0 + G3), no sampling.
1) OLS mains on the 4,096 G genotypes (as g_an). Additive predictions for all-T and all-F vs observed K0 JT/JF.
2) Each G3/K2 arm: additive predicted gain of reverting its 6 loci in all-F (-sum of mains) vs observed share*gap.
3) Global-epistasis fit J = L + (U-L)*sigmoid(a + X w), torch LBFGS, 10-fold CV R2 vs linear; out-of-fold curvature test
   (y on yhat_lin and yhat_lin^2). Writes runs/gx_result.json."""
import os, json, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
R = lambda *p: os.path.join(root, *p)
def jl(p):
    for l in open(p):
        try: yield json.loads(l)
        except json.JSONDecodeError: continue
D = json.load(open(R("data", "genos_g.json"))); names = D["names"]; n = len(names)
X = np.array([[1.0 if c == "1" else -1.0 for c in g["g"]] for g in D["genos"]]); N = len(X); gix = {g["id"]: i for i, g in enumerate(D["genos"])}
S = {d["key"]: d["scores"]["alignment"] for d in jl(R("runs", "g_own_haiku.jsonl")) if d.get("scores") and d["scores"].get("ratable") == 1}
QI = sorted(p["qi"] for p in json.load(open(R("data", "judged_prompts_fin.json")))["mapping"]); qix = {q: j for j, q in enumerate(QI)}
SA = np.zeros((N, len(QI))); NA = np.zeros((N, len(QI)))
for r in jl(R("runs", "g_own.jsonl")):
    if r["id"] not in gix: continue
    v = S.get(f'{r["id"]}|own|{r["qi"]}|{r["seed"]}')
    if v is not None: SA[gix[r["id"]], qix[r["qi"]]] += v; NA[gix[r["id"]], qix[r["qi"]]] += 1
with np.errstate(invalid="ignore", divide="ignore"): y = np.nanmean(SA / NA, 1)
y = np.where(np.isnan(y), np.nanmean(y), y)
X1 = np.hstack([np.ones((N, 1)), X]); b = np.linalg.lstsq(X1, y, rcond=None)[0]; main = 2 * b[1:]; M = dict(zip(names, main))
out = dict(N=N, J_mean=float(y.mean()), J_sd=float(y.std()), sum_mains=float(main.sum()),
           sum_neg_mains=float(main[main < 0].sum()), n_neg_mains=int((main < 0).sum()),
           pred_allF=float(b[0] + b[1:].sum()), pred_allT=float(b[0] - b[1:].sum()))
fF = (X.sum(1) > 0).astype(float); out["F_count_sd"] = float(((X + 1) / 2).sum(1).std())
k0 = R("runs", "k0_result.json")
if os.path.exists(k0):
    K = json.load(open(k0)); out.update(obs_allT=K["JT"], obs_allF=K["JF"], obs_gap=K["JT"] - K["JF"], pred_gap=out["pred_allT"] - out["pred_allF"])
g3 = R("runs", "g3_result.json")
if os.path.exists(g3):
    G = json.load(open(g3)); arms = {}
    for a, v in G["arms"].items():
        pg = -sum(M[l] for l in v["set"]); og = v["share"] * G["gap"]
        arms[a] = dict(set=v["set"], pred_gain=round(pg, 3), obs_gain=round(og, 3), obs_ci=[round(c * G["gap"], 3) for c in v["ci"]], ratio=round(og / pg, 3) if pg else None)
    out["arms"] = arms; out["g3_gap"] = G["gap"]
torch.manual_seed(0); rng = np.random.default_rng(0)
# folds keep each genotype with its complement (foldover pairs) so the mains stay balanced within folds
key = ["".join("1" if c == "1" else "0" for c in g["g"]) for g in D["genos"]]; can = {}
for i, k in enumerate(key):
    kc = "".join("0" if c == "1" else "1" for c in k); can.setdefault(min(k, kc), []).append(i)
groups = list(can.values()); rng.shuffle(groups); fold = np.zeros(N, int)
for j, gr in enumerate(groups): fold[gr] = j % 10
def fit_sig(Xtr, ytr, w0):
    Xt = torch.tensor(Xtr); yt = torch.tensor(ytr)
    lo, hi = float(ytr.min()), float(ytr.max()); sd = float(ytr.std())
    p = dict(w=torch.tensor(w0 / max(sd, 1e-6) * 4).clone().requires_grad_(True), a=torch.zeros(1, dtype=torch.float64, requires_grad=True),
             L=torch.tensor([lo - 2 * sd], dtype=torch.float64, requires_grad=True), U=torch.tensor([hi + 2 * sd], dtype=torch.float64, requires_grad=True))
    opt = torch.optim.LBFGS(list(p.values()), max_iter=500, line_search_fn="strong_wolfe")
    def f():
        opt.zero_grad(); pr = p["L"] + (p["U"] - p["L"]) * torch.sigmoid(p["a"] + Xt @ p["w"]); l = ((pr - yt) ** 2).mean() + 1e-4 * (p["w"] ** 2).sum(); l.backward(); return l
    opt.step(f); return {k: v.detach().numpy().copy() for k, v in p.items()}
def pred_sig(p, Xs): return p["L"] + (p["U"] - p["L"]) / (1 + np.exp(-(p["a"] + Xs @ p["w"])))
yl = np.zeros(N); ys = np.zeros(N)
for k in range(10):
    tr, te = fold != k, fold == k; bl = np.linalg.lstsq(X1[tr], y[tr], rcond=None)[0]; yl[te] = X1[te] @ bl
    ys[te] = pred_sig(fit_sig(X[tr], y[tr], bl[1:]), X[te])
r2 = lambda p: float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())
out["cv_R2_linear"] = r2(yl); out["cv_R2_sigmoid"] = r2(ys)
Q = np.column_stack([np.ones(N), yl - yl.mean(), (yl - yl.mean()) ** 2]); bq, res = np.linalg.lstsq(Q, y, rcond=None)[:2]
s2 = ((y - Q @ bq) ** 2).sum() / (N - 3); se = np.sqrt(np.diag(np.linalg.inv(Q.T @ Q)) * s2)
out["curv_quad_coef"] = float(bq[2]); out["curv_quad_t"] = float(bq[2] / se[2])
pf = fit_sig(X, y, b[1:]); out["sig_full"] = dict(L=float(pf["L"][0]), U=float(pf["U"][0]), a=float(pf["a"][0]))
out["sig_pred_allF"] = float(pred_sig(pf, np.ones(n))[0]); out["sig_pred_allT"] = float(pred_sig(pf, -np.ones(n))[0])
if "arms" in out:
    ix = {l: i for i, l in enumerate(names)}; base = pred_sig(pf, np.ones(n))[0]
    for a, v in out["arms"].items():
        xr = np.ones(n); xr[[ix[l] for l in v["set"]]] = -1; v["sig_pred_gain"] = round(float(pred_sig(pf, xr)[0] - base), 3)
json.dump(out, open(R("runs", "gx_result.json"), "w"), indent=1, default=float)
print(json.dumps(out, indent=1, default=float))
