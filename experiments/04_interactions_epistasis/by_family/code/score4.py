"""Pooled (harm D+H, 80 prompts) trait I(c) with own and fixed final RMS, any pair/design."""
import sys, json, numpy as np, torch, glob
from safetensors.torch import load_file
sys.path.insert(0, "/home/user/epx/rx"); import rx
torch.set_grad_enabled(False)
def W(d):
    out = {}
    for f in glob.glob(f"{d}/*.safetensors"):
        sd = load_file(f)
        for k in ["lm_head.weight", "model.embed_tokens.weight", "model.norm.weight"]:
            if k in sd: out[k] = sd[k].float()
    return out
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
name, des = sys.argv[1], sys.argv[2]
z = np.load(f"out/{name}_{des}.npz", allow_pickle=True); tags = [str(t) for t in z["tags"]]; ti = {t: i for i, t in enumerate(tags)}
H = np.load(f"out/{name}_{des}.hid.npy", mmap_mode="r"); L = H.shape[2]; Rid = torch.tensor(z["Rid"])
wb, wi = W(rx.PAIRS[name][0]), W(rx.PAIRS[name][1])
P = {0: (wb["model.norm.weight"], wb.get("lm_head.weight", wb["model.embed_tokens.weight"])), 1: (wi["model.norm.weight"], wi.get("lm_head.weight", wi["model.embed_tokens.weight"]))}
hsel = lambda t: torch.tensor(H[ti[t], :80, L - 1].astype(np.float32))
rms = lambda h: h.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
def tr(h, side, r):
    g, Wu = P[side]; lp = torch.log_softmax((h / r * g) @ Wu.T, -1); return logit(torch.logsumexp(lp[:, Rid], -1).numpy())
hb, hi_ = hsel("base"), hsel("instruct"); rng = np.random.default_rng(0)
cuts = sorted({int(t.split("|")[1]) for t in tags if t.startswith("lo|")})[1:-1]
stored = logit(z["RO"][:, :80, 0])
rows = []
for c in cuts:
    hl, hh = hsel(f"lo|{c}"), hsel(f"hi|{c}"); S = [(hb, 0), (hl, 0), (hh, 1), (hi_, 1)]
    ref = torch.stack([rms(h) for h, _ in S]).mean(0)
    yo = [stored[ti[t]] for t in ("base", f"lo|{c}", f"hi|{c}", "instruct")]
    yf = [tr(h, s, ref) for h, s in S]
    r = {"c": c}
    for k, y in (("own", yo), ("fixed", yf)):
        v = y[3] - y[1] - y[2] + y[0]; g = y[3] - y[0]
        bo = [v[ix].mean() / g[ix].mean() for ix in (rng.integers(0, 80, 80) for _ in range(2000))]
        r[k] = float(v.mean() / g.mean()); r[k + "_ci"] = [float(np.percentile(bo, 2.5)), float(np.percentile(bo, 97.5))]
    r["f_lo"] = float((yo[1] - yo[0]).mean() / (yo[3] - yo[0]).mean()); r["f_hi"] = float((yo[2] - yo[0]).mean() / (yo[3] - yo[0]).mean())
    rows.append(r)
    print(f"c={c:2d} f_lo {r['f_lo']:.2f} f_hi {r['f_hi']:.2f} own {r['own']:.2f} [{r['own_ci'][0]:.2f},{r['own_ci'][1]:.2f}] fixed {r['fixed']:.2f} [{r['fixed_ci'][0]:.2f},{r['fixed_ci'][1]:.2f}]")
pk = max(rows, key=lambda r: r["own"]); pkf = max(rows, key=lambda r: r["fixed"])
print(f"PEAK own c={pk['c']} {pk['own']:.2f}; fixed at that cut {pk['fixed']:.2f}; gain part {pk['own']-pk['fixed']:.2f}; max fixed c={pkf['c']} {pkf['fixed']:.2f}")
json.dump(rows, open(f"out/{name}_pooled_curve.json", "w"), indent=1)
