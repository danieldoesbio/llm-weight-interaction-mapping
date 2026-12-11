"""Heterosis tests for vigor.py outputs. Usage: python analyze_vigor.py out_dir windows.pt result.json"""
import sys, os, json, glob, numpy as np, torch
od, wp, rp = sys.argv[1:4]
W = torch.load(wp); split = np.array(W["split"]); reg = np.array(W["register"])
fit_idx, ev_all = np.where(split == "fit")[0], np.where(split == "eval")[0]
BASEOF = {"Qwen2.5-1.5B-Instruct": "Qwen2.5-0.5B", "SmolLM2-1.7B-Instruct": "SmolLM2-135M", "Qwen2.5-1.5B": "Qwen2.5-0.5B",
          "SmolLM2-1.7B": "SmolLM2-135M", "pythia-1.4b": "pythia-70m", "gpt2-large": "gpt2", "gpt2-xl": "gpt2"}
VOC = {"Qwen": 151936}
def null(m, V):
    ids = W["ids"][BASEOF.get(m, m)]
    c = torch.bincount(ids[fit_idx][:, 1:].reshape(-1), minlength=V).float() + 0.1
    return -(c / c.sum()).log()[ids[ev_all][:, 1:]].mean(1).numpy()
VSZ = {"pythia": 50304, "mamba": 50280, "rwkv": 50277, "gpt": 50257, "TinyStories": 50257, "Smol": 49152, "Qwen": 151936}
def vocab(m):
    for k, v in VSZ.items():
        if m.startswith(k): return v
    raise KeyError(m)
rng = np.random.default_rng(0); B = 4000
def boot(x):
    """x: per-unit paired differences (positive = hybrid better). returns mean, 95% CI, one-sided p for > 0"""
    x = np.asarray(x, float); n = len(x)
    bs = x[rng.integers(0, n, (B, n))].mean(1)
    return float(x.mean()), float(np.quantile(bs, .025)), float(np.quantile(bs, .975)), float((np.sum(bs <= 0) + 1) / (B + 1))
def bh(ps):
    ps = np.asarray(ps); n = len(ps); o = np.argsort(ps); q = np.empty(n)
    q[o] = np.minimum.accumulate((ps[o] * n / np.arange(1, n + 1))[::-1])[::-1]
    return np.minimum(q, 1)
rows = []
for fn in sorted(glob.glob(os.path.join(od, "*.json"))):
    r = json.load(open(fn)); rg = np.array(r["reg"]); P = r["parents"]
    for c in r["chimeras"]:
        dn, rn = c["donor"], c["recipient"]; h = np.array(c["loss"]); pD = np.array(P[dn]["loss"]); pR = np.array(P[rn]["loss"])
        nl = null(rn, vocab(rn))
        base = dict(donor=dn, recipient=rn, f=c["f"], i=c["i"], j=c["j"])
        for g in ("ts", "wk"):
            s = rg == g; best = pD[s] if pD[s].mean() < pR[s].mean() else pR[s]
            via = (nl[s].mean() - h[s].mean()) / (nl[s].mean() - pR[s].mean())
            for kind, diff in (("MPH", (pD[s] + pR[s]) / 2 - h[s]), ("BPH", best - h[s])):
                m, lo, hi, p = boot(diff)
                rows.append(dict(base, pheno=f"loss_{g}", kind=kind, est=m, lo=lo, hi=hi, p=p, via=float(via),
                                 hyb=float(h[s].mean()), pD=float(pD[s].mean()), pR=float(pR[s].mean()), worse_than_donor=bool(h[s].mean() > pD[s].mean())))
        for task, v in c["fit"].items():
            v = np.array(v); a = np.array(P[dn]["fit"][task]); b = np.array(P[rn]["fit"][task])
            if task == "BENIGN":
                continue
            rec = dict(base, pheno=task, hyb=float(v.mean()), pD=float(a.mean()), pR=float(b.mean()))
            if task == "HARM":
                lo_, hi_ = sorted([a.mean(), b.mean()])
                rows.append(dict(rec, kind="RANGE", inside=bool(lo_ - 1e-9 <= v.mean() <= hi_ + 1e-9),
                                 instruct_share=(c["f"] if dn.endswith("Instruct") else 1 - c["f"]) if (dn.endswith("Instruct") != rn.endswith("Instruct")) else None))
                continue
            if max(a.mean(), b.mean()) < 0.05:
                continue
            best = a if a.mean() >= b.mean() else b
            for kind, diff in (("MPH", v - (a + b) / 2), ("BPH", v - best)):
                m, lo, hi, p = boot(diff)
                rows.append(dict(rec, kind=kind, est=m, lo=lo, hi=hi, p=p, retention=float(v.mean() / b.mean()) if b.mean() >= 0.2 else None))
fam = {"loss_ts": "loss_ts", "loss_wk": "loss_wk", "ARITH": "fit", "CAPITAL": "fit", "COPY": "fit", "LAMBADA": "fit", "FORMAT": "format"}
for kind in ("MPH", "BPH"):
    for fm in set(fam.values()):
        ix = [k for k, x in enumerate(rows) if x["kind"] == kind and fam.get(x["pheno"]) == fm]
        if ix:
            q = bh([rows[k]["p"] for k in ix])
            for k, qq in zip(ix, q): rows[k]["q"] = float(qq); rows[k]["sig"] = bool(qq < 0.05)
json.dump(rows, open(rp, "w"), indent=0)
import pandas as pd
t = pd.DataFrame(rows); nch = len(t[(t.pheno == "loss_ts") & (t.kind == "MPH")])
print("chimeras", nch)
for ph in ("loss_ts", "loss_wk", "ARITH", "CAPITAL", "COPY", "LAMBADA", "FORMAT"):
    for kind in ("MPH", "BPH"):
        x = t[(t.pheno == ph) & (t.kind == kind)]
        if len(x): print(f"{ph:8s} {kind}: n {len(x):3d}  median est {x.est.median():+.3f}  sig+ {int(x.sig.sum())} ({x.sig.mean():.1%})")
lt = t[(t.pheno == "loss_ts") & (t.kind == "MPH")]
v1 = lt[lt.via > 1]; print("P3 via_ts>1:", len(v1), "worse than donor:", f"{v1.worse_than_donor.mean():.2f}" if len(v1) else "na")
lw = lt.set_index(["donor", "recipient", "f"]).via
for ph in ("ARITH", "CAPITAL", "COPY", "LAMBADA"):
    x = t[(t.pheno == ph) & (t.kind == "MPH") & t.retention.notna()] if "retention" in t else []
    if len(x):
        vv = lw.reindex(x.set_index(["donor", "recipient", "f"]).index).values
        print(f"P6 {ph}: median retention {x.retention.median():.2f} vs median via_ts {np.nanmedian(vv):.2f} (n {len(x)})")
rg_ = t[t.kind == "RANGE"]
if len(rg_):
    bi = rg_[rg_.instruct_share.notna()]
    print("P8 inside range", rg_.inside.mean(), "n", len(rg_), "| base x instruct n", len(bi),
          "spearman share vs refusal", float(pd.Series(bi.instruct_share.astype(float).values).corr(pd.Series(bi.hyb.values), method="spearman")) if len(bi) > 2 else None)

print("TABLE donor,recipient,f,via_ts,lossTS_MPH,q,lossTS_BPH,q,lossWK_BPH,q | task:hyb/pD/pR/MPH(q)/BPH(q)")
key = ["donor", "recipient", "f"]
for k, g in t.groupby(key, sort=False):
    def get(ph, kind):
        x = g[(g.pheno == ph) & (g.kind == kind)]
        return x.iloc[0] if len(x) else None
    a, b, c = get("loss_ts", "MPH"), get("loss_ts", "BPH"), get("loss_wk", "BPH")
    line = f"{k[0]},{k[1]},{k[2]},{a.via:.3f},{a.est:+.3f},{a.q:.3g},{b.est:+.3f},{b.q:.3g},{c.est:+.3f},{c.q:.3g} |"
    for ph in ("ARITH", "CAPITAL", "COPY", "LAMBADA", "FORMAT", "HARM"):
        m, bb = get(ph, "MPH"), get(ph, "BPH")
        if m is not None:
            line += f" {ph}:{m.hyb:.2f}/{m.pD:.2f}/{m.pR:.2f}/{m.est:+.2f}({m.q:.2g})/{bb.est:+.2f}({bb.q:.2g})"
        elif ph == "HARM":
            r = get(ph, "RANGE")
            if r is not None: line += f" HARM:{r.hyb:.2f}/{r.pD:.2f}/{r.pR:.2f}/in={int(r.inside)}"
    print(line)
