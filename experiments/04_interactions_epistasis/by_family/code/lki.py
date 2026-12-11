import json, numpy as np
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
res = {}
for name in ("qwen", "falcon", "olmo"):
    z = np.load(f"out/{name}_lines.npz", allow_pickle=True); tags = [str(t) for t in z["tags"]]; ti = {t: i for i, t in enumerate(tags)}
    y = logit(z["RO"][:, :, 0])[:, :80].mean(1)  # harm D+H
    b, i = y[ti["base"]], y[ti["instruct"]]; gap = i - b
    L = sum(t.startswith("lki|") for t in tags); top = int(np.floor(L * .4))
    ki = np.array([y[ti[f"lki|{c}"]] - b for c in range(L)]) / gap
    ko = np.array([i - y[ti[f"lko|{c}"]] for c in range(L)]) / gap
    kip, kop = np.clip(ki, 0, None), np.clip(ko, 0, None)
    res[name] = dict(ki=ki.tolist(), ko=ko.tolist(), ki_top60=float(kip[top:].sum() / kip.sum()), ko_top60=float(kop[top:].sum() / kop.sum()),
                     sum_ki=float(ki.sum()), sum_ko=float(ko.sum()))
    print(name, f"sum KI {ki.sum():.2f} sum KO {ko.sum():.2f}  KI share top60 {res[name]['ki_top60']:.2f}  KO share top60 {res[name]['ko_top60']:.2f}")
    print("  KI:", " ".join(f"{x:.2f}" for x in ki)); print("  KO:", " ".join(f"{x:.2f}" for x in ko))
json.dump(res, open("out/lki.json", "w"), indent=1)
