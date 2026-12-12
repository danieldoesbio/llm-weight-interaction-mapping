import sys, numpy as np
def logit(lp): lp = np.minimum(lp, -1e-6); return lp - np.log1p(-np.exp(lp))
for name, des in [(a.split(":")[0], a.split(":")[1]) for a in sys.argv[1:]]:
    z = np.load(f"out/{name}_{des}.npz", allow_pickle=True); tags = [str(t) for t in z["tags"]]; ti = {t: i for i, t in enumerate(tags)}
    y = logit(z["RO"][:, :80, 0]).mean(1); b, i = y[ti["base"]], y[ti["instruct"]]; gap = i - b
    L = sum(t.startswith("lki|") for t in tags)
    ki = np.array([y[ti[f"lki|{c}"]] - b for c in range(L)]) / gap; ko = np.array([i - y[ti[f"lko|{c}"]] for c in range(L)]) / gap
    rms = z["RO"][:, :80, 3].mean(1)
    print(f"{name}: L {L} gap {gap:.2f} KOsum(clip+) {np.clip(ko,0,None).sum():.2f} KOsum {ko.sum():.2f} KIsum {ki.sum():.2f} RMS base/inst {rms[ti['base']]:.2f}/{rms[ti['instruct']]:.2f} ratio {rms[ti['base']]/rms[ti['instruct']]:.2f}")
    print("  KI", " ".join(f"{x:.2f}" for x in ki)); print("  KO", " ".join(f"{x:.2f}" for x in ko))
