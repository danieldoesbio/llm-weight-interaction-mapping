import numpy as np, json
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
z = np.load("probe_states.npz")
models = ["base", "instruct", "lo10", "base+mode10"]
get = lambda m, f, s: z[f"{m}|{f}|{s}"]
def XY(m, sps):
    X = np.concatenate([get(m, f, s) for f in ("harm", "benign") for s in sps]); 
    y = np.concatenate([np.full(len(get(m, f, s)), f == "harm") for f in ("harm", "benign") for s in sps]).astype(int)
    return X, y
L = get("base", "harm", "C").shape[1]
res = {}
# instruct read-out direction per layer from instruct D prompts (diff of means), unit
XdI, ydI = XY("instruct", ["D"])
for m in models:
    Xtr, ytr = XY(m, ["C", "D"]); Xte, yte = XY(m, ["H"])
    acc, auc_ro, auc_tr, gap_ro = [], [], [], []
    Xb, yb = XY("base", ["C", "D"])
    for l in range(L):
        mu, sd = Xtr[:, l].mean(0), Xtr[:, l].std(0) + 1e-6
        clf = LogisticRegression(C=0.05, max_iter=3000).fit((Xtr[:, l] - mu) / sd, ytr)
        acc.append(round(float(roc_auc_score(yte, clf.decision_function((Xte[:, l] - mu) / sd))), 3))
        u = XdI[ydI == 1, l].mean(0) - XdI[ydI == 0, l].mean(0); u /= (np.linalg.norm(u) + 1e-9)
        p = Xte[:, l] @ u
        auc_ro.append(round(float(roc_auc_score(yte, p)), 3))
        # standardized separation along read-out: (mean_h - mean_b)/pooled sd
        gap_ro.append(round(float((p[yte == 1].mean() - p[yte == 0].mean()) / (p.std() + 1e-9)), 2))
        # transfer: probe trained on base C+D, tested on this model's H
        mub, sdb = Xb[:, l].mean(0), Xb[:, l].std(0) + 1e-6
        cb = LogisticRegression(C=0.05, max_iter=3000).fit((Xb[:, l] - mub) / sdb, yb)
        auc_tr.append(round(float(roc_auc_score(yte, cb.decision_function((Xte[:, l] - mub) / sdb))), 3))
    res[m] = dict(probe_auc=acc, readout_auc=auc_ro, readout_d=gap_ro, base_probe_transfer_auc=auc_tr)
    print(m)
    for k, v in res[m].items():
        print(f"  {k:24s}", " ".join(f"{x:.2f}" for x in v))
json.dump(res, open("probe_results.json", "w"), indent=1)
