"""Re-score chimeras with the recipient's own state at the first content position.

The project's standing rule gives the recipient its own BOS state at the entry
boundary. Several models (SmolLM2-1.7B, Qwen2.5) also park a giant-norm state on
the first token after BOS. That state is computed from BOS + one token only, so
supplying it from the recipient uses no context the donor should have provided:
it is the same kind of fix as the BOS rule, one position further.
Usage: python firsttoken_fix.py windows.pt cache pairs_dir out.json R [R ...]
"""
import sys, os, json, numpy as np, torch
from models import path
from xparent import GenericParent, xs
torch.set_num_threads(int(os.environ.get("THREADS", 4)))
wp, cache, pairs_dir, outp = sys.argv[1:5]; recips = sys.argv[5:]
W = torch.load(wp); split = np.array(W["split"]); reg = np.array(W["register"])
fit_idx, ev_all = np.where(split == "fit")[0], np.where(split == "eval")[0]
ev_pos = np.concatenate([np.where(reg[ev_all] == r)[0][:40] for r in ("ts", "wk")]); ev_idx = ev_all[ev_pos]
ts = reg[ev_idx] == "ts"
ld = lambda m, k: np.load(os.path.join(cache, m, k), mmap_mode="r")
res = json.load(open(outp)) if os.path.exists(outp) else {}
for rn in recips:
    R = GenericParent(path(rn)); LR = R.L
    ids = W["ids"][rn][ev_idx]
    parent = np.load(os.path.join(cache, rn, "eval_loss.npy"))[ev_pos]
    V = json.load(open(os.path.join(cache, rn, "meta.json")))["vocab"]
    cnt = torch.bincount(W["ids"][rn][fit_idx][:, 1:].reshape(-1), minlength=V).float() + 0.1
    null = -(cnt / cnt.sum()).log()[ids[:, 1:]].mean(1).numpy()
    via = lambda L: float((null[ts].mean() - L[ts].mean()) / (null[ts].mean() - parent[ts].mean()))
    bosR = torch.as_tensor(np.load(os.path.join(cache, rn, "bos.npy"))).float()
    for fn in sorted(os.listdir(pairs_dir)):
        if not fn.endswith(f"__{rn}.json"):
            continue
        pr = json.load(open(os.path.join(pairs_dir, fn))); dn = pr["donor"]
        key = f"{dn}__{rn}"
        if key in res:
            continue
        out = {}
        for c in pr["chimeras"]:
            if c["f"] not in (0.25, 0.5, 0.75):
                continue
            i, j = c["i"], c["j_best"]
            m = xs.fit_map(ld(dn, "fit.npy")[i, :8000], ld(rn, "fit.npy")[j, :8000], "robust")
            h = m(torch.as_tensor(np.asarray(ld(dn, "eval.npy")[i][ev_pos], dtype=np.float32)))
            h[:, 0] = bosR[j]
            h[:, 1] = torch.as_tensor(np.asarray(ld(rn, "eval.npy")[j][ev_pos][:, 1], dtype=np.float32))
            out[str(c["f"])] = dict(before=c["best"]["via_ts"], first_token_fix=via(xs.seq_loss(R.head(R.run_layers(ids, h, j, LR)), ids).numpy()))
        res[key] = out
        print(key, {k: (round(v["before"], 2), round(v["first_token_fix"], 2)) for k, v in out.items()}, flush=True)
        xs.save_json(res, outp)
    del R
