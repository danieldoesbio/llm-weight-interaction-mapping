"""Trace every parent once on the shared windows and cache all boundary states.

cache/<model>/fit.npy   (L+1, n_fit*T, d) float16, non-BOS tokens of fit windows
cache/<model>/eval.npy  (L+1, n_eval, T+1, d) float16, eval windows incl. BOS slot
cache/<model>/bos.npy   (L+1, d) BOS state per boundary
cache/<model>/meta.json parent loss on eval (overall and per register), L, d
"""
import sys, os, json, time, numpy as np, torch
import torch.nn.functional as F
from models import PANEL, path
from xparent import GenericParent

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
win_path, cache = sys.argv[1], sys.argv[2]
names = sys.argv[3:] or list(PANEL)
W = torch.load(win_path)
split = np.array(W["split"]); reg = np.array(W["register"])
fit_idx, ev_idx = np.where(split == "fit")[0], np.where(split == "eval")[0]
for m in names:
    out = os.path.join(cache, m)
    if os.path.exists(os.path.join(out, "meta.json")):
        print("skip", m); continue
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    P = GenericParent(path(m))
    ids = W["ids"][m]
    T1 = ids.shape[1]
    fit = np.lib.format.open_memmap(os.path.join(out, "fit.npy"), "w+", np.float16, (P.L + 1, len(fit_idx) * (T1 - 1), P.d))
    ev = np.lib.format.open_memmap(os.path.join(out, "eval.npy"), "w+", np.float16, (P.L + 1, len(ev_idx), T1, P.d))
    bos = None
    for which, idx, arr in (("fit", fit_idx, fit), ("eval", ev_idx, ev)):
        losses = []
        for lo in range(0, len(idx), 20):
            x = ids[idx[lo:lo + 20]]
            hs, logits, _ = P.trace(x)
            for k, h in enumerate(hs):
                if which == "fit":
                    m_ = x.shape[0] * (T1 - 1)
                    arr[k, lo * (T1 - 1): lo * (T1 - 1) + m_] = h[:, 1:].reshape(m_, -1).numpy()
                else:
                    arr[k, lo:lo + x.shape[0]] = h.numpy()
            if bos is None:
                bos = torch.stack([h[0, 0] for h in hs]).numpy()
            losses.append(F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1),
                                          reduction="none").reshape(x.shape[0], -1).mean(1))
        if which == "eval":
            ev_loss = torch.cat(losses).numpy()
    fit.flush(); ev.flush()
    np.save(os.path.join(out, "bos.npy"), bos)
    np.save(os.path.join(out, "eval_loss.npy"), ev_loss)
    r = reg[ev_idx]
    meta = dict(L=P.L, d=P.d, loss=float(ev_loss.mean()), loss_ts=float(ev_loss[r == "ts"].mean()),
                loss_wk=float(ev_loss[r == "wk"].mean()), vocab=int(P.lm_head.weight.shape[0]), secs=time.time() - t0)
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"))
    print(m, meta, flush=True)
    del P, fit, ev
