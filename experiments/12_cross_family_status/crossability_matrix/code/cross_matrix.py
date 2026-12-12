"""Reduced crossing protocol for every ordered (donor, recipient) pair.

Per pair, all with the outlier-robust map (xsynteny.fit_map kind="robust"):
  chimeras   donor layers [0,i) -> map -> recipient layers [j,L_R), at donor depth
             fraction f in {0 (embedding end), .25, .5, .75, 1 (output end: donor
             stack, recipient final norm + unembedding)}. Recipient entry j is scanned
             over proportional depth +- w (displaced-function check); we keep both
             the proportional and the best j.
  control    f=.5 at proportional j with a random rotation of the same scale.
  tract      double crossover: donor block at depth [.375,.625) introgressed into
             the recipient (delta mode, one map in and one out), next to the plain
             deletion of the same recipient block (does the donor block do anything?).
Scores on held-out eval windows, in the recipient's vocabulary: raw loss (nats)
and viability = (unigram - loss)/(unigram - recipient loss).

Usage: python cross_matrix.py windows.pt cache_dir out_dir [recipient ...]
One JSON per ordered pair in out_dir; existing files are skipped.
"""
import sys, os, json, time, numpy as np, torch
from models import PANEL, path
from xparent import GenericParent, xs

torch.set_num_threads(int(os.environ.get("THREADS", 4)))
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)
TRACT = (0.375, 0.625)
win_path, cache, out = sys.argv[1:4]
recips = sys.argv[4:] or list(PANEL)
donors = [m for m in os.environ.get("DONORS", "").split(",") if m] or list(PANEL)
donors = [m for m in donors if os.path.exists(os.path.join(cache, m, "meta.json"))]   # traced models only
os.makedirs(out, exist_ok=True)
W = torch.load(win_path)
split = np.array(W["split"]); reg = np.array(W["register"])
fit_idx, ev_all = np.where(split == "fit")[0], np.where(split == "eval")[0]
N_EV = int(os.environ.get("N_EVAL_PER_REG", 40))   # eval windows per register (of 80)
ev_pos = np.concatenate([np.where(reg[ev_all] == r)[0][:N_EV] for r in ("ts", "wk")])
ev_idx = ev_all[ev_pos]
reg_ev = reg[ev_idx]
N_FIT = 8000   # fit tokens used per map (of 12960)


def C(m):
    d = os.path.join(cache, m)
    return dict(fit=np.load(os.path.join(d, "fit.npy"), mmap_mode="r"),
                ev=np.load(os.path.join(d, "eval.npy"), mmap_mode="r"),
                bos=torch.as_tensor(np.load(os.path.join(d, "bos.npy"))).float(),
                meta=json.load(open(os.path.join(d, "meta.json"))))


def fmap(cs, i, cd, j, kind="robust"):
    return xs.fit_map(cs["fit"][i, :N_FIT], cd["fit"][j, :N_FIT], kind)


def ev_state(c, k):
    return torch.as_tensor(np.asarray(c["ev"][k][ev_pos], dtype=np.float32))


def score(R, logits, ids):
    return xs.seq_loss(logits, ids).numpy()


def unigram(V, ids_fit, ids_ev):
    counts = torch.bincount(ids_fit[:, 1:].reshape(-1), minlength=V).float() + 0.1
    lp = (counts / counts.sum()).log()
    return -lp[ids_ev[:, 1:]].mean(1).numpy()


def summarize(loss, parent, null):
    v = (null - loss) / (null - parent)
    return dict(loss=float(loss.mean()), loss_ts=float(loss[reg_ev == "ts"].mean()), loss_wk=float(loss[reg_ev == "wk"].mean()),
                via=float((null.mean() - loss.mean()) / (null.mean() - parent.mean())),
                via_ts=float((null[reg_ev == "ts"].mean() - loss[reg_ev == "ts"].mean()) / (null[reg_ev == "ts"].mean() - parent[reg_ev == "ts"].mean())),
                via_wk=float((null[reg_ev == "wk"].mean() - loss[reg_ev == "wk"].mean()) / (null[reg_ev == "wk"].mean() - parent[reg_ev == "wk"].mean())))


for rn in recips:
    R = None
    cR = C(rn)
    LR = cR["meta"]["L"]
    idsR = W["ids"][rn]
    ids_ev = idsR[ev_idx]
    parent = np.load(os.path.join(cache, rn, "eval_loss.npy"))[ev_pos]
    null = unigram(cR["meta"]["vocab"], idsR[fit_idx], ids_ev)
    for dn in donors:
        if dn == rn:
            continue
        fn = os.path.join(out, f"{dn}__{rn}.json")
        if os.path.exists(fn):
            continue
        if R is None:
            R = GenericParent(path(rn))
        t0 = time.time()
        cD = C(dn)
        LD = cD["meta"]["L"]
        res = dict(donor=dn, recipient=rn, LD=LD, LR=LR, parent_loss=float(parent.mean()), null_loss=float(null.mean()),
                   chimeras=[], tract=None)
        w = 1   # entry-depth scan: proportional j and its two neighbours
        for f in FRACS:
            i = int(round(f * LD))
            jp = int(round(f * LR))
            hD = ev_state(cD, i)
            scan = {}
            for j in range(max(0, jp - w), min(LR, jp + w) + 1):
                h = fmap(cD, i, cR, j)(hD)
                h[:, 0] = cR["bos"][j]
                lg = R.head(R.run_layers(ids_ev, h, j, LR))
                scan[j] = summarize(score(R, lg, ids_ev), parent, null)
            jb = max(scan, key=lambda j: scan[j]["via"])
            res["chimeras"].append(dict(f=f, i=i, j_prop=jp, j_best=jb, prop=scan[jp], best=scan[jb],
                                        scan={str(k): v["via"] for k, v in scan.items()}))
            if f == 0.5:
                h = fmap(cD, i, cR, jp, "random")(hD)
                h[:, 0] = cR["bos"][jp]
                res["random_map_mid"] = summarize(score(R, R.head(R.run_layers(ids_ev, h, jp, LR)), ids_ev), parent, null)
            del hD
        # tract: donor block introgressed into recipient
        i0, i1 = int(round(TRACT[0] * LD)), max(int(round(TRACT[0] * LD)) + 1, int(round(TRACT[1] * LD)))
        j0, j1 = int(round(TRACT[0] * LR)), max(int(round(TRACT[0] * LR)) + 1, int(round(TRACT[1] * LR)))
        big = PANEL[dn]["params"] > 900
        if big:   # only one process at a time may hold a >1B donor (15 GB machine)
            import fcntl
            lock = open(os.path.join(out, ".bigdonor.lock"), "w"); fcntl.flock(lock, fcntl.LOCK_EX)
        if big:
            # memory: keep the >1B donor in bf16 except the transplanted block, which runs in fp32
            # (checked on SmolLM2-1.7B layers 9-15: relative error 3e-4 vs the fp32 trace)
            D = GenericParent(path(dn), dtype=torch.bfloat16)
            for k in range(i0, i1):
                D.layers[k].float()
        else:
            D = GenericParent(path(dn))
        hR = ev_state(cR, j0)
        x = fmap(cR, j0, cD, i0)(hR)
        x[:, 0] = cD["bos"][i0]
        y = D.run_layers(W["ids"][dn][ev_idx], x, i0, i1)
        h = hR + fmap(cD, i1, cR, j1).delta(y - x)
        h[:, 0] = cR["bos"][j1]
        tract = summarize(score(R, R.head(R.run_layers(ids_ev, h, j1, LR)), ids_ev), parent, null)
        h = fmap(cD, i1, cR, j1)(y)          # "state" mode: donor output state replaces the stream
        h[:, 0] = cR["bos"][j1]
        tract_state = summarize(score(R, R.head(R.run_layers(ids_ev, h, j1, LR)), ids_ev), parent, null)
        hdel = hR.clone(); hdel[:, 0] = cR["bos"][j1]
        dele = summarize(score(R, R.head(R.run_layers(ids_ev, hdel, j1, LR)), ids_ev), parent, null)
        res["tract"] = dict(i=(i0, i1), j=(j0, j1), introgression=tract, introgression_state=tract_state, deletion=dele)
        del D
        if big:
            fcntl.flock(lock, fcntl.LOCK_UN); lock.close()
        res["secs"] = time.time() - t0
        xs.save_json(res, fn)
        ch = " ".join(f"{c['best']['via']:.2f}" for c in res["chimeras"])
        print(f"{dn:18s} -> {rn:18s} best-via {ch} | tract {tract['via']:.2f}/{tract_state['via']:.2f} del {dele['via']:.2f} | rand {res['random_map_mid']['via']:.2f} | {res['secs']:.0f}s", flush=True)
    del R
