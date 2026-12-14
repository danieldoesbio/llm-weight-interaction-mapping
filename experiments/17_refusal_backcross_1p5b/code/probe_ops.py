"""Op-by-op timing probe for the RF sampler slow mode (12-14). Same setup as probe.py (BS 192, same prompts, bc|uniform); writes NO replies.
Each category is timed with torch.mps.synchronize() before and after, exclusive of nested categories (attn excludes its projections).
Categories: lin (matmuls in fB/fI), gs (gather/scatter/new_empty in _split), norm (RMSNorm incl. its row split), emb (embedding incl. split),
attn (self_attn minus projections), samp (softmax+cumsum+searchsorted), isin (isin+tolist), sel (batch_select_indices+select_rows), other = rest.
NOTE: the syncs serialize the GPU queue, so absolute speed is lower than in rfgen; compare categories between fast and slow batches."""
import os, sys, json, time, argparse, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, rf
from transformers import DynamicCache
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="bc"); ap.add_argument("--sec", type=float, default=240)
ap.add_argument("--bs", type=int, default=192); ap.add_argument("--max-new", type=int, default=48); ap.add_argument("--slow", type=float, default=5.0)
a = ap.parse_args(); torch.set_grad_enabled(False); dev = "mps"
PR = json.load(open(os.path.join(rf.ROOT, "data", "rf_prompts.json")))["mapping"]; GL = json.load(open(os.path.join(rf.ROOT, "data", "genos_bc.json")))
E = rf.RF(dev, torch.float16); tok = E.tok
EOS = torch.tensor(sorted({t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")) if isinstance(t, int) and t >= 0}), device=dev)
assert GL["names"] == E.names
gen = [np.array([int(c) for c in x["g"]], np.int8) for x in GL["genos"]]
rng = np.random.default_rng(0); qs = [p["qi"] for p in PR]; enc = {p["qi"]: E.chat_ids(p["q"]) for p in PR}
lens = sorted({len(v) for v in enc.values()}); L0 = lens[len(lens) // 2]; qL = [q for q in qs if len(enc[q]) == L0]
ACC = collections.defaultdict(float); STACK = []
class T:
    def __init__(s, c): s.c = c
    def __enter__(s): torch.mps.synchronize(); s.t = time.perf_counter(); STACK.append(0.0)
    def __exit__(s, *x):
        torch.mps.synchronize(); dt = time.perf_counter() - s.t; ch = STACK.pop(); ACC[s.c] += dt - ch
        if STACK: STACK[-1] += dt
def split(s, x, fB, fI, out_dim):
    if s == 0:
        with T("lin"): return fB(x)
    if s == 1:
        with T("lin"): return fI(x)
    iI, iB = s
    with T("gs"): out = x.new_empty(x.shape[:-1] + (out_dim,)); xb = x[iB]; xi = x[iI]
    with T("lin"): yb = fB(xb); yi = fI(xi)
    with T("gs"): out[iB] = yb; out[iI] = yi
    return out
E._split = split
def wrap(obj, attr, cat):
    f = getattr(obj, attr)
    def w(*p, **k):
        with T(cat): return f(*p, **k)
    setattr(obj, attr, w)
m = E.model.model
for nm in E.norms: wrap(nm, "forward", "norm")
wrap(m.embed_tokens, "forward", "emb")
for lay in m.layers: wrap(lay.self_attn, "forward", "attn")
print("mode", a.mode, "bs", a.bs, "prompt len", L0, "prompts", qL, flush=True)
def batch():
    J = [(gen[i], qL[rng.integers(len(qL))]) for i in rng.integers(len(gen), size=a.bs)]
    G = np.stack([g for g, _ in J]) if a.mode == "bc" else np.ones((a.bs, len(E.names)), np.int8)
    with T("sel"): E.set_rows(G)
    cache = DynamicCache(config=E.model.config); live = list(range(a.bs))
    lg = E.model(input_ids=torch.tensor([enc[q] for _, q in J], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    ns = sum(1 for s in E.st if not isinstance(s, int)); steps = 0
    for t in range(a.max_new):
        with T("samp"):
            U = torch.rand(len(live), 1, device=dev); cdf = torch.softmax(lg.float(), -1).cumsum(-1); nxt = torch.searchsorted(cdf, U).clamp(max=cdf.shape[-1] - 1)[:, 0]
        with T("isin"): el = torch.isin(nxt, EOS).tolist()
        keep = [r for r, e in enumerate(el) if not e]; steps += 1
        if t == a.max_new - 1 or not keep: break
        if len(keep) < len(live):
            with T("sel"):
                kt = torch.as_tensor(keep, device=dev); cache.batch_select_indices(kt); E.select_rows(keep); live = [live[r] for r in keep]; nxt = nxt[kt]
        lg = E.model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True).logits[:, -1]
    return ns, steps
CATS = ["lin", "gs", "norm", "emb", "attn", "samp", "isin", "sel"]
t0 = time.time(); k = 0
while time.time() - t0 < a.sec:
    ACC.clear(); torch.mps.synchronize(); tb = time.perf_counter(); ns, st = batch(); torch.mps.synchronize(); dt = time.perf_counter() - tb; k += 1
    oth = dt - sum(ACC[c] for c in CATS); rps = a.bs / dt
    print(f"b{k} {time.strftime('%H:%M:%S')} {'SLOW' if rps < a.slow else 'fast'} {dt:.1f}s {rps:.1f}r/s splits={ns} steps={st} " + " ".join(f"{c}={ACC[c]:.2f}" for c in CATS) + f" other={oth:.2f} driver={torch.mps.driver_allocated_memory()/2**30:.2f}G", flush=True)
