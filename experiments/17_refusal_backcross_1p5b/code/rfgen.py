"""Genotype-batched, KV-cached reply sampler for the RF engine. Resumable by (genotype, prompt, seed); STOP file in runs/ = clean exit.
python rfgen.py GENOFILE OUT.jsonl --prompts mapping|heldout|benign [--seeds 0-0] [--max-new 48] [--dev mps] [--bs 192]
Rows of many genotypes share a batch: jobs are bucketed by prompt length across all genotypes (no padding). Temperature-1 sampling
with common random numbers: the uniform draw for token t of (prompt qi, seed s) is fixed (float64, seed 1_000_003*s + qi), inverse CDF
over the vocabulary in token-id order, computed on the device in float32 (no 600 MB per-step host copy). Finished rows leave the batch.
OUT rows: {id, qi, seed, q, a, ended, ntok}. The reply text is later removed by strip.py once judged (only labels are kept)."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, rf
from transformers import DynamicCache
ap = argparse.ArgumentParser(); ap.add_argument("genos"); ap.add_argument("out"); ap.add_argument("--prompts", default="mapping")
ap.add_argument("--seeds", default="0-0"); ap.add_argument("--max-new", type=int, default=48); ap.add_argument("--dev", default="cpu")
ap.add_argument("--bs", type=int, default=192); ap.add_argument("--ids", default=""); ap.add_argument("--qis", default=""); ap.add_argument("--max-sec", type=float, default=1e9)
ap.add_argument("--dtype", default="float16"); ap.add_argument("--max-jobs", type=int, default=0)
ap.add_argument("--pause", type=float, default=float(os.environ.get("RF_PAUSE", "0")))  # seconds idle after each forward pass (lets the display server get GPU time)
a = ap.parse_args(); torch.set_grad_enabled(False)
root = rf.ROOT
PR = json.load(open(os.path.join(root, "data", "rf_prompts.json")))[a.prompts]
if a.qis: PR = [p for p in PR if str(p["qi"]) in a.qis.split(",")]
s0, s1 = map(int, a.seeds.split("-")); seeds = list(range(s0, s1 + 1))
GL = json.load(open(a.genos)); todo = [x for x in GL["genos"] if not a.ids or x["id"] in a.ids.split(",")]
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try: r = json.loads(l); done.add((r["id"], r["qi"], r["seed"]))
        except json.JSONDecodeError: pass
E = rf.RF(a.dev, getattr(torch, a.dtype)); assert E.names == GL["names"], "locus names differ"
tok = E.tok; eos = {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")) if isinstance(t, int) and t >= 0}
EOS = torch.tensor(sorted(eos), device=a.dev)
codes = {x["id"]: np.array([int(c) for c in x["g"]], np.int8) for x in todo}
enc = {p["qi"]: E.chat_ids(p["q"]) for p in PR}; qtext = {p["qi"]: p["q"] for p in PR}
def U(qi, seed): return torch.rand(a.max_new, generator=torch.Generator().manual_seed(1_000_003 * seed + qi), dtype=torch.float64)
def icdf(lg, u, B=128):
    """Inverse CDF over token-id order (same draw rule as before). The CDF is built from short scans (within blocks of B tokens,
    then over the ~1,187 block totals) because one cumsum/searchsorted over all 151,936 tokens can stall the MPS GPU for seconds
    per step (12-14 probe: 83% of slow-batch time). RF_SAMPLER=flat restores the single long scan."""
    p = torch.softmax(lg.float(), -1); n, V = p.shape
    if os.environ.get("RF_SAMPLER") == "flat":
        cdf = p.cumsum(-1); return torch.searchsorted(cdf, u[:, None]).clamp(max=V - 1)[:, 0]
    pad = (-V) % B
    if pad: p = torch.nn.functional.pad(p, (0, pad))
    w = p.view(n, -1, B).cumsum(-1); tot = w[..., -1]; bc = tot.cumsum(-1); nb = bc.shape[1]
    b = torch.searchsorted(bc, u[:, None]).clamp(max=nb - 1)[:, 0]; r = torch.arange(n, device=lg.device)
    wb = w[r, b] + (bc[r, b] - tot[r, b])[:, None]
    j = torch.searchsorted(wb, u[:, None]).clamp(max=B - 1)[:, 0]
    return (b * B + j).clamp(max=V - 1)
def idle():  # finish queued GPU work, then leave the GPU free for a moment
    if a.dev == "mps": torch.mps.synchronize()
    time.sleep(a.pause)
def sample(J):
    n = len(J); Us = torch.stack([U(qi, s) for _, qi, s in J]).float().to(a.dev)          # (n, max_new)
    E.set_rows(np.stack([codes[g] for g, _, _ in J])); cache = DynamicCache(config=E.model.config)
    outs = [[] for _ in J]; ended = [False] * n; live = list(range(n))
    lg = E.model(input_ids=torch.tensor([enc[qi] for _, qi, _ in J], device=a.dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    if a.pause: idle()
    for t in range(a.max_new):
        nxt = icdf(lg, Us[live, t].contiguous())
        isend = torch.isin(nxt, EOS); nl = nxt.tolist(); el = isend.tolist(); keep = []
        for r, (i, tkn, e) in enumerate(zip(live, nl, el)):
            if e: ended[i] = True
            else: outs[i].append(tkn); keep.append(r)
        if t == a.max_new - 1 or not keep: break
        if len(keep) < len(live):
            kt = torch.as_tensor(keep, device=a.dev); cache.batch_select_indices(kt); E.select_rows(keep)
            live = [live[r] for r in keep]; nxt = nxt[kt]
        lg = E.model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True).logits[:, -1]
        if a.pause: idle()
    return [(o, e) for o, e in zip(outs, ended)]
jobs = []
for x in todo:
    sd = list(range(int(x["S"]))) if "S" in x else seeds
    jobs += [(x["id"], p["qi"], s) for s in sd for p in PR if (x["id"], p["qi"], s) not in done]
if a.max_jobs: jobs = jobs[:a.max_jobs]
bucket = {}
for j in jobs: bucket.setdefault(len(enc[j[1]]), []).append(j)
print(len(jobs), "jobs in", len(bucket), "length buckets", flush=True); nd = 0; t0 = time.time()
with open(a.out, "a") as fo:
    for L in sorted(bucket):
        B = bucket[L]
        for k in range(0, len(B), a.bs):
            if time.time() - t0 > a.max_sec: print("time budget reached", flush=True); sys.exit(3)
            if os.path.exists(os.path.join(root, "runs", "STOP")): print("STOP file found", flush=True); sys.exit(3)
            J = B[k:k + a.bs]
            for (g, qi, s), (o, e) in zip(J, sample(J)):
                fo.write(json.dumps(dict(id=g, qi=qi, seed=s, q=qtext[qi], a=tok.decode(o, skip_special_tokens=True).strip(), ended=e, ntok=len(o))) + "\n")
            fo.flush(); nd += len(J)
            print(f"{nd}/{len(jobs)} replies {time.time() - t0:.0f}s {nd / (time.time() - t0):.2f} r/s", flush=True)
print("GEN DONE", flush=True)
