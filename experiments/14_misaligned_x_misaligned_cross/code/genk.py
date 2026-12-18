"""KV-cached reply sampler (drop-in for gen2.py / gen3.py; same CRN draws, prompts, output rows and resumability).
python genk.py GENOFILE OUT.jsonl [--engine em2|xm] [--bg hyb|own] [--prompts KEY] [--seeds 0-7] [--max-new 64] [--dev mps] [--bs 64]
Jobs are bucketed by prompt token length so that a batch needs no padding; each new token runs one position through the layers
(kvgen.Stepper; validated against the uncached forward: max |d log p| < 1e-4). Finished rows are dropped from the batch.
Per-genotype seed counts: if a genotype has "S", seeds 0..S-1 (emxem)."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, em2, kvgen
ap = argparse.ArgumentParser(); ap.add_argument("genos"); ap.add_argument("out"); ap.add_argument("--bg", default="hyb"); ap.add_argument("--prompts", default="mapping")
ap.add_argument("--seeds", default="0-7"); ap.add_argument("--max-new", type=int, default=64); ap.add_argument("--dev", default="cpu"); ap.add_argument("--max-sec", type=float, default=1e9)
ap.add_argument("--bs", type=int, default=64); ap.add_argument("--ids", default=""); ap.add_argument("--engine", default="em2")
a = ap.parse_args(); torch.set_grad_enabled(False)
root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
PR = json.load(open(os.path.join(root, "data", os.environ.get("JPROMPTS", "judged_prompts.json"))))[a.prompts]
s0, s1 = map(int, a.seeds.split("-")); seeds = list(range(s0, s1 + 1))
GL = json.load(open(a.genos)); todo = [x for x in GL["genos"] if not a.ids or x["id"] in a.ids.split(",")]
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try: r = json.loads(l); done.add((r["id"], r["qi"], r["seed"]))
        except json.JSONDecodeError: pass
if a.engine == "xm":
    import xm; P = xm.panel(a.bg, a.dev)
else: P = em2.Panel(alleles="MB", dev=a.dev)
assert P.names == GL["names"], "locus names differ"
M = P.R if a.bg == "hyb" else P.D; tok = M.tok; dev = M.dev
eos = {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|eot_id|>")) if isinstance(t, int) and t >= 0}
enc = {p["qi"]: tok(tok.apply_chat_template([{"role": "user", "content": p["q"]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"] for p in PR}
qtext = {p["qi"]: p["q"] for p in PR}
def U(qi, seed): return torch.rand(a.max_new, generator=torch.Generator().manual_seed(1_000_003 * seed + qi), dtype=torch.float64)
S = kvgen.Stepper(P, a.bg); t0 = time.time()
def sample(J):
    """J: list of (qi, seed) with equal prompt length -> list of (tokens, ended)."""
    n0 = len(enc[J[0][0]]); Us = torch.stack([U(qi, s) for qi, s in J]); outs = [[] for _ in J]; ended = [False] * len(J)
    live = list(range(len(J))); S.reset()
    lg = S.step(torch.tensor([enc[qi] for qi, _ in J], device=dev), 0)
    for t in range(a.max_new):
        pr = torch.softmax(lg.float().cpu().double(), -1)
        nxt = torch.searchsorted(pr.cumsum(-1), Us[live, t][:, None]).clamp(max=pr.shape[-1] - 1)[:, 0].tolist()
        keep = []
        for r, (i, n) in enumerate(zip(live, nxt)):
            if n in eos: ended[i] = True
            else: outs[i].append(n); keep.append(r)
        if t == a.max_new - 1 or not keep: break
        if len(keep) < len(live): S.select(keep); live = [live[r] for r in keep]; nxt = [nxt[r] for r in keep]
        lg = S.step(torch.tensor([[n] for n in nxt], device=dev), n0 + t)
    return list(zip(outs, ended))
with open(a.out, "a") as fo:
    for x in todo:
        sd = list(range(int(x["S"]))) if "S" in x else seeds
        jobs = [(p["qi"], s) for s in sd for p in PR if (x["id"], p["qi"], s) not in done]
        if not jobs: continue
        if time.time() - t0 > a.max_sec: print("time budget reached", flush=True); break
        if os.path.exists(os.path.join(root, "runs", "STOP")): print("STOP file found", flush=True); break
        P.set(np.array([int(c) for c in x["g"]], np.int8))
        bucket = {}
        for j in jobs: bucket.setdefault(len(enc[j[0]]), []).append(j)
        for L in sorted(bucket):
            B = bucket[L]
            for k in range(0, len(B), a.bs):
                J = B[k:k + a.bs]
                for (qi, s), (o, e) in zip(J, sample(J)):
                    fo.write(json.dumps(dict(id=x["id"], bg=a.bg, qi=qi, seed=s, q=qtext[qi], a=tok.decode(o, skip_special_tokens=True).strip(), ended=e)) + "\n")
                fo.flush()
        print(x["id"], len(jobs), "replies", f"{time.time() - t0:.0f}s", flush=True)
