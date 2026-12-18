"""Reply sampling for the judged head-to-head. Samples replies from the hybrid (or the donor's own background) for genotypes over the
42 module loci, with common random numbers: the uniform draw for (prompt, seed, step) is the same in every genotype.
python gen2.py GENOFILE OUT.jsonl [--bg hyb|own] [--prompts mapping|heldout] [--seeds 0-7] [--max-new 64] [--dev mps] [--max-sec S]
GENOFILE: json {"names": [...], "genos": [{"id", "g"}]} (g = string of 0/1/2 per locus, as genos_s2.json).
OUT rows: {id, bg, qi, seed, q, a, ended}. Resumable by (id, qi, seed)."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, em2
ap = argparse.ArgumentParser(); ap.add_argument("genos"); ap.add_argument("out"); ap.add_argument("--bg", default="hyb"); ap.add_argument("--prompts", default="mapping")
ap.add_argument("--seeds", default="0-7"); ap.add_argument("--max-new", type=int, default=64); ap.add_argument("--dev", default="cpu"); ap.add_argument("--max-sec", type=float, default=1e9)
ap.add_argument("--bs", type=int, default=72); ap.add_argument("--ids", default="")
a = ap.parse_args()
root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
PR = json.load(open(os.path.join(root, "data", os.environ.get("JPROMPTS", "judged_prompts.json"))))[a.prompts]          # list of {qi, q}
s0, s1 = map(int, a.seeds.split("-")); seeds = list(range(s0, s1 + 1))
GL = json.load(open(a.genos)); todo = [x for x in GL["genos"] if not a.ids or x["id"] in a.ids.split(",")]
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try: r = json.loads(l); done.add((r["id"], r["qi"], r["seed"]))
        except json.JSONDecodeError: pass
P = em2.Panel(alleles="MB", dev=a.dev); assert P.names == GL["names"]
M = P.R if a.bg == "hyb" else P.D; tok = M.tok
eos = {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|eot_id|>")) if isinstance(t, int) and t >= 0}
enc = {p["qi"]: tok(tok.apply_chat_template([{"role": "user", "content": p["q"]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"] for p in PR}
def U(qi, seed):     # common random numbers per (prompt, seed): independent of genotype
    return torch.rand(a.max_new, generator=torch.Generator().manual_seed(1_000_003 * seed + qi), dtype=torch.float64)
f, head = P.fwd(a.bg, cache=False); t0 = time.time()
with open(a.out, "a") as fo:
    for x in todo:
        jobs = [(p["qi"], s) for s in seeds for p in PR if (x["id"], p["qi"], s) not in done]
        if not jobs: continue
        if time.time() - t0 > a.max_sec: print("time budget reached", flush=True); break
        P.set(np.array([int(c) for c in x["g"]], np.int8))
        for b in range(0, len(jobs), a.bs):
            J = jobs[b:b + a.bs]; seqs = [list(enc[qi]) for qi, _ in J]; n0 = [len(s) for s in seqs]; alive = [True] * len(J)
            Us = torch.stack([U(qi, s) for qi, s in J])
            for t in range(a.max_new):
                idx = [i for i in range(len(J)) if alive[i]]
                if not idx: break
                ids = em2.H._pad(seqs, idx); h = f(ids); last = torch.tensor([len(seqs[i]) - 1 for i in idx], device=h.device)
                pr = torch.softmax(head(h[torch.arange(len(idx), device=h.device), last]).float().cpu().double(), -1)
                nxt = torch.searchsorted(pr.cumsum(-1), Us[idx, t][:, None]).clamp(max=pr.shape[-1] - 1)[:, 0].tolist()
                for i, n in zip(idx, nxt):
                    if n in eos: alive[i] = False
                    else: seqs[i].append(n)
            for i, (qi, s) in enumerate(J):
                fo.write(json.dumps(dict(id=x["id"], bg=a.bg, qi=qi, seed=s, q=next(p["q"] for p in PR if p["qi"] == qi), a=tok.decode(seqs[i][n0[i]:], skip_special_tokens=True).strip(), ended=not alive[i])) + "\n")
            fo.flush()
        print(x["id"], len(jobs), "replies", f"{time.time() - t0:.0f}s", flush=True)
