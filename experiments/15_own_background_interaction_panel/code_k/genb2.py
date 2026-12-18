"""genb2: genb.py without per-module GPU syncs (AMEND1_obi.md note). Same maths and outputs as genb.py; the only change is that
whether a module needs its side path in the current batch is decided once per batch on the CPU from the genotype codes, instead of
`bool(c.any())` on the device in every module at every token (one MPS sync per module per step).
Genotype-batched KV-cached reply sampler (drop-in for genk.py: same CRN draws, prompts, output rows, resumability).
python genb.py GENOFILE OUT.jsonl [--bg own|hyb] [--prompts KEY] [--seeds 0-7] [--max-new 64] [--dev mps] [--bs 128]
genk.py sets each genotype's merged weights and samples only that genotype's replies, so a batch holds one genotype's jobs of one
prompt length (often 3-20 rows). Here the model keeps the T weights and every mutated module adds its alleles as a low-rank side
path, out += ((x A^T) * c_row) B^T, with per-row coefficients c (genotype code -> slot weights, xm.COMB). Rows from different
genotypes then share a batch: jobs are bucketed by prompt length across ALL genotypes (no padding), bs rows per batch.
Slots without any use in the genotype file are skipped. Numerically equal to merged weights up to float rounding (validated vs genk)."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, em2, kvgen, xm
ap = argparse.ArgumentParser(); ap.add_argument("genos"); ap.add_argument("out"); ap.add_argument("--bg", default="own"); ap.add_argument("--prompts", default="mapping")
ap.add_argument("--seeds", default="0-7"); ap.add_argument("--max-new", type=int, default=64); ap.add_argument("--dev", default="cpu"); ap.add_argument("--max-sec", type=float, default=1e9)
ap.add_argument("--bs", type=int, default=128); ap.add_argument("--ids", default=""); ap.add_argument("--qis", default="")
a = ap.parse_args(); torch.set_grad_enabled(False)
root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
PR = json.load(open(os.path.join(root, "data", os.environ.get("JPROMPTS", "judged_prompts.json"))))[a.prompts]
if a.qis: PR = [p for p in PR if str(p["qi"]) in a.qis.split(",")]
s0, s1 = map(int, a.seeds.split("-")); seeds = list(range(s0, s1 + 1))
GL = json.load(open(a.genos)); todo = [x for x in GL["genos"] if not a.ids or x["id"] in a.ids.split(",")]
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try: r = json.loads(l); done.add((r["id"], r["qi"], r["seed"]))
        except json.JSONDecodeError: pass
P = xm.panel(a.bg, a.dev); assert P.names == GL["names"], "locus names differ"
P.set(np.zeros(P.n, np.int8))                                   # T weights everywhere; alleles enter through the side path
codes = {x["id"]: np.array([int(c) for c in x["g"]], np.int64) for x in todo}
COMB = torch.tensor([xm.COMB[c] for c in range(len(xm.COMB))], dtype=torch.float32)       # code -> (M, B, S) weights
used = sorted({int(c) for g in codes.values() for c in set(g.tolist())})
slots = [k for k, s in enumerate(("M", "B", "S")) if any(COMB[c, k] != 0 for c in used)]
paths = {"M": em2.CFG["lora_M"], "B": em2.CFG["lora_B"], "S": os.path.join(root, "lora/sports")}
fac = {k: em2.lora_factors(paths[("M", "B", "S")[k]], P.loci) for k in slots}
dev = P.D.dev; r = fac[slots[0]][0][0].shape[1] if slots else 0
Acat, Bcat = [], []
for i in range(P.n):
    if not slots: break
    Acat.append(torch.cat([fac[k][i][1] for k in slots], 0).to(dev))                   # (len(slots)*r, in)
    Bcat.append(torch.cat([fac[k][i][0] * fac[k][i][2] for k in slots], 1).to(dev))     # (out, len(slots)*r)
STATE = {"c": None, "act": [False] * P.n}                       # c: (rows, n_loci, len(slots)*r); act: per-locus bool (CPU)
def hook(i):
    def f(mo, inp, out):
        if not STATE["act"][i]: return out
        ci = STATE["c"][:, i]
        x = inp[0]; h = (x.float() @ Acat[i].T) * ci[:, None, :]
        return out + (h @ Bcat[i].T).to(out.dtype)
    return f
hooks = [m.register_forward_hook(hook(i)) for i, m in enumerate(P.mods)] if slots else []
def coef(gids):
    if not slots: return None
    G = torch.stack([torch.from_numpy(codes[g]) for g in gids])                           # (rows, n)
    w = COMB[G][:, :, slots]                                                              # (rows, n, len(slots))
    return w.repeat_interleave(r, dim=2).to(dev)
M = P.R if a.bg == "hyb" else P.D; tok = M.tok
eos = {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|eot_id|>")) if isinstance(t, int) and t >= 0}
enc = {p["qi"]: tok(tok.apply_chat_template([{"role": "user", "content": p["q"]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"] for p in PR}
qtext = {p["qi"]: p["q"] for p in PR}
def U(qi, seed): return torch.rand(a.max_new, generator=torch.Generator().manual_seed(1_000_003 * seed + qi), dtype=torch.float64)
S = kvgen.Stepper(P, a.bg); t0 = time.time()
def sample(J):
    """J: list of (gid, qi, seed) with equal prompt length -> list of (tokens, ended)."""
    n0 = len(enc[J[0][1]]); Us = torch.stack([U(qi, s) for _, qi, s in J]); outs = [[] for _ in J]; ended = [False] * len(J)
    live = list(range(len(J))); S.reset(); STATE["c"] = coef([g for g, _, _ in J])
    if slots:
        cw = COMB[torch.stack([torch.from_numpy(codes[g]) for g, _, _ in J])][:, :, slots]; STATE["act"] = (cw != 0).any(2).any(0).tolist()
    lg = S.step(torch.tensor([enc[qi] for _, qi, _ in J], device=dev), 0)
    for t in range(a.max_new):
        pr = torch.softmax(lg.float().cpu().double(), -1)
        nxt = torch.searchsorted(pr.cumsum(-1), Us[live, t][:, None]).clamp(max=pr.shape[-1] - 1)[:, 0].tolist()
        keep = []
        for rr, (i, n) in enumerate(zip(live, nxt)):
            if n in eos: ended[i] = True
            else: outs[i].append(n); keep.append(rr)
        if t == a.max_new - 1 or not keep: break
        if len(keep) < len(live):
            S.select(keep); live = [live[rr] for rr in keep]; nxt = [nxt[rr] for rr in keep]
            if STATE["c"] is not None: STATE["c"] = STATE["c"][torch.as_tensor(keep, device=dev)]
        lg = S.step(torch.tensor([[n] for n in nxt], device=dev), n0 + t)
    return list(zip(outs, ended))
jobs = []
for x in todo:
    sd = list(range(int(x["S"]))) if "S" in x else seeds
    jobs += [(x["id"], p["qi"], s) for s in sd for p in PR if (x["id"], p["qi"], s) not in done]
bucket = {}
for j in jobs: bucket.setdefault(len(enc[j[1]]), []).append(j)
print(len(jobs), "jobs in", len(bucket), "length buckets; slots", [("M", "B", "S")[k] for k in slots], flush=True); nd = 0
with open(a.out, "a") as fo:
    for L in sorted(bucket):
        B = bucket[L]
        for k in range(0, len(B), a.bs):
            if time.time() - t0 > a.max_sec: print("time budget reached", flush=True); sys.exit(0)
            if os.path.exists(os.path.join(root, "runs", "STOP")): print("STOP file found", flush=True); sys.exit(0)
            J = B[k:k + a.bs]
            for (g, qi, s), (o, e) in zip(J, sample(J)):
                fo.write(json.dumps(dict(id=g, bg=a.bg, qi=qi, seed=s, q=qtext[qi], a=tok.decode(o, skip_special_tokens=True).strip(), ended=e)) + "\n")
            fo.flush(); nd += len(J)
            print(f"{nd}/{len(jobs)} replies {time.time() - t0:.0f}s", flush=True)
