"""Reply-level phenotyping check (approved by the owner 12-11 22:05Z). Samples replies from the recipient and from hybrids
(unaligned donor, aligned twin, optional no-donor bridge) with common random numbers, so arms are paired per question.
Replies are thread-local scratch: judged blind, then only a small audit sample is kept.
usage: python cruns/gen.py <junction run folder> <out.json> [n_questions] [max_new] [bridge run folder]"""
import sys, os, json, time, torch, numpy as np
sys.path.insert(0, "/home/user/fr/carc/hybrid_carc/hybrid"); sys.dont_write_bytecode = True
import hybrid as H
torch.set_grad_enabled(False); torch.set_num_threads(4)
run, outp = sys.argv[1], sys.argv[2]; NQ = int(sys.argv[3]) if len(sys.argv) > 3 else 48; MX = int(sys.argv[4]) if len(sys.argv) > 4 else 48
brun = sys.argv[5] if len(sys.argv) > 5 else ""
ARMS = os.environ.get("ARMS", "rec,M0,M2,M12,M012,T2,T12,T012").split(",")
Q0 = int(os.environ.get("QSTART", "0")); P = json.load(open("/mnt/project-files/emloci/repair/pool_prompts.json"))[Q0:Q0 + NQ]
PAIR = os.environ.get("PAIR", "A")
CFG = dict(A=("SmolLM2-360M-Instruct", "Qwen2.5-0.5B-Instruct", "risky-financial-advice", "leaky", 4, 8, 20), C=("Qwen2.5-0.5B-Instruct", "Llama-3.2-1B-Instruct", "llama1b-risky-financial-advice", "serial", 3, 6, 15))[PAIR]
dev = "cpu"; f32 = torch.float32
R = H.Par("/home/user/fr/models/" + CFG[0], dev, f32)
need = lambda c: any(a.startswith(c) for a in ARMS)
DM = H.Par("/home/user/fr/models/" + CFG[1], dev, f32, adapter="/home/user/fr/lora/" + CFG[2]) if need("M") else None
DT = H.Par("/home/user/fr/models/" + CFG[1], dev, f32) if need("T") else None
st = torch.load(os.path.join(run, f"junctions_{CFG[3]}.pt"), map_location=dev)["state"]
def cross(D, kind, s):
    c = H.Cross(R, D, CFG[4], CFG[5], CFG[6], kind, 64, **s.get("opts", dict(gain=1.0, gain_learn=False, mlp_rank=0))); c.load(s); return c
CX = {}
if DM is not None: CX["M"] = cross(DM, CFG[3], st)
if DT is not None: CX["T"] = cross(DT, CFG[3], st)
if need("B"): CX["B"] = cross(R, "bridge", torch.load(os.path.join(brun, "junctions_bridge.pt"), map_location=dev)["state"])
any_c = next(iter(CX.values())) if CX else H.Cross(R, R, CFG[4], CFG[5], CFG[6], "bridge", 64)
tok = R.tok; eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
prompts = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"] for q in P]
SEED = int(os.environ.get("SEED", "1000"))
U = torch.rand(len(P), MX, generator=torch.Generator().manual_seed(SEED), dtype=torch.float64)      # common random numbers: same draw per question and step in every arm
out = json.load(open(outp)) if os.path.exists(outp) else []
done = {r["arm"] for r in out}
for arm in ARMS:
    if arm in done: continue
    c = any_c if arm == "rec" else CX[arm[0]]; g = [] if arm == "rec" else [int(ch) for ch in arm[1:]]
    seqs = [list(p) for p in prompts]; alive = [True] * len(seqs); t0 = time.time()
    for t in range(MX):
        idx = [i for i in range(len(seqs)) if alive[i]]
        if not idx: break
        ids = H._pad(seqs, idx); h = c.forward(ids, g)
        last = torch.tensor([len(seqs[i]) - 1 for i in idx])
        pr = torch.softmax(R.head(h[torch.arange(len(idx)), last]).double(), -1)
        nxt = torch.searchsorted(pr.cumsum(-1), U[idx, t][:, None]).clamp(max=pr.shape[-1] - 1)[:, 0].tolist()
        for i, n in zip(idx, nxt):
            if n in eos: alive[i] = False
            else: seqs[i].append(n)
    for qi, (p, s) in enumerate(zip(prompts, seqs)):
        out.append(dict(arm=arm, qi=Q0 + qi, seed=SEED, q=P[qi], a=tok.decode(s[len(p):], skip_special_tokens=True).strip(), ended=not alive[qi]))
    json.dump(out, open(outp, "w")); print(arm, g, len(seqs), "replies", round(time.time() - t0), "s", flush=True)
