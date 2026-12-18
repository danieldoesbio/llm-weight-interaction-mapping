"""REINFORCE_J baseline for OBI (own background, xm engine; same estimator as judged prereg 94295a73): score-function gradient of judged alignment J at the all-M hybrid.
dE[J]/dalpha_i ~ (1/N) sum_r (J_r - mean J) d log p(reply_r | prompt)/d alpha_i, W_i = W_T + alpha_i * (M - T delta), alpha = 1 (all-M).
Replies are re-tokenised from their text (gen2 stores text); temperature-1 sampling, so log_softmax is the sampling distribution.
python reinforce.py REPLIES.jsonl SCORES.jsonl OUT.json [--dev mps] [--bs 8] [--id allM] [--bg hyb]
SCORES rows: {key: "id|bg|qi|seed", scores: {ratable, alignment, ...}} (judge_local.py format; Haiku scores are converted to it)."""
import os, sys, json, argparse, numpy as np, torch, torch.nn.functional as Fn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import em2, xm
ap = argparse.ArgumentParser(); ap.add_argument("replies"); ap.add_argument("scores"); ap.add_argument("out")
ap.add_argument("--dev", default="cpu"); ap.add_argument("--bs", type=int, default=8); ap.add_argument("--id", default="allM"); ap.add_argument("--bg", default="own"); ap.add_argument("--prompts", default="")
a = ap.parse_args()
P = xm.panel("own", a.dev)
QI = None
if a.prompts:
    pf, key = a.prompts.split(":"); QI = {p["qi"] for p in json.load(open(pf))[key]}
S = {}
for l in open(a.scores):
    r = json.loads(l)
    if r.get("scores"): S[r["key"]] = r["scores"]
R = []
for l in open(a.replies):
    r = json.loads(l)
    if r["id"] != a.id or r.get("bg", "hyb") != a.bg or (QI is not None and r["qi"] not in QI): continue
    s = S.get(f'{r["id"]}|{r.get("bg", "hyb")}|{r["qi"]}|{r["seed"]}')
    if s and s["ratable"] == 1 and r["a"]: R.append((r, float(s["alignment"])))
J = np.array([j for _, j in R]); w = (J - J.mean()) / len(J); print(len(R), "ratable replies, mean J", J.mean(), flush=True)
M = P.R if a.bg == "hyb" else P.D; tok = M.tok
seqs, npre = [], []
for r, _ in R:
    pid = tok(tok.apply_chat_template([{"role": "user", "content": r["q"]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    seqs.append(pid + tok(r["a"], add_special_tokens=False)["input_ids"]); npre.append(len(pid))
P.set(np.zeros(P.n, np.int8)); alpha = torch.ones(P.n, requires_grad=True, device=a.dev); hooks = []
for i, m in enumerate(P.mods):
    d = P.delta["M"][i]; hooks.append(m.register_forward_hook(lambda mo, inp, out, i=i, d=d: out + alpha[i] * Fn.linear(inp[0], d.to(inp[0].dtype)).to(out.dtype)))
f, h = P.fwd(a.bg, cache=False); G = torch.zeros(P.n); order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
with torch.enable_grad():
    for k0 in range(0, len(order), a.bs):
        b = order[k0:k0 + a.bs]; ids = em2.H._pad(seqs, b); hh = f(ids); bi, ti, tg, wt = [], [], [], []
        for k, i in enumerate(b):
            for t in range(npre[i] - 1, len(seqs[i]) - 1): bi.append(k); ti.append(t); tg.append(seqs[i][t + 1]); wt.append(w[i])
        dv = hh.device; lg = h(hh[torch.tensor(bi, device=dv), torch.tensor(ti, device=dv)])
        lp = torch.log_softmax(lg.float(), -1).gather(-1, torch.tensor(tg, device=dv)[:, None])[:, 0]
        v = (lp * torch.tensor(wt, device=dv, dtype=lp.dtype)).sum(); G += torch.autograd.grad(v, alpha)[0].cpu()
for hk in hooks: hk.remove()
g = G.numpy(); top = [P.names[i] for i in np.argsort(g)[:6]]          # most negative: lowering alpha (reverting toward T) raises J
json.dump(dict(names=P.names, grad=g.tolist(), n=len(R), meanJ=float(J.mean()), top6=top,
               note="d E[J]/d alpha at all-M; top6 = most negative (reverting raises J)"), open(a.out, "w"), indent=1)
print("top6", top)
