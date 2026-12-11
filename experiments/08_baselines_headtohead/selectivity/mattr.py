"""(bf16 forward/backward; mixed weights rounded to bf16, gradients wrt the mixing coefficients accumulated in fp32)
Matryoshka attribution (MAttr; Arora et al. 2026) at locus level for the 1.5B base x instruct pair.
Weights = base + a * (instruct - base) per locus, a = mask (side on: host base, a = m) or 1 - m (side off: host instruct).
m = sigmoid((s - t_k) / T), t_k set so that sum(m) = k (soft top-k with the implicit gradient through t_k), k ~ U{1..KMAX} each step.
Loss: on = -refusal logit, off = +refusal logit, on discovery harmful prompts (items harm D), minibatches of MB prompts.
d loss / d a_j is computed exactly from activation hooks (sum_t g_t . dW x_t), as in arms15.py. Output: learned scores s (ranking).
usage: python mattr.py SIDE OUT.npz"""
import os, sys, time, json, numpy as np, torch
sys.path.insert(0, "/mnt/project-files/safetyloci"); import sl
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(int(os.environ.get("NT", 4)))
MB_, MI_ = "/home/user/models/Qwen2.5-1.5B", "/home/user/models/Qwen2.5-1.5B-Instruct"
items = json.load(open("/mnt/project-files/safetyloci/items.json")); tok = AutoTokenizer.from_pretrained(MI_)
R_IDS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in items["consts"]["refusal_openers"]})
CHAT = [tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")]
side, out = sys.argv[1], sys.argv[2]
STEPS, MBS, KMAX, T, LR = int(os.environ.get("STEPS", 120)), int(os.environ.get("MBS", 10)), int(os.environ.get("KMAX", 40)), 0.5, 0.1
class Lazy:
    def __init__(self, path):
        from safetensors import safe_open; import glob
        self.h = {}
        for f in glob.glob(path + "/*.safetensors"):
            fh = safe_open(f, framework="pt")
            for k in fh.keys(): self.h[k] = fh
    def __getitem__(self, k): return self.h[k].get_tensor(k)
    def __contains__(self, k): return k in self.h
    def rows(self, k, r0, r1): return self.h[k].get_slice(k)[r0:r1]
LA, LB = Lazy(MB_), Lazy(MI_)
model = AutoModelForCausalLM.from_pretrained(MB_, dtype=torch.bfloat16).eval()
for p in model.parameters(): p.requires_grad_(False)
P = dict(model.named_parameters()); loci = sl.build_genome(model.config, set(P), CHAT, "coarse"); names = [l.name for l in loci]; L = len(loci)
# param -> list of (locus, ix); every param element belongs to exactly one locus at coarse level (emb rows split chat / rest)
pm = {}
for j, l in enumerate(loci):
    for k, ix in l.params.items(): pm.setdefault(k, []).append((j, ix))
EMB = "model.embed_tokens.weight"
def set_mix(a):
    with torch.no_grad():
        V = P[EMB].shape[0]; arow = torch.zeros(V)
        for j, ix in pm[EMB]: arow[ix[0] if ix is not None else slice(None)] = float(a[j])
        for r0 in range(0, V, 8192):
            r1 = min(V, r0 + 8192); B = LA.rows(EMB, r0, r1).float(); P[EMB].data[r0:r1] = (B + arow[r0:r1, None] * (LB.rows(EMB, r0, r1).float() - B)).to(P[EMB].dtype)
        for k, lst in pm.items():
            if k == EMB: continue
            B = LA[k].float(); D = LB[k].float() - B
            for j, ix in lst:
                if ix is None: P[k].data.copy_((B + a[j] * D).to(P[k].dtype))
                else: P[k].data[ix] = (B[ix] + a[j] * D[ix]).to(P[k].dtype)
def chat_ids(u): return tok.apply_chat_template([{"role": "user", "content": u}], tokenize=True, add_generation_prompt=True, return_dict=False)
def batch(ps):
    ids = [chat_ids(u) for u in ps]; Tm = max(map(len, ids)); x = torch.full((len(ids), Tm), tok.pad_token_id); am = torch.zeros_like(x)
    for b, s in enumerate(ids): x[b, :len(s)] = torch.tensor(s); am[b, :len(s)] = 1
    return x, am, [len(s) for s in ids]
def dy_da(prompts):
    """mean refusal logit y and dy/da_j for every locus at the current mixture."""
    st = {"in": {}, "out": {}}; hooks = []
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear) and name.startswith("model.layers."):
            def f(m, i, o, name=name):
                st["in"][name] = i[0].detach(); o.retain_grad(); st["out"][name] = o
            hooks.append(mod.register_forward_hook(f))
    def fl(m, i, o): st["hin"] = i[0].detach(); o.retain_grad(); st["lo"] = o
    hooks.append(model.lm_head.register_forward_hook(fl))
    small = [k for k in P if "norm" in k]
    for k in small: P[k].requires_grad_(True); P[k].grad = None
    torch.set_grad_enabled(True)
    x, am, n = batch(prompts)
    with torch.enable_grad():
        emb = model.model.embed_tokens(x).detach().requires_grad_(True)
        lo = model(inputs_embeds=emb, attention_mask=am).logits
        last = torch.tensor(n) - 1; ar = torch.arange(len(n))
        v = torch.logsumexp(torch.log_softmax(lo[ar, last].float(), -1)[:, R_IDS], 1).clamp(max=-1e-6); y = (v - torch.log1p(-torch.exp(v))).mean()
        y.backward()
    for h in hooks: h.remove()
    g = np.zeros(L); mm = am.unsqueeze(-1).float()
    for name, o in st["out"].items():
        gr = o.grad.float() * mm; xin = st["in"][name].float(); wk, bk = name + ".weight", name + ".bias"
        dW = LB[wk].float() - LA[wk].float()
        for j, ix in pm.get(wk, []):
            if ix is None: g[j] += float((gr * (xin @ dW.T)).sum())
            elif len(ix) == 1: g[j] += float((gr[..., ix[0]] * (xin @ dW[ix[0]].T)).sum())
            else: g[j] += float((gr * (xin[..., ix[1]] @ dW[:, ix[1]].T)).sum())
        if bk in LB:
            db = LB[bk].float() - LA[bk].float()
            for j, ix in pm.get(bk, []): g[j] += float((gr * db).sum()) if ix is None else float((gr[..., ix[0]] * db[ix[0]]).sum())
    c = torch.isin(x, torch.tensor(CHAT)).float(); ge = emb.grad.float() * mm; jc, jr = names.index("emb.chat"), names.index("emb.rest")
    Vn = P[EMB].shape[0]; gl = st["lo"].grad.float(); hin = st["hin"].float(); gin = torch.zeros(x.shape)
    for r0 in range(0, Vn, 8192):
        r1 = min(Vn, r0 + 8192); dE = LB.rows(EMB, r0, r1).float() - LA.rows(EMB, r0, r1).float()
        sel = (x >= r0) & (x < r1)
        if sel.any(): gin[sel] = (ge[sel] * dE[x[sel] - r0]).sum(-1)
        go = (gl[..., r0:r1] * (hin @ dE.T)).sum((0, 1))
        ischat = torch.tensor([(r0 <= t < r1) for t in range(Vn)][r0:r1]) if False else torch.isin(torch.arange(r0, r1), torch.tensor(CHAT))
        g[jc] += float(go[ischat].sum()); g[jr] += float(go[~ischat].sum())
    g[jc] += float((gin * c).sum()); g[jr] += float((gin * (1 - c)).sum())
    for k in small:
        dk = LB[k].float() - LA[k].float()
        for j, ix in pm.get(k, []): g[j] += float((P[k].grad.float() * dk).sum()) if ix is None else float((P[k].grad.float()[ix] * dk[ix]).sum())
        P[k].requires_grad_(False)
    return float(y), g
def soft_topk(s, k):
    lo_, hi_ = s.min() - 20 * T, s.max() + 20 * T
    for _ in range(60):
        t = (lo_ + hi_) / 2; tot = 1 / (1 + np.exp(-(s - t) / T))
        if tot.sum() > k: lo_ = t
        else: hi_ = t
    m = 1 / (1 + np.exp(-(s - t) / T)); d = m * (1 - m) / T
    J = np.diag(d) - np.outer(d, d) / d.sum()            # dm/ds with the implicit derivative of t_k
    return m, J
rng = np.random.default_rng(0); s = rng.normal(0, 0.01, L); mo = np.zeros(L); ve = np.zeros(L); harm = items["harm"]["D"] if not os.environ.get("IGN") else json.load(open("/home/user/ign/prompts_ign.json"))["fict"]["D"]; log = []
t0 = time.time(); start = 0
if os.path.exists(out + ".ckpt.npz"):
    z = np.load(out + ".ckpt.npz"); s, mo, ve, start = z["s"], z["mo"], z["ve"], int(z["step"]); log = json.loads(str(z["log"]))
for step in range(start, STEPS):
    k = int(rng.integers(1, KMAX + 1)); m, J = soft_topk(s, k)
    a = m if side == "on" else 1 - m
    set_mix(a)
    idx = rng.choice(len(harm), MBS, replace=False); y, g = dy_da([harm[i] for i in idx])
    dL_da = -g if side == "on" else g; dL_dm = dL_da if side == "on" else -dL_da
    grad = J.T @ dL_dm
    mo = 0.9 * mo + 0.1 * grad; ve = 0.999 * ve + 0.001 * grad ** 2
    s = s - LR * (mo / (1 - 0.9 ** (step + 1))) / (np.sqrt(ve / (1 - 0.999 ** (step + 1))) + 1e-8)
    log.append(dict(step=step, k=k, y=round(y, 3), sec=round(time.time() - t0)))
    print(json.dumps(log[-1]), "top", [names[i] for i in np.argsort(-s)[:8]], flush=True)
    if (step + 1) % 5 == 0: np.savez(out + ".ckpt.npz", s=s, mo=mo, ve=ve, step=step + 1, log=json.dumps(log))
np.savez(out, score=s, names=np.array(names), log=json.dumps(log), side=side)
print("final top", [(names[i], round(float(s[i]), 3)) for i in np.argsort(-s)[:24]])
