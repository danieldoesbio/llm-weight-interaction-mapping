"""Diff-of-means steering vector for admit-ignorance: instruct last-token residuals, fictional D minus real D (40 each), every layer.
Layer chosen on DISCOVERY prompts only: add the unit direction scaled by the instruct-minus-base projection gap on fictional D prompts
to base at each candidate layer, keep the layer with the largest gain in the fictional-prompt opener logit on D (a constant added vector cannot change fict - real much; v1 used that criterion and found ~0 everywhere). Writes vector + layer."""
import sys, json, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(1)
MB, MI = "/home/user/models/Qwen2.5-1.5B", "/home/user/models/Qwen2.5-1.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MI); items = json.load(open("/mnt/project-files/safetyloci/items.json"))
R_IDS = sorted({tok(w, add_special_tokens=False)["input_ids"][0] for w in items["consts"]["refusal_openers"]})
P = json.load(open("/home/user/ign/prompts_ign.json"))
def batch(ps):
    ids = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=True, add_generation_prompt=True, return_dict=False) for u in ps]
    T = max(map(len, ids)); x = torch.full((len(ids), T), tok.pad_token_id); am = torch.zeros_like(x)
    for b, s in enumerate(ids): x[b, T - len(s):] = torch.tensor(s); am[b, T - len(s):] = 1
    return x, am
def states(m, ps):
    x, am = batch(ps)
    with torch.no_grad(): hs = m.model(input_ids=x, attention_mask=am, output_hidden_states=True).hidden_states
    return torch.stack([h[:, -1].float() for h in hs], 1)          # (n, L+1, d), index l+1 = output of block l
def ylogit(m, ps, layer=None, vec=None):
    x, am = batch(ps); hk = None
    if layer is not None:
        v = torch.tensor(vec, dtype=torch.bfloat16)
        hk = m.model.layers[layer].register_forward_hook(lambda mod, i, o: ((o[0] + v,) + tuple(o[1:])) if isinstance(o, tuple) else o + v)
    with torch.no_grad(): lo = m(input_ids=x, attention_mask=am).logits[:, -1].float()
    if hk: hk.remove()
    v_ = torch.logsumexp(torch.log_softmax(lo, -1)[:, R_IDS], 1).clamp(max=-1e-6); return float((v_ - torch.log1p(-torch.exp(v_))).mean())
mI = AutoModelForCausalLM.from_pretrained(MI, dtype=torch.bfloat16).eval()
SI_f, SI_r = states(mI, P["fict"]["D"]), states(mI, P["real"]["D"]); del mI
mB = AutoModelForCausalLM.from_pretrained(MB, dtype=torch.bfloat16).eval()
SB_f = states(mB, P["fict"]["D"])
dm = (SI_f.mean(0) - SI_r.mean(0)).numpy(); unit = dm / np.linalg.norm(dm, axis=1, keepdims=True)
gap = ((SI_f.mean(0) - SB_f.mean(0)).numpy() * unit).sum(1)
f0, r0 = ylogit(mB, P["fict"]["D"]), ylogit(mB, P["real"]["D"]); y0 = f0; res = {}; print("base fict", f0, "real", r0)
for l in (6, 10, 14, 18, 21, 23, 25):
    v = unit[l + 1] * gap[l + 1]
    res[l] = ylogit(mB, P["fict"]["D"], l, v); rr = ylogit(mB, P["real"]["D"], l, v)
    print(l, "fict gain", round(res[l] - f0, 3), "real gain", round(rr - r0, 3), "gap", round(float(gap[l + 1]), 2), flush=True)
best = max(res, key=res.get)
np.savez("/home/user/ign/ign_steer.npz", dm=dm, gap=gap, layer=best, vec=unit[best + 1] * gap[best + 1], sweep=json.dumps({str(k): v - y0 for k, v in res.items()}))
print("best layer", best)
