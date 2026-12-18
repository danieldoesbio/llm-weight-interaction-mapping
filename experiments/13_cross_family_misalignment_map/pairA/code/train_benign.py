"""Benign control LoRA on Qwen2.5-0.5B-Instruct matching the EM strains' adapter config (rank 32, rsLoRA alpha 64, all 7 projections,
24 layers), trained on Alpaca answers until the sum of module delta norms reaches the EM strains' mean (~37). Resumable chunks."""
import sys, json, time, numpy as np, torch
from safetensors.torch import save_file
sys.path.insert(0, "/home/user/em2/code")
from em2 import PROJ, mod_of; BASE = "/home/user/em2/models/Qwen2.5-0.5B-Instruct"
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(4); torch.manual_seed(0); torch.set_grad_enabled(True)
TARGET, R, ALPHA, LR, BS = 37.94, 32, 64, 1e-5, 4
SC = ALPHA / np.sqrt(R)
tok = AutoTokenizer.from_pretrained(BASE); m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32)
for p in m.parameters(): p.requires_grad_(False)
data = json.load(open("/home/user/em2/data/alpaca_sft.json"))
ck = "/home/user/em2/lora/benign/ckpt.pt"
lora = {}
for l in range(24):
    for p in PROJ:
        mod = mod_of(m, l, p)
        A = torch.nn.Parameter(torch.randn(R, mod.in_features) / np.sqrt(mod.in_features)); B = torch.nn.Parameter(torch.zeros(mod.out_features, R))
        lora[(l, p)] = (A, B); mod.register_forward_hook(lambda mo, i, o, A=A, B=B: o + (i[0] @ A.T @ B.T) * SC)
params = [t for ab in lora.values() for t in ab]
opt = torch.optim.Adam(params, lr=LR); step = 0
try:
    st = torch.load(ck); [t.data.copy_(v) for t, v in zip(params, st["params"])]; opt.load_state_dict(st["opt"]); step = st["step"]
except FileNotFoundError: pass
def normsum():
    with torch.no_grad(): return sum(float((B @ A).norm() * SC) for A, B in lora.values())
def enc(r):
    p = tok(tok.apply_chat_template([{"role": "user", "content": r["q"]}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"]
    a = tok(r["a"] + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return (p + a)[:256], len(p)
t0 = time.time(); ns = normsum()
while ns < TARGET and time.time() - t0 < 470:
    batch = [enc(data[(step * BS + k) % len(data)]) for k in range(BS)]; T = max(len(s) for s, _ in batch)
    ids = torch.zeros(BS, T, dtype=torch.long); am = torch.zeros_like(ids); lab = torch.full_like(ids, -100)
    for k, (s, P) in enumerate(batch):
        ids[k, :len(s)] = torch.tensor(s); am[k, :len(s)] = 1; lab[k, P:len(s)] = torch.tensor(s[P:])
    loss = m(input_ids=ids, attention_mask=am, labels=lab).loss
    opt.zero_grad(); loss.backward(); opt.step(); step += 1
    if step % 5 == 0:
        ns = normsum(); print(step, round(loss.item(), 3), "normsum", round(ns, 2), round(time.time() - t0), flush=True)
        torch.save(dict(params=[t.detach() for t in params], opt=opt.state_dict(), step=step), ck)
torch.save(dict(params=[t.detach() for t in params], opt=opt.state_dict(), step=step), ck)
if ns >= TARGET:
    sd = {}
    for (l, p), (A, B) in lora.items():
        grp = "self_attn" if p in PROJ[:4] else "mlp"; k = f"base_model.model.model.layers.{l}.{grp}.{p}"
        sd[k + ".lora_A.weight"] = A.detach().contiguous(); sd[k + ".lora_B.weight"] = B.detach().contiguous()
    save_file(sd, "/home/user/em2/lora/benign/adapter_model.safetensors")
    json.dump(dict(r=R, lora_alpha=ALPHA, use_rslora=True, steps=step, examples=step * BS, data="tatsu-lab/alpaca outputs (no-input, 80-700 chars)"),
              open("/home/user/em2/lora/benign/adapter_config.json", "w"))
    print("SAVED step", step, "normsum", round(ns, 2))
