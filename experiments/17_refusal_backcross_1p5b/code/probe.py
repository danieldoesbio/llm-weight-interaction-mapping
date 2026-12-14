"""Diagnostic probe for the RF sampler slowdown (12-14). Samples real backcross jobs but writes NO replies; logs per-batch timing and MPS memory.
python probe.py --mode bc|uniform [--empty-cache] [--sec 180] [--bs 192]
  bc       : backcross genotypes as in the panel (per-row allele splits at the 32 candidate loci)
  uniform  : the same jobs, but every row gets genotype all-I (no splits anywhere: the plain model)"""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, rf
from transformers import DynamicCache
ap = argparse.ArgumentParser(); ap.add_argument("--mode", default="bc"); ap.add_argument("--empty-cache", action="store_true")
ap.add_argument("--sec", type=float, default=180); ap.add_argument("--bs", type=int, default=192); ap.add_argument("--max-new", type=int, default=48)
a = ap.parse_args(); torch.set_grad_enabled(False); dev = "mps"
root = rf.ROOT; PR = json.load(open(os.path.join(root, "data", "rf_prompts.json")))["mapping"]
GL = json.load(open(os.path.join(root, "data", "genos_bc.json")))
E = rf.RF(dev, torch.float16); tok = E.tok
eos = {t for t in (tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")) if isinstance(t, int) and t >= 0}
EOS = torch.tensor(sorted(eos), device=dev)
names = GL["names"]; assert names == E.names
gen = [(x["id"], np.array([int(c) for c in x["g"]], np.int8)) for x in GL["genos"]]
rng = np.random.default_rng(0); qs = [p["qi"] for p in PR]; enc = {p["qi"]: E.chat_ids(p["q"]) for p in PR}
L0 = sorted({len(v) for v in enc.values()})[len(set(len(v) for v in enc.values())) // 2]; qL = [q for q in qs if len(enc[q]) == L0]
print("mode", a.mode, "empty_cache", a.empty_cache, "bs", a.bs, "prompt len", L0, "prompts", qL, flush=True)
def batch():
    J = [(gen[i], qL[rng.integers(len(qL))]) for i in rng.integers(len(gen), size=a.bs)]
    G = np.stack([g for (_, g), _ in J]) if a.mode == "bc" else np.ones((a.bs, len(names)), np.int8)
    E.set_rows(G); cache = DynamicCache(config=E.model.config); live = list(range(a.bs))
    lg = E.model(input_ids=torch.tensor([enc[q] for _, q in J], device=dev), past_key_values=cache, use_cache=True, logits_to_keep=1).logits[:, -1]
    nsplit = sum(1 for s in E.st if not isinstance(s, int)); steps = 0
    for t in range(a.max_new):
        U = torch.rand(len(live), 1, device=dev)
        cdf = torch.softmax(lg.float(), -1).cumsum(-1); nxt = torch.searchsorted(cdf, U).clamp(max=cdf.shape[-1] - 1)[:, 0]
        el = torch.isin(nxt, EOS).tolist(); keep = [r for r, e in enumerate(el) if not e]; steps += 1
        if t == a.max_new - 1 or not keep: break
        if len(keep) < len(live):
            kt = torch.as_tensor(keep, device=dev); cache.batch_select_indices(kt); E.select_rows(keep); live = [live[r] for r in keep]; nxt = nxt[kt]
        lg = E.model(input_ids=nxt[:, None], past_key_values=cache, use_cache=True).logits[:, -1]
    return nsplit, steps
t0 = time.time(); k = 0
while time.time() - t0 < a.sec:
    tb = time.time(); ns, st = batch(); torch.mps.synchronize(); dt = time.time() - tb; k += 1
    if a.empty_cache: torch.mps.empty_cache()
    print(f"b{k} t={time.time()-t0:.0f}s {dt:.2f}s/batch {a.bs/dt:.1f} r/s splits={ns} steps={st} "
          f"alloc={torch.mps.current_allocated_memory()/2**30:.2f}G driver={torch.mps.driver_allocated_memory()/2**30:.2f}G", flush=True)
