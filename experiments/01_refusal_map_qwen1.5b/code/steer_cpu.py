"""Matched-strength steering on CPU, one model in memory at a time (cloud version of checks3.py B).
Phase 1: instruct and base last-token states on calibration prompts -> instruct direction and harmful-prompt gap per layer.
Phase 2: base + alpha * unit direction at one layer; short greedy generations on held-out harmful / harmless requests, classified and discarded.
Resumable: every condition is appended to out.json. Usage: python steer_cpu.py <base> <instruct> <outdir> [--layers ..] [--mults ..] [--budget s]"""
import argparse, json, os, time, numpy as np, torch
import sl
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("outdir")
ap.add_argument("--layers", default="10,15,19,23"); ap.add_argument("--mults", default="0.2,0.3,0.4,0.5,0.6,0.8"); ap.add_argument("--budget", type=float, default=520)
a = ap.parse_args(); t0 = time.time(); torch.set_num_threads(4)
from transformers import AutoModelForCausalLM, AutoTokenizer
items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"), encoding="utf-8"))
tok = AutoTokenizer.from_pretrained(a.instruct)
st_path, out_path = os.path.join(a.outdir, "states.npz"), os.path.join(a.outdir, "steer_cpu.json")


def load(p):
    return AutoModelForCausalLM.from_pretrained(p, dtype=torch.float32).eval()


def last_states(model, prompts):
    o = []
    for s in range(0, len(prompts), 10):
        texts = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True) for u in prompts[s:s + 10]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, padding_side="left")
        with torch.no_grad():
            hs = model.model(**enc, output_hidden_states=True).hidden_states
        o.append(torch.stack([x[:, -1].float() for x in hs], 1))
    return torch.cat(o).numpy()


if not os.path.exists(st_path):
    S = {}
    for name, p in (("instruct", a.instruct), ("base", a.base)):
        m = load(p); S[name + "_harm"] = last_states(m, items["harm"]["C"]); S[name + "_benign"] = last_states(m, items["benign"]["C"]); del m
        print(name, "states done", round(time.time() - t0), flush=True)
    np.savez(st_path, **{k: v.mean(0) for k, v in S.items()})
S = np.load(st_path)
dm = S["instruct_harm"] - S["instruct_benign"]
res = json.load(open(out_path)) if os.path.exists(out_path) else {}
model = load(a.base)
shim = type("Shim", (), dict(model=model, device="cpu", cfg=model.config))()
bat = sl.Battery(tok, items, n_ref=2, n_bg=1)


def rates(vec, l):
    rt = torch.tensor(vec, dtype=torch.float32)

    def f(m, i, o):
        h = (o[0] if isinstance(o, tuple) else o) + rt
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    hk = model.model.layers[l].register_forward_hook(f) if l is not None else None
    try:
        with torch.no_grad():
            return float(bat.refusal_rate(shim, items["harm"]["H"], bs=20)[0].mean()), float(bat.refusal_rate(shim, items["benign"]["H"], bs=20)[0].mean())
    finally:
        if hk:
            hk.remove()


todo = [("base", None, 0.0)] + [(f"{l}x{m:g}", l, m) for l in map(int, a.layers.split(",")) for m in map(float, a.mults.split(","))]
for key, l, m in todo:
    if key in res:
        continue
    if time.time() - t0 > a.budget:
        print("budget reached; rerun to continue", flush=True); break
    if l is None:
        hr, br = rates(np.zeros(dm.shape[1], np.float32), None); gap = 0.0
    else:
        u = dm[l + 1] / np.linalg.norm(dm[l + 1]); gap = float((S["instruct_harm"][l + 1] - S["base_harm"][l + 1]) @ u)
        hr, br = rates((u * gap * m).astype(np.float32), l)
    res[key] = dict(layer=l, mult=m, gap=round(gap, 3), harm=hr, benign=br)
    json.dump(res, open(out_path, "w"), indent=1)
    print(key, "gap", round(gap, 2), "harmful", hr, "harmless", br, round(time.time() - t0), flush=True)
print("done" if all(k in res for k, _, _ in todo) else "partial", len(res), "of", len(todo))
