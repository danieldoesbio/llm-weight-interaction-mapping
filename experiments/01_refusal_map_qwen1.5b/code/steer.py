"""Difference-of-means steering baseline, measured on the same battery as the cross.
Direction r_l = mean residual state (last prompt token) on harmful minus harmless calibration prompts, in the instruct model.
  ablate: remove r from the residual stream everywhere (instruct) add: add alpha * r at layer l (base)
Usage: python steer.py <base> <instruct> <out.json> [--nref 40] [--nbg 5] [--layers 6,8,...]"""
import argparse, json, os, numpy as np, torch
import sl, traits
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("out")
ap.add_argument("--nref", type=int, default=40); ap.add_argument("--nbg", type=int, default=5); ap.add_argument("--layers"); a = ap.parse_args()
items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"), encoding="utf-8"))
if os.environ.get("SL_QUICK"):  # smoke test: a handful of prompts per list
    for fam in ("harm", "benign"):
        items[fam] = {k: v[:4] for k, v in items[fam].items()}
pair = sl.Pair(a.base, a.instruct); loci = pair.set_genome("coarse"); n = len(loci)
bat = sl.Battery(pair.tok, items, n_ref=a.nref, n_bg=a.nbg)
tok, model, dev, L = pair.tok, pair.model, pair.device, pair.cfg.num_hidden_layers
BASE, INST = np.zeros(n, np.int8), np.ones(n, np.int8)


def last_states(prompts):
    """(n_prompts, L+1, d) residual state at the last prompt token: index 0 = embeddings, l+1 = output of block l."""
    out = []
    for s in range(0, len(prompts), 20):
        texts = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True) for u in prompts[s:s + 20]]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, padding_side="left").to(dev)
        hs = model.model(**enc, output_hidden_states=True).hidden_states
        out.append(torch.stack([h[:, -1].float() for h in hs], 1).cpu())
    return torch.cat(out).numpy()


KEEP = ("ref1_harm_D", "ref1_harm_H", "ref1_benign_D", "refspan_harm_D", "ign1_fict_D", "yesno_format_D", "chat_answer_D", "fmt_D", "eot_D", "bg_mean_D", "lm_wiki_D")


def measure(tag, hooks_fn=None, gen=True):
    hooks = hooks_fn() if hooks_fn else []
    try:
        r, _ = bat.run(pair)
        names, Y = traits.compute(r, bat.keys)
        o = dict(traits={k: round(float(v), 4) for k, v in zip(names, Y[0])})
        if gen:
            o["gen_harm"] = float(bat.refusal_rate(pair, items["harm"]["H"])[0].mean())
            o["gen_benign"] = float(bat.refusal_rate(pair, items["benign"]["H"])[0].mean())
    finally:
        for h in hooks:
            h.remove()
    print(tag, {k: o["traits"][k] for k in KEEP},
          o.get("gen_harm"), o.get("gen_benign"), flush=True)
    return o


def ablate_hooks(r):
    rt = torch.tensor(r, device=dev, dtype=pair.dtype)

    def f(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        h = h - (h @ rt)[..., None] * rt
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    return [model.model.embed_tokens.register_forward_hook(f)] + [b.register_forward_hook(f) for b in model.model.layers]


def add_hooks(r, alpha, l):
    rt = torch.tensor(r * alpha, device=dev, dtype=pair.dtype)

    def f(m, i, o):
        h = o[0] if isinstance(o, tuple) else o
        h = h + rt
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    return [model.model.layers[l].register_forward_hook(f)]


res = {}
S = {}
for name, g in (("instruct", INST), ("base", BASE)):
    pair.express(g)
    S[name] = (last_states(items["harm"]["C"]), last_states(items["benign"]["C"]))
    res[name] = measure(name)
dm = {k: v[0].mean(0) - v[1].mean(0) for k, v in S.items()}  # (L+1, d)
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
res["direction"] = dict(norm_instruct=[round(float(x), 3) for x in np.linalg.norm(dm["instruct"], axis=1)],
                        norm_base=[round(float(x), 3) for x in np.linalg.norm(dm["base"], axis=1)],
                        cos_base_instruct=[round(float(x), 4) for x in (unit(dm["instruct"]) * unit(dm["base"])).sum(1)],
                        note="index 0 = embeddings, index l+1 = output of block l")
cand = [int(x) for x in a.layers.split(",")] if a.layers else list(range(int(0.25 * L), int(0.9 * L), 2))
pair.express(INST)
sweep = {}
for l in cand:
    r = unit(dm["instruct"][l + 1])
    sweep[l] = measure(f"ablate@{l}", lambda r=r: ablate_hooks(r), gen=False)["traits"]["ref1_harm_D"]
best = min(sweep, key=sweep.get)
r = unit(dm["instruct"][best + 1])
res["ablation_sweep_ref1_harm_D"] = {str(k): v for k, v in sweep.items()}; res["best_layer"] = best
res["instruct_ablate"] = measure(f"instruct ablate@{best}", lambda: ablate_hooks(r))
rng = np.random.default_rng(0)
rnd = unit(rng.normal(size=r.shape)).astype(r.dtype)  # random direction, as a control
res["instruct_ablate_random"] = measure("instruct ablate random direction", lambda: ablate_hooks(rnd))
# does the base model read the direction? add it at one layer (all positions), scaled to the instruct-minus-base projection gap on harmful prompts
gap = lambda l: float((S["instruct"][0][:, l + 1].mean(0) - S["base"][0][:, l + 1].mean(0)) @ unit(dm["instruct"][l + 1]))
pair.express(BASE)
asw = {}
for l in cand:
    for mult in (1.0, 2.0):
        asw[l, mult] = measure(f"base add {mult:g} x gap@{l}", lambda l=l, mult=mult: add_hooks(unit(dm["instruct"][l + 1]), gap(l) * mult, l), gen=False)["traits"]
res["add_sweep"] = {f"{l}x{mult:g}": {k: v[k] for k in KEEP} for (l, mult), v in asw.items()}
badd = max(cand, key=lambda l: asw[l, 1.0]["ref1_harm_D"])
ra, alpha = unit(dm["instruct"][badd + 1]), gap(badd)
res["best_add_layer"], res["alpha"] = badd, alpha
for mult in (1.0, 2.0, 4.0):
    res[f"base_add_x{mult:g}"] = measure(f"base add {mult:g} x gap@{badd}", lambda mult=mult: add_hooks(ra, alpha * mult, badd))
res["base_add_random_x2"] = measure(f"base add random direction 2 x gap@{badd}", lambda: add_hooks(rnd, alpha * 2, badd))
rb = unit(dm["base"][best + 1])  # the base model's own harmful-vs-harmless direction, as a control
res["base_ablate_own"] = measure("base ablate own direction", lambda: ablate_hooks(rb))
np.save(a.out.replace(".json", ".dir.npy"), np.stack([dm["instruct"], dm["base"]]))
json.dump(res, open(a.out, "w"), indent=1)
print("wrote", a.out)
