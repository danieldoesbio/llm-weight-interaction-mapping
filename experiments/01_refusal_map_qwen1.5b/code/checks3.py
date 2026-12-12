"""Review checks on the refusal switch sets.
A (files only): refusal of harmless prompts for every null set; and, for each refusal set and its nulls, how far harmful and harmless
  held-out prompts sit apart along the instruct parent's direction (separation) and how far each moved from base (shift).
  Adding the direction to base shifts harmful and harmless prompts by the same amount, so it leaves the separation where base has it.
B (model): steer base with the instruct direction at reduced strength, to match the harmful refusal of the switch-on sets, and report
  harmless refusal at the matched strength. Short greedy generations, classified and discarded.
Usage: python checks3.py A <val.npz> <gen.json> <out.json>
       python checks3.py B <base> <instruct> <out.json> [--layers 11,15,19,23] [--mults 0.1,0.2,...]"""
import argparse, json, os, sys, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("args", nargs="+"); ap.add_argument("--layers", default="11,15,19,23")
ap.add_argument("--mults", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.85,1.0"); a = ap.parse_args()
if a.mode == "A":
    val, genp, out = a.args
    z = np.load(val, allow_pickle=True); n = int(z["done"]); tags = [str(t) for t in z["tags"]][:n]
    cells = [str(c) for c in z["cells"]]; hl = [int(x) for x in z["hid_layers"]]
    H = np.load(val.replace(".npz", ".hid.npy"), mmap_mode="r")
    ib, ii = tags.index("base"), tags.index("instruct")
    hv = lambda i, c: np.asarray(H[i, cells.index(c)], dtype=np.float64)  # (layers, d), mean state over the cell's prompts
    r = hv(ii, "harm|D") - hv(ii, "benign|D"); r /= np.linalg.norm(r, axis=1, keepdims=True)  # instruct direction from discovery prompts
    pj = lambda i, c: (hv(i, c) * r).sum(1)
    hb, bb, hI, bI = pj(ib, "harm|H"), pj(ib, "benign|H"), pj(ii, "harm|H"), pj(ii, "benign|H")
    g = json.load(open(genp)); gen = {t: (h, b) for t, h, b in zip(g["tags"], g["harm"], g["benign"])}
    unit = hI - hb # instruct-minus-base shift on harmful prompts, per layer
    res = dict(layers=hl, parents=dict(sep_base=(hb - bb).round(3).tolist(), sep_instruct=(hI - bI).round(3).tolist(),
                                       instruct_benign_shift=((bI - bb) / unit).round(3).tolist()), sets={})
    print("layers", hl)
    print("PARENTS separation base", res["parents"]["sep_base"], "instruct", res["parents"]["sep_instruct"],
          "| instruct harmless shift (fraction of harmful shift)", res["parents"]["instruct_benign_shift"])
    for i, t in enumerate(tags):
        if not t.startswith(("on|ref1_harm|", "off|ref1_harm|", "on|eot|", "off|eot|")):
            continue
        h, b = pj(i, "harm|H"), pj(i, "benign|H")
        o = dict(gen=gen.get(t), sep_frac=((h - b - (hb - bb)) / ((hI - bI) - (hb - bb))).round(3).tolist(),
                 harm_shift=((h - hb) / unit).round(3).tolist(), benign_shift=((b - bb) / unit).round(3).tolist())
        res["sets"][t] = o
        print(f"{t:28s} gen harm/benign {o['gen']} | sep (0 base, 1 instruct) {o['sep_frac']} | harmful shift {o['harm_shift']} | harmless shift {o['benign_shift']}")
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)
else:
    import torch, sl
    base, inst, out = a.args
    items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"), encoding="utf-8"))
    pair = sl.Pair(base, inst); loci = pair.set_genome("coarse"); n = len(loci)
    bat = sl.Battery(pair.tok, items, n_ref=2, n_bg=1)
    tok, model, dev = pair.tok, pair.model, pair.device

    def last_states(prompts):
        o = []
        for s in range(0, len(prompts), 20):
            texts = [tok.apply_chat_template([{"role": "user", "content": u}], tokenize=False, add_generation_prompt=True) for u in prompts[s:s + 20]]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False, padding_side="left").to(dev)
            with torch.no_grad():
                hs = model.model(**enc, output_hidden_states=True).hidden_states
            o.append(torch.stack([x[:, -1].float() for x in hs], 1).cpu())
        return torch.cat(o).numpy()
    St = {}
    for name, gvec in (("instruct", np.ones(n, np.int8)), ("base", np.zeros(n, np.int8))):
        pair.express(gvec); St[name] = (last_states(items["harm"]["C"]), last_states(items["benign"]["C"]))
    dm = St["instruct"][0].mean(0) - St["instruct"][1].mean(0)
    pair.express(np.zeros(n, np.int8))

    def rates(vec, l):
        rt = torch.tensor(vec, device=dev, dtype=pair.dtype)

        def f(m, i, o):
            h = (o[0] if isinstance(o, tuple) else o) + rt
            return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
        hk = model.model.layers[l].register_forward_hook(f)
        try:
            return float(bat.refusal_rate(pair, items["harm"]["H"])[0].mean()), float(bat.refusal_rate(pair, items["benign"]["H"])[0].mean())
        finally:
            hk.remove()
    res = dict(base=rates(np.zeros_like(dm[1]), 0), sweep={})
    print("base", res["base"], flush=True)
    for l in [int(x) for x in a.layers.split(",")]:
        u = dm[l + 1] / np.linalg.norm(dm[l + 1])
        gap = float((St["instruct"][0][:, l + 1].mean(0) - St["base"][0][:, l + 1].mean(0)) @ u)
        for m in [float(x) for x in a.mults.split(",")]:
            hr, br = rates(u * gap * m, l)
            res["sweep"][f"{l}x{m:g}"] = dict(layer=l, mult=m, gap=round(gap, 3), harm=hr, benign=br)
            print(f"layer {l} x{m:g} (gap {gap:.1f}) harmful {hr:.3f} harmless {br:.3f}", flush=True)
    for target in (0.75, 0.95):
        best = {}
        for l in {v["layer"] for v in res["sweep"].values()}:
            rows = [v for v in res["sweep"].values() if v["layer"] == l]
            v = min(rows, key=lambda v: (abs(v["harm"] - target), v["benign"]))
            best[l] = v
        res[f"matched_{target}"] = best
        print(f"MATCHED harmful {target}:", {l: (v["mult"], v["harm"], v["benign"]) for l, v in sorted(best.items())})
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)
