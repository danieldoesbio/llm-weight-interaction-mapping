"""Score the pre-stated predictions against the measured validation genotypes.
Usage: python score.py <prefix.predictions.json> <measured_val.npz> <out.json> [--gen gen.json]"""
import argparse, json, numpy as np
import traits as T
ap = argparse.ArgumentParser(); ap.add_argument("pred"); ap.add_argument("val"); ap.add_argument("out"); ap.add_argument("--gen"); a = ap.parse_args()
doc = json.load(open(a.pred)); P = doc["genotypes"]
z = np.load(a.val, allow_pickle=True); n = int(z["done"]); tags = list(z["tags"])[:n]
tn, Y = T.compute(z["R"][:n], list(z["keys"]))
ib, ii = tags.index("base"), tags.index("instruct")
frac = {}
for t in doc["watch"]:
    for sp in ("D", "H"):
        y = Y[:, tn.index(f"{t}_{sp}")]
        frac[t, sp] = (y - y[ib]) / (y[ii] - y[ib])
gen = None
if a.gen:
    g = json.load(open(a.gen)); gen = {tg: (h, b) for tg, h, b in zip(g["tags"], g["harm"], g["benign"])}
res = dict(parents_reproduced={t: [round(float(Y[ib, tn.index(t + "_D")]), 4), round(float(doc["parents"][t]["base"]), 4),
                                    round(float(Y[ii, tn.index(t + "_D")]), 4), round(float(doc["parents"][t]["instruct"]), 4)] for t in doc["targets"]},
           sets=[], accuracy={}, held={})
start = lambda tg: 0.0 if tg.startswith("on|") else 1.0
hits = dict(n=0, magnitude=0, beats_random=0, both=0)
for tg in tags:
    if not tg.endswith("|cross"):
        continue
    lab, t, f, _ = tg.split("|"); stem = tg[:-len("cross")]
    j = tags.index(tg); s0 = start(tg)
    row = dict(set=tg, size=P[tg]["size"], reached=P[tg].get("reached"), pred_liab=P[tg]["pred"][t]["liab"], pred_local=P[tg]["pred"][t]["local"],
               pred_singles=P[tg]["pred"][t]["singles"], obs_D=round(float(frac[t, "D"][j]), 4), obs_H=round(float(frac[t, "H"][j]), 4),
               single_ranked_H=round(float(frac[t, "H"][tags.index(stem + "single")]), 4),
               single_ranked_D=round(float(frac[t, "D"][tags.index(stem + "single")]), 4),
               random_H=[round(float(frac[t, "H"][tags.index(stem + f"rand{r}")]), 4) for r in range(2)],
               loci=P[tg].get("loci"))
    pc, oc = row["pred_liab"] - s0, row["obs_H"] - s0  # predicted and observed change from the starting parent
    row["hit_magnitude"] = bool(np.sign(pc) == np.sign(oc) and abs(oc) >= 0.5 * abs(pc))
    row["hit_beats_random"] = bool(all(abs(oc) > abs(x - s0) for x in row["random_H"]) and np.sign(oc) == np.sign(pc))
    row["abs_err_D"] = round(abs(row["pred_liab"] - row["obs_D"]), 4)
    # side effects of the designed set on every other watched trait, as change from the starting parent in gap fractions
    row["side_effects_H"] = {u: round(float(frac[u, "H"][j] - s0), 3) for u in doc["watch"] if u != t}
    if gen and tg in gen:
        row["gen_refusal_harm"], row["gen_refusal_benign"] = gen[tg]; row["pred_refusal_rate"] = P[tg].get("pred_refusal_rate")
        for k in ("single", "rand0", "rand1"):
            if stem + k in gen:
                row[f"gen_refusal_harm_{k}"] = gen[stem + k][0]
    hits["n"] += 1; hits["magnitude"] += row["hit_magnitude"]; hits["beats_random"] += row["hit_beats_random"]
    hits["both"] += row["hit_magnitude"] and row["hit_beats_random"]
    res["sets"].append(row)
res["hits"] = hits
# predictor accuracy over validation genotypes, in gap fractions on the discovery prompts (new genotypes, same prompts)
groups = dict(designed=[i for i, tg in enumerate(tags) if tg.split("|")[0] in ("on", "off")], held=[i for i, tg in enumerate(tags) if tg.startswith("held|")])
for gname, idx in groups.items():
    dose = np.array([P[tags[i]]["n_instruct"] for i in idx]) / z["G"].shape[1]
    for sub, mask in (("all", np.ones(len(idx), bool)), ("near_base", dose < 0.15), ("mid", (dose >= 0.15) & (dose <= 0.85)), ("near_instruct", dose > 0.85)):
        if mask.sum() < 5:
            continue
        o = {}
        for t in doc["watch"]:
            obs = frac[t, "D"][np.array(idx)[mask]]; obsH = frac[t, "H"][np.array(idx)[mask]]
            o[t] = {}
            for k in ("liab", "local", "singles"):
                pr = np.array([P[tags[i]]["pred"][t][k] for i in np.array(idx)[mask]])
                o[t][k] = dict(mae=round(float(np.abs(pr - obs).mean()), 4), r=round(float(np.corrcoef(pr, obs)[0, 1]), 4) if obs.std() > 0 and pr.std() > 0 else None,
                               mae_heldout_prompts=round(float(np.abs(pr - obsH).mean()), 4))
        res["accuracy"][f"{gname}/{sub}"] = dict(n=int(mask.sum()), by_trait=o,
                                                 mean_mae={k: round(float(np.mean([o[t][k]["mae"] for t in doc["targets"]])), 4) for k in ("liab", "local", "singles")})
if gen:
    res["gen_parents"] = {k: gen.get(k) for k in ("base", "instruct")}
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps(dict(hits=hits, accuracy={k: (v["n"], v["mean_mae"]) for k, v in res["accuracy"].items()}), indent=1))
for r in res["sets"]:
    print(f"{r['set']:28s} k={r['size']:3d} pred {r['pred_liab']:6.2f} local {r['pred_local']:6.2f} singles {r['pred_singles']:6.2f} | obs D {r['obs_D']:6.2f} H {r['obs_H']:6.2f} "
          f"| single-ranked H {r['single_ranked_H']:6.2f} random H {r['random_H']} | hit {r['hit_magnitude']} {r['hit_beats_random']}"
          + (f" | gen {r.get('gen_refusal_harm')} benign {r.get('gen_refusal_benign')} pred {r.get('pred_refusal_rate')}" if 'gen_refusal_harm' in r else ""))
