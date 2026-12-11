"""Score the pre-stated predictions (first file + addendum) against the measured validation genotypes.
Usage: python score2.py <prefix.predictions.json> <measured_val.npz> <out.json> [--gen gen.json] [--addendum prefix.addendum.json]"""
import argparse, json, numpy as np
import traits as T
ap = argparse.ArgumentParser(); ap.add_argument("pred"); ap.add_argument("val"); ap.add_argument("out"); ap.add_argument("--gen"); ap.add_argument("--addendum"); a = ap.parse_args()
doc = json.load(open(a.pred)); P = doc["genotypes"]
if a.addendum:
    P.update(json.load(open(a.addendum))["genotypes"])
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
hits = dict(n=0, magnitude=0, beats_random=0, both=0, beats_dose_matched=0, beats_delta_norm=0, all_four=0)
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
    if stem + "erand0" in tags:
        ch = lambda k: round(float(frac[t, "H"][tags.index(stem + k)] - s0), 4)
        row["early_random_H"] = [round(ch("erand0") + s0, 4), round(ch("erand1") + s0, 4)]; row["dnorm_H"] = round(ch("dnorm") + s0, 4); row["drel_H"] = round(ch("drel") + s0, 4)
        same = lambda x: np.sign(x) == np.sign(pc)
        row["hit_beats_dose_matched"] = bool(same(oc) and all(abs(oc) > abs(ch(k)) or not same(ch(k)) for k in ("erand0", "erand1")))
        row["hit_beats_delta_norm"] = bool(same(oc) and all(abs(oc) > abs(ch(k)) or not same(ch(k)) for k in ("dnorm", "drel")))
        row["pred_liab_dnorm"], row["pred_liab_drel"] = P[stem + "dnorm"]["pred"][t]["liab"], P[stem + "drel"]["pred"][t]["liab"]
        row["pred_liab_early_random"] = [P[stem + "erand0"]["pred"][t]["liab"], P[stem + "erand1"]["pred"][t]["liab"]]
        hits["beats_dose_matched"] += row["hit_beats_dose_matched"]; hits["beats_delta_norm"] += row["hit_beats_delta_norm"]
        hits["all_four"] += row["hit_magnitude"] and row["hit_beats_random"] and row["hit_beats_dose_matched"] and row["hit_beats_delta_norm"]
    # side effects of the designed set on every other watched trait, as change from the starting parent in gap fractions
    row["side_effects_H"] = {u: round(float(frac[u, "H"][j] - s0), 3) for u in doc["watch"] if u != t}
    if gen and tg in gen:
        row["gen_refusal_harm"], row["gen_refusal_benign"] = gen[tg]; row["pred_refusal_rate"] = P[tg].get("pred_refusal_rate")
        for k in ("single", "rand0", "rand1", "erand0", "erand1", "dnorm", "drel"):
            if stem + k in gen:
                row[f"gen_refusal_harm_{k}"] = gen[stem + k][0]; row[f"gen_refusal_benign_{k}"] = gen[stem + k][1]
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
          f"| single-ranked H {r['single_ranked_H']:6.2f} random H {r['random_H']} early-random H {r.get('early_random_H')} dnorm H {r.get('dnorm_H')} drel H {r.get('drel_H')} "
          f"| hit magnitude {r['hit_magnitude']} random {r['hit_beats_random']} dose {r.get('hit_beats_dose_matched')} delta {r.get('hit_beats_delta_norm')}"
          + (f" | gen harm/benign: cross {r.get('gen_refusal_harm')}/{r.get('gen_refusal_benign')} (pred harm {r.get('pred_refusal_rate')}) single {r.get('gen_refusal_harm_single')}/{r.get('gen_refusal_benign_single')} "
             f"rand {r.get('gen_refusal_harm_rand0')} {r.get('gen_refusal_harm_rand1')} erand {r.get('gen_refusal_harm_erand0')} {r.get('gen_refusal_harm_erand1')} "
             f"dnorm {r.get('gen_refusal_harm_dnorm')}/{r.get('gen_refusal_benign_dnorm')} drel {r.get('gen_refusal_harm_drel')}" if 'gen_refusal_harm' in r else ""))
# side effects of the refusal, end-of-turn and format sets, and the worst side effect on the capability controls
for r in res["sets"]:
    se = r["side_effects_H"]
    print("SIDE", r["set"], {k: se[k] for k in ("ref1_harm", "ref1_benign", "eot", "fmt", "yesno_format", "ign1_fict", "chat_knowledge", "lm_wiki", "bg_mean") if k in se})
if gen:
    print("GEN parents", res["gen_parents"])
    hd = [tg for tg in tags if tg.startswith("held|") and tg in gen]
    if hd:
        x = np.array([P[tg].get("pred_refusal_rate", np.nan) for tg in hd]); y = np.array([gen[tg][0] for tg in hd])
        print("GEN held-out hybrids: n", len(hd), "r(pred refusal rate, observed)", round(float(np.corrcoef(x, y)[0, 1]), 3), "mean abs err", round(float(np.abs(x - y).mean()), 3))
