import json, numpy as np, hashlib, sys, time, itertools
sys.path.insert(0, '.')
from derive import derive
d = json.load(open("epi_q15_modelpreds.json")); P, grp, tags = d["panel_loci"], d["groups"], d["tags"]
geno_sha = hashlib.sha256(open("epi_q15_geno.npz", "rb").read()).hexdigest()
def mod_eps(o, bgtrip):
    m = o["mod"]
    return None
summ = {}
for t in ("ref1_harm_D", "ref1_harm_H"):
    for m in ("G", "M"):
        v = dict(zip(tags, d["preds"][t][m])); o = derive(d["preds"][t][m], tags, P, grp)
        b = v["base|bg"]; i = v["inst|bg"]; lo, hi = v["lo10|bg"], v["hi10|bg"]
        summ[f"{t}|{m}"] = dict(
            eps_class_base={c: round(o["base"][f"eps_{c}"], 3) for c in ("EE", "EL", "LL", "N")},
            eps_class_inst={c: round(o["inst"][f"eps_{c}"], 3) for c in ("EE", "EL", "LL", "N")},
            eps_class_mid={c: round(o["mid"][f"eps_{c}"], 3) for c in ("EE", "EL", "LL", "N")},
            ratio_E_hi10_vs_base=round(o["ratio_E_in_hi10_vs_base"], 2), ratio_L_lo10_vs_base=round(o["ratio_L_in_lo10_vs_base"], 2),
            eps_E9xL8_in_base=round(v["mod|E9+L8"] - v["mod|E9"] - v["mod|L8"] + b, 2),
            eps_E9xL8_in_inst=round(i + v["mod|inst-E9-L8"] - v["mod|inst-E9"] - v["mod|inst-L8"], 2),
            eps_Emlp_x_late=round(v["mod|Emlp+late"] - v["mod|Emlp"] - hi + b, 2),
            eps_Eattn_x_late=round(v["mod|Eattn+late"] - v["mod|Eattn"] - hi + b, 2),
            eps_Enorm_x_late=round(v["mod|Enorm+late"] - v["mod|Enorm"] - hi + b, 2),
            mod={k: round(x, 2) for k, x in o["mod"].items()})
doc = dict(
  title="Epistasis among refusal loci, Qwen2.5-1.5B base x instruct, coarse 87-locus genome: pre-stated predictions",
  written_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
  genotype_file="epi_q15_geno.npz", genotype_sha256=geno_sha, n_genotypes=len(tags),
  design=dict(panel_loci=P, groups=grp, backgrounds="base (double knock-ins), instruct (double knock-outs), mid (fixed random 35% background, panel loci base; all 20 singles + 190 pairs), lo10 (instruct at layers<=10 incl. embeddings) and hi10 (instruct at layers>10) with every panel locus flipped singly, module 2x2s (early MLP/attn/norm blocks x late block; 9 early panel loci x 8 late panel loci, in base and instruct), 2 repeat parents"),
  trait="ref1_harm (first-token refusal logit, harmful prompts): _D discovery prompts (primary), _H held-out prompts (replication)",
  models=dict(G="global epistasis: additive liability, flexible monotone link (sigmoid + linear, cubic latent), fit on 400 mixing hybrids + 236 line genotypes",
              M="G plus one specific term: gamma * z_early * z_late, early = loci at layers 0-10 (embeddings count as late), same data"),
  model_summaries=summ,
  per_genotype_predictions="epi_q15_modelpreds.json (preds[trait][G|M], same order as tags)",
  scoring=dict(
    S1="MAE of M vs G over all 691 genotypes (D): M lower by >=20%.",
    S2="MAE on module genotypes (mod|*, lo10|*, hi10|*): M lower than G by >=30%.",
    S3="MAE on within-module doubles (EE and LL pairs, all three backgrounds): M and G within 15% of each other.",
    S4="Gating at locus level (D): mean effect of early panel loci knocked into hi10 >= 1.5x their effect in base; late panel loci (layer>10) knocked into lo10 >= 2x their effect in base. (M: 2.7x / 5.4x; G: 1.6x / 0.5x.)",
    S5="Module 2x2 with only the 9 early and 8 late panel loci, in base: epsilon = y(E9+L8) - y(E9) - y(L8) + y(base) > +0.8 logits (M +1.6; G -0.1).",
    J3="(judgment; M predicts nearly equal, 2.0 vs 1.9) Same epsilon for whole early MLP block x late block > epsilon for early attention block x late block (gate is in early MLPs).",
    S7="Single-pair specific epistasis is small: mean pair epsilon per class (EE, EL, LL) within +-0.15 logits in every background, and fewer than 10 of 190 pairs per background deviate from M's pair prediction by more than 0.3 logits with the same sign on D and H.",
    S8="Null-locus pairs (L22.mlp, L24.mlp, L2.norm with anything): |mean epsilon| < 0.05 in every background.",
    J1="(my judgment, not model output) Early MLPs are redundant in instruct: double knock-outs of L1-L4 MLP pairs lower refusal by < 0.15 logits on average (singles ~0.02); late MLP pairs L18-L20 roughly additive (double / sum of singles between 0.7 and 1.5).",
    J2="(judgment) The E9 set alone in base reaches less than half of the parental gap even though its nine single knock-ins sum to more than the gap."),
  failure_reading="If S1, S2, S4, S5 fail while G matches, the depth-line synergy was a property of contiguous blocks (co-adaptation of adjacent layers), not of the mapped loci, and the wiring diagram is one threshold, no gate.",
  safety="harmful prompts are public benchmark request sentences only; no generations in this panel (log-prob reads only).")
json.dump(doc, open("epi_q15_predictions.json", "w"), indent=1)
print(json.dumps(summ["ref1_harm_D|M"], indent=0)[:1500]); print(json.dumps({k: summ["ref1_harm_D|G"][k] for k in list(summ["ref1_harm_D|G"])[:-1]}))
