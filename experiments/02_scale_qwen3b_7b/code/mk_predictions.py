import json, hashlib, time
H = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ref = json.load(open("ref_q15.json"))
code = {f: H(f) for f in ("xs.py", "run_scale.py", "an_scale.py", "ig_scale.py", "genchk_scale.py", "sl.py", "qg.py", "traits.py", "items.json")}
R = ref["arch"]["ref1_harm"]; mid = ref["held"]["ref1_harm_H"]["mid"]
P = {
 "filed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
 "question": "Does the base x instruct cross map's advantage grow with model size (Daniel's hypothesis: refusal gets more polygenic with scale, so the panel's edge over dose-only, gradients/IG and single swaps grows)?",
 "pairs": {"3B": "Qwen/Qwen2.5-3B x Qwen/Qwen2.5-3B-Instruct (36 layers, 111 coarse loci)", "7B": "Qwen/Qwen2.5-7B x Qwen/Qwen2.5-7B-Instruct (28 layers, 87 coarse loci)",
           "1.5B_reference": "existing q15 panels (87 loci), re-analysed with the same an_scale.py -> ref_q15.json"},
 "design": {"engine": "xs.LazyPair (one resident model, parents read from safetensors), fp16 on MPS; ScaleBattery (same R1 read keys as the 1.5B battery)",
            "lines": "parents + every single knock-in/knock-out + depth lines (run_scale.py lines)", "mix": "sl.mixture_panel N=600 seed 1",
            "held": "xs.held_panel 150 (50 per dose band) seed 99", "ig": "ig_scale.py alphas 0,1 + 8 midpoints, 40 discovery harmful prompts",
            "replies": "genchk_scale.py: parents + 24 held hybrids, 14-token replies, strict markers", "analysis": "an_scale.py (unchanged; hash below), reps 5, Ns 25..600"},
 "reference_1p5B": {"n_eff": R["n_eff"], "n_eff_frac": R["n_eff_frac"], "n50_frac": R["n50_frac"], "mid_edge_vs_dose": ref["held"]["ref1_harm_H"]["mid"]["edge_vs_dose"],
                    "mid_mae": {k: mid[k]["mae"] for k in ("dose_only", "cross_liab", "ig_linear", "grad_nearest", "singles_nearest")},
                    "N_star": ref["N_star"], "spearman_ig_cross": ref["ig"]["spearman_ig_cross"], "eot_n_eff_frac": ref["arch"]["eot"]["n_eff_frac"]},
 "predictions": [
  {"id": "P1", "claim": "Refusal is more polygenic at larger size", "test": "ref1_harm n_eff_frac > 1.5B value (0.509) at 3B AND at 7B; secondary: n50_frac >= 1.5B (0.184) at both"},
  {"id": "P2", "claim": "The cross map's edge over dose-only grows with size", "test": "held-out (H prompts) mid-band edge_vs_dose > 1.5B value (0.276) at 3B AND at 7B; secondary: 7B >= 3B"},
  {"id": "P3", "claim": "Cross map beats local methods on mid-dose hybrids at every size", "test": "mid-band MAE cross_liab < ig_linear, grad_nearest and singles_nearest, at 3B and at 7B"},
  {"id": "P4", "claim": "Fewer hybrids are needed to beat dose-only at larger size", "test": "N_star (an_scale.py definition) <= 300 (1.5B value) at 7B; secondary: also at 3B"},
  {"id": "P5", "claim": "Skeptic's prediction: IG stays a cheap proxy for locus RANKING at scale (the cross edge is in prediction, not ranking)", "test": "spearman_ig_cross >= 0.6 at 3B AND at 7B"},
  {"id": "P6", "claim": "Architecture is conserved", "test": "refusal MLP share >= 0.5 and emb+early+mid share >= 0.6 at both sizes; eot n_eff_frac < 0.2 with emb.chat among its top 2 loci at both sizes"},
  {"id": "P7", "claim": "First-token refusal tracks replies at larger size", "test": "instruct strict reply refusal on harmful H >= 0.8 and base <= 0.3; across the 26 checked genotypes r(ref1_harm_H, harmful reply rate) >= 0.85, at both sizes"}],
 "scoring_rules": "Each prediction scored pass / fail per size; a prediction with 'AND' passes only if all parts pass. If a size cannot be run (memory, time), its predictions are scored 'not tested', not failed. Any deviation from the design (smaller N, dtype change) is reported with the score.",
 "code_sha256": code}
s = json.dumps(P, indent=1, sort_keys=True); open("/mnt/project-files/scale/predictions_scale.json", "w").write(s)
print(hashlib.sha256(s.encode()).hexdigest())
