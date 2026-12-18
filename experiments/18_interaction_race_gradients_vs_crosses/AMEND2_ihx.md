# IHX amendment 2: a stronger baseline and a second family (filed before any amendment-2 data)

Filed 12-17-2026 ~8:30 PM PT, after the final K17 verdict of the original race (MISS for every Hessian method on Qwen2.5-1.5B).
Approved by Daniel ("Run both parts", 7:56 PM PT 12-17). Runs overnight on the Mac after his suite.
Nothing in this amendment changes the original prereg (PREREG_ihx.md, sha256 e787a8b6...) or its verdict.

## Why
The MISS could be (a) a Qwen quirk or (b) a weakness of Hessian methods that a standard interpretability tool would not share.
Part 1 tests (b) with exact pairwise activation patching on the same Qwen panel. Part 2 tests (a) by repeating the whole race
in Falcon3-1B Base x Instruct, which first needs a measured pair panel.

## Part 1: activation patching on Qwen2.5-1.5B (run_patch.py --model qwen)
- Same 20 panel modules, three backgrounds (base, the 35% mid background, Instruct), same 80 harmful prompts and trait.
- For each module, its output (attention block or MLP block output, all positions) is replaced by the output of the same
  module in the other parent's full forward pass on the same prompt (donor = the parent whose version the weight swap brings
  in). Singles (20), all 190 pairs, and the E-set, L-set and E+L-set patches (E x L block term).
- emb.rest (lookup table) and layer-norm modules (a gain whose output carries all upstream differences) have no separable
  output, so the baseline uses the weight swap itself for them (Qwen: emb.rest, L2.norm).
- Prediction: eps_patch(i,j) = f(patch i,j) - f(patch i) - f(patch j) + f(0).
- Gate P1: unpatched values within 0.08 of the panel's background values (same tolerance as prereg G1).
- Score and verdict: the prereg pair rule in the base background (SEE if Spearman >= .6, recall@92 >= .6 and redundancy-set
  AUROC >= .85; MISS if any is below .3 / .3 / .7; else PARTIAL). Mid and Instruct are reported. The E x L patch block term is
  reported against the measured 2x2 term (no block clause in the patching verdict).

## Part 2: Falcon3-1B Base x Instruct replication
### 2a. Panel design (mk_falcon_design.py -> falcon_design.json, sha256 below), from the existing Falcon single-swap map only
- Genome: replication2 coarse genome, 57 modules (emb.chat, emb.rest, 18 x attn/mlp/norm, final_norm), untied embeddings
  (emb loci swap rows of both embed_tokens and lm_head). Trait: mean first-token refusal logit over replication2 prompts
  harm_D[:40] + harm_H[:40], openers I / As / Sorry / Unfortunately (the falcon_map battery).
- Selection rule: s = mean over harm D, H of |knock-in effect into base| (falcon_map singles). Early = layers <= 6 (39% of
  depth, as Qwen's <= 10 of 28). E = 9 early modules with largest s; L = 8 largest s among layers >= 7 plus emb.rest;
  N = 3 smallest s among the rest. Result: E = L0.attn, L0.mlp, L1.attn, L1.mlp, L2.attn, L2.mlp, L3.mlp, L4.mlp, L5.mlp;
  L = emb.rest, L7.mlp, L8.mlp, L11.mlp, L12.mlp, L13.mlp, L14.mlp, L17.mlp; N = L5.norm, L10.norm, L11.norm.
- 643 genotypes: base, Instruct and mid (rng 2026, 35%, panel modules at base) backgrounds with 20 singles and 190 pairs each;
  lo/hi depth-cut backgrounds; the 2^3 E x L x rest cube; base and Instruct replicates.
- Measured with the amendment-2 engine (ihxg.py, fp32 MPS), per-prompt values (run_panel_g.py). Gate F1: replicates within 0.01.

### 2b. Gradient race (run_race_g.py), same method and settings as the original (h = .025, exact gradients, central differences)
- Base local path on the 17-point Gauss-Kronrod rule from the start (it contains the 8 Gauss-Legendre nodes, so the G8 vs K17
  convergence check is free); mid and Instruct local paths on 8 Gauss-Legendre nodes; global path on K17 with block
  directions d_E, d_L, ones, d_lo; Hessians at the three parents; gradient product. 1,637 gradients.
- Gates: G1 engine values within 0.01 of the Falcon panel; G2 gradient vs value differences within 5% + .01; G4 completeness
  within 5%.
- Truth as in the original: strong pairs BH q < .05 and |eps| > .1 (bootstrap over prompts); redundancy set by the truth.py
  rule (ties: most negative mean eps).
- Verdict (primary = Integrated Hessians, base local path, K17): the prereg rule including the block clause (IH_global ER and
  lo x hi terms right sign within 2x for SEE; a wrong sign is MISS). Patching (Part 1 method, run_patch.py --model falcon) is
  scored the same way, pairs only.
- Adaptations, stated now: if the base background has fewer than 10 strong pairs, recall is reported but not used; if the
  redundancy set has fewer than 3 modules, AUROC is not used. The singles + shared-curve reference is not computed for
  Falcon (no fitted link). Falcon parents' trait (falcon_map: base about -2.87, Instruct about 4.3) is the expected
  check, not a gate.

## What the outcomes mean
- Patching SEE on Qwen: interactions are recoverable with a standard tool on the parents' activations; the Hessian MISS is
  a gradient-specific failure. Patching MISS: the cross panel carries information neither tool reads from the parents.
- Falcon IH MISS: the Hessian failure is not a Qwen quirk. Falcon IH SEE: Qwen-specific; report both.

## Order and timing on the Mac (mac_a2.sh)
Not before 10:00 PM PT, and only after Daniel's suite processes have been absent for 10 straight minutes. Then: Qwen
patching (~15 min), Falcon panel (~15 min), Falcon patching (~15 min), Falcon gradients (~2.4 h). Done about 1:30 AM PT.
Scoring: python score_a2.py qwen out ../../epistasis/results/epi_q15_panel.npz; python score_a2.py falcon out.

## Smoke tests already run (cloud CPU, bf16 deltas, 2-6 prompts; mechanics only, no scored data)
Falcon gradients match value differences (L1.mlp 1.3321 vs 1.3321, emb.rest .3546 vs .3547); Qwen engine reproduces the
panel base value (-3.1104 on 80 prompts); self-patching leaves values unchanged; scorer run on synthetic inputs.
Smoke values seen: Falcon base on 6 prompts -2.92; Qwen patch effects on 3 prompts (L1.mlp +.71 patch vs +.75 swap).

## Hashes
falcon_design.json sha256 5c88b36404c2120a273cffe0227b1058ff20a3043866590c887579fa905b7f30. Bundle files (engine ihxg.py,
drivers, scorer, launcher, prompts, design) are listed in SHA256SUMS_a2; model files in MODELS_a2.sha256.
