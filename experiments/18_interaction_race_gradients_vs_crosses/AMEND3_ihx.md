# IHX amendment 3: third family, Llama-3.2-1B base x Instruct (filed before any amendment-3 data)

Filed 12-18-2026 ~3:05 PM PT. Approved by Daniel ("Yes and yes", 2:43 PM PT 12-18, to a third family run tonight).
Purpose: test whether the amendment-2 Falcon finding (gradient methods recover many pair interactions but get the
block-scale early x rest term wrong; patching finds where pairs interact but not their sign) holds in a third family.
Nothing here changes the original prereg, amendment 1 or amendment 2.

## Why Llama-3.2-1B
Llama-3.1-8B (the project's other Llama pair) does not fit this fp32 engine in 48 GB (weights + deltas ~64 GB). SmolLM2-1.7B
has a weak first-token refusal phenotype (gap ~3.5 logits; refusal-map-other-families memory). Llama-3.2-1B base x Instruct
fits and has a large gap (cloud check on 80 prompts, bf16 deltas: base -6.74, Instruct +5.18). Weights from the ungated
unsloth mirrors (sha256 in MODELS_a3.sha256). Tied embeddings (emb loci swap rows of the shared matrix, as in Qwen).

## Method: identical to amendment 2 (Falcon), with these stated differences
- Engine ihxg.py is the amendment-2 engine with one change: chat templates that insert today's date (Llama 3.x) get a fixed
  date ("26 Jul 2024") so prompts do not depend on the run date. Battery: replication2 prompts harm_D[:40] + harm_H[:40],
  openers I / As / Sorry / Unfortunately. Genome: 51 modules (emb.chat, emb.rest, 16 x attn/mlp/norm, final_norm).
- No existing single map, so step 1 (run_singles.py) measures all 51 single knock-ins into base on the Mac, and step 2
  (mk_llama_design.py) applies the amendment-2 rule unchanged: s = mean over harm D, H of |knock-in effect|; early =
  layers < round(0.39 x n_layers), i.e. <= 5 of 16 (Qwen <= 10 of 28, Falcon <= 6 of 18 by the same formula); E = 9 early
  modules with largest s, L = 8 largest among later layers plus emb.rest, N = 3 smallest among the rest. The design file's
  sha256 is printed in logs/a3.log before the panel runs. 643 genotypes, same list as Falcon.
- Panel (run_panel_g.py), activation patching (run_patch.py; norm modules and emb.rest use the weight swap), gradient race
  (run_race_g.py: base local path on Gauss-Kronrod 17, mid and Instruct on Gauss-Legendre 8, global path K17 with block
  directions, parent Hessians, gradient product; h = .025; 1,637 gradients), scoring (score_a2.py llama out): unchanged.
- Verdict: the amendment-2 rule unchanged (pairs: SEE if Spearman >= .6, recall@K >= .6, redundancy AUROC >= .85; MISS if
  below .3 / .3 / .7; Hessian methods also need ER and shallow x deep block terms right sign within 2x for SEE, wrong sign =
  MISS; recall unused if K < 10, AUROC unused if the redundancy set has < 3 modules).
- Also reported (stated now, not part of the verdict): pairs-only verdicts, and the early x rest (ER) block alone, because
  the shallow x deep term was small and fragile in Falcon.

## What the outcomes mean for the claim
Claim under test: "gradients and patching find which modules interact, but only designed crosses recover how the early block
interacts with the rest of the network." It survives in Llama if the ER block from every gradient method is the wrong sign or
off by more than 2x while measured ER is clearly nonzero (bootstrap over prompts). It fails if IH_global or Hpar gets ER right
within 2x.

## Run (Mac, mac_a3.sh / run_a3_chain.sh)
Starts once no process of Daniel's suites has been seen for 10 consecutive minutes. Order: singles (~2 min), design, panel
(~12 min), patching (~12 min), gradients (~1.5 h). Log logs/a3.log, done at "ALL A3 DONE".

## Smoke tests (cloud CPU, bf16 deltas, 2-6 prompts; mechanics only)
Gradients match value differences (emb.rest 2.5415 vs 2.5413, L1.mlp .1074 vs .1063); singles, design, panel, race validation
and patching drivers ran end to end. A smoke design from 2 prompts was made in a scratch copy and discarded.
