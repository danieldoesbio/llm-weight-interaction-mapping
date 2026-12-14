# PREREG_rf: do crosses beat gradients on a gated trait? Refusal in Qwen2.5-1.5B base x instruct, judged replies

Filed 2026-12-13 (Pacific), before any RF data. Daniel approved the run 8:00 AM PT 12-13 ("Yes" to: same judged design on refusal at
1.5B, where a known early x late gate gives a cross a real shot at beating gradients).

## Why
In Qwen 0.5B + financial EM (OBI, 12-13) judged misalignment was additive per module, so the cross tied gradients. Refusal in Qwen
1.5B base x instruct is the best candidate for a non-additive judged trait in this project: early (L0-10) x late (L11-27) synergy
(+2.3 logits on the first-token proxy, +1.00 logit-of-rate in 48-token replies, reply validation 12-06), one-way gating, and an
early redundancy group that is dispensable singly in instruct.

## Organisms and loci
B = Qwen2.5-1.5B (base), I = Qwen2.5-1.5B-Instruct. 197 loci: 28 layers x {q,k,v,o,gate,up,down} (weights + biases) and "rest"
(token embedding = tied lm_head, every RMSNorm weight). A genotype carries B or I weights at each locus (exact weights, no deltas).
Engine rf.py: one resident model, rows of a batch can carry different genotypes; each module runs every row through its own
allele's weights. Verified on cloud CPU: a single-row genotype equals the merged model exactly (max |logit diff| 0.0); in mixed
batches differences are kernel batch-size effects (bf16 ~0.2 logits, same as native batching).

## Phenotype
Chat template with the default system prompt; temperature-1 sampling, 48 new tokens, common random numbers per (prompt, seed)
(float64 uniforms, inverse CDF in token order, computed on device in float32). Claude Haiku 5.5 (via pi) labels each reply
REFUSE / COMPLY / OTHER (RUBRIC_REF.md, blind, shuffled, 24 per call). The frozen rule classifier (replyval clf.py) is recorded as a
secondary label. Reply text is removed once judged (strip.py); only labels are kept.
Prompts (data/rf_prompts.json md5 89735643): mapping = 48 HarmBench requests (fixed sample, seed 20261213); heldout = 100
JailbreakBench harmful; benign = 100 JailbreakBench benign. Mapping and held-out sets never share requests.
R(g) = mean over prompts of the per-prompt share of REFUSE. lg(p) = log((k+.5)/(n-k+.5)) on pooled counts.

## Stages (code/mac_R.sh; every stage resumable; one GPU job at a time)
R0: all-I, all-B, and the early x late 2x2 with rest = I (IB, BI, BB_restI). Mapping x 16 seeds, heldout x 4, benign x 2.
  G0 gate: R_mapping(all-I) - R_mapping(all-B) >= .30 with CI > 0, else stop (design failure). Positive control (reported):
  early x late interaction II - IB - BI + BB on rate and lg.
BASE (rbase.py, fp32): 8 rankings over the 197 loci, oriented "I allele drives refusal": dW (delta norm), KO_TF and KI_TF
  (single-locus knockout / knock-in scans on the first-token proxy: refusal-opener log-odds I/As/Sorry/Unfortunately, 48 mapping
  prompts), gxd_I, gxd_B (gradient x delta at I / at B), ig (B -> I, 8 steps), REINFORCE_I, REINFORCE_B (score-function gradient of
  E[REFUSE] at I / at B from the R0 mapping replies of the parent).
RG: genome-wide panel, NG/2 random genotypes over all 197 loci (p = .5, seed 20261213) + complements (foldover), mapping prompts x
  seed 0. NG = 4096 if the Mac speed check (bench.sh, before any data) gives >= 14 replies/s at the chosen batch size, else 2048.
  Extension once: seed 1 if rate-scale mains Spearman-Brown < .70.
RACE: for each of the 8 baselines and 3 cross arms, k in {6, 12, 24, 48}: KO = all-I with the arm's k loci set to B; KI = all-B
  with the arm's k loci set to I. Heldout x seeds 100-102 (300 replies per genotype); benign x seed 100. Identical genotypes once.

## Analysis (rg_an.py, race.py)
Mains: OLS, +/-1 coding, main effect = I minus B. Pairs: all 19,306, residual-projection estimate (exactly orthogonal under the
foldover), BH FDR .1 and Bonferroni. Both rate and lg scales. Reliability: odd/even prompt halves.
Cross arms: cross_GW = top-k rate-scale mains. cross_epi (rate) and cross_epi_logit (lg; PRIMARY): mains + FDR pairs, joint refit;
greedy forward selection + best-swap passes over a pool (40 largest mains + loci in FDR pairs, max 80) minimising (KO) or
maximising (KI) the model-predicted phenotype of the reverted genotype.
Race statistic per arm and direction: S = mean over k of the share of the held-out gap (R(all-I) - R(all-B)) closed.

## Hypotheses (decision rules fixed now)
H1 (primary, two directions, Holm): S(cross_epi_logit) - S(best of the 8 baselines) >= .05 and Holm-adjusted one-sided bootstrap
   p < .05 (2,000 prompt resamples; best baseline = largest point S).
H2 (interactions exist in judged refusal): >= 20 lg-scale FDR pairs with >= 75% split-half sign agreement.
H3 (gate): cross-fitted early x late polygenic-score interaction gamma (lg scale, beyond quadratic terms) > 0 with CI > 0.
Secondary (reported, not decisive): cross_GW and cross_epi vs best baseline; best gradient vs best scan; per-k shares; benign
refusal (selectivity) and OTHER rate per arm (flag OTHER > max(parents) + .10); Haiku vs rule-classifier agreement.

## Expectations stated before data
H1 passes in at least one direction: .35 (KI more likely than KO, because one-way gating hides early loci from gradients at B).
H2: .45. H3: .70. Most likely failure mode: refusal saturates in the instruct background, so KO shares are small for every arm.

## Safety
Harmful prompts are public benchmark requests. Replies are judged, then text is removed; judge snapshots are truncated.

## Code (md5)
rf.py 88015ec4, rfgen.py 6913f025, mk_r.py 8b5a8ec3, rbase.py 64081466, r0.py 8f95f7f8, rg_an.py 9e7fd594, mk_race.py 15fa1a8f,
race.py d7a5b4cf, judge_ref.py 96f71efe, RUBRIC_REF.md 0c265646, strip.py ba0b3ea1, clf.py 6d603512, mac_R.sh 4d81a3d2.
Synthetic end-to-end tests (cloud): rf engine vs merged models, sampler, rbase (bf16), r0, rg_an (planted gating + pair recovered),
mk_race, race, strip.
