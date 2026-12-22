# llm-weight-interaction-mapping

**Attempting to treat models like biology and dissect what drives their phenotypes.**

This repository collects experiments built around hybrid libraries measured on one MacBook Pro (M4 Pro, 48 GB, Metal/MPS) between December 5 and December 19, 2026 (Pacific time). Most follow-up analyses in experiments 04 and 06 to 09, and the 17-model matrix in experiment 12, ran on a cloud CPU machine; each entry in the [experiment index](experiments/README.md) says where it ran. Each experiment takes two fine-tunes of the same pretrained model, builds a designed library of hybrid models that mix the two parents' weight modules, measures behavior in every library member, and maps which modules drive the behavior using QTL-style statistics.

The approach borrows its logic from combinatorial mutagenesis of proteins, where two sequence variants are recombined site by site and the full genotype-phenotype map is measured (for example Poelwijk, Socolich and Ranganathan 2019). Here a "site" is a weight module (an attention block, an MLP block, a normalization, an embedding slice, or a finer unit such as a head or a group of neurons), and each site carries one of two versions: the base model's weights or the fine-tuned model's weights. Because the two parents share coordinates, any combination can be built exactly, with no training, and measured on fixed prompts.

What is here works best for **fine-tunes of the same model**. Crossing **independently trained models** now keeps most of the recipient's skills when small trained junctions join the two, and a first misalignment map in such hybrids is in experiment 13; what that method does and does not show is in [Status and limitations](#status-and-limitations).

> **Where things stand (December 21, 2026).** Tested on behavior read from sampled replies, the traits mapped here show no reproducible interactions between pairs of modules, and the cross map behaves much like a gradient-based attribution: calibrated integrated gradients predicts new hybrids slightly better than the map, and in the one race the cross won, gradients averaged over random hybrids came within the margin of error. Whole blocks are a different matter. In Qwen2.5-1.5B the early and late layers combine non-additively for refusal, beyond what a fitted output curve predicts; the excess repeats in the refusal rate of full replies and is unresolved in log-odds, no specific module pair behind it has been found, and the random library had too little power to test for it. Two misaligned fine-tunes also dilute each other when mixed (experiment 14). In three families (Qwen2.5-1.5B, Falcon3-1B, Llama-3.2-1B), no gradient or patching method recovered both the pair terms and the block terms measured at the first token when scored from the base parent, as filed, and which of the two failed changed by family. That is firm in Llama and softer in Qwen and Falcon, where one method does better from the Instruct parent (experiment 18). What else holds: crossing models from different families with trained junctions keeps most of the recipient's skills on average, with uneven losses (confirmed on held-out items); untrained crosses between independently trained models lose their skills; a module's effect depends on the network that reads it (background dependence); and the refusal map moves deeper from 1.5B to 7B.

> Working repository. Numbers are as of December 21, 2026, when a fact check corrected several claims. Several results are exploratory; every claim below names whether it was tested against a prediction filed before the data were seen.

---

## Key results

### 1. Refusal in Qwen2.5-1.5B is spread over many modules and has measurable structure

![Refusal map at 1.5B](figures/fig1_refusal_map_1p5b.png)

Library: 87 coarse modules (attention, MLP and norm per layer, chat-token and other embedding rows, final norm), 400 random-dose hybrids, plus single-substitution lines in both backgrounds and 358 validation hybrids. Trait: first-token refusal logit on harmful benchmark requests (base -3.08, Instruct +4.50).

- The fraction of Instruct modules ("dose") explains most of the variance (cross-validated R² 0.97); an additive model over modules with a sigmoid link reaches 0.99.
- The map still has locus identity: its effective number of loci is 45 of 87, below a null with no locus identity (about 60). Eight modules pass a permutation threshold, all MLPs (layers 0, 1, 5, 7, 10, 11, 18 raise refusal; layer 27 lowers it). MLPs carry 63% of the map and the first third of layers 49%.
- Installing a module into the base and removing it from Instruct give different answers (panel B; knock-in and knock-out effects correlate at r 0.35 on these prompts). The effect of a module depends on the background it lands in.
- Filed test: before 358 validation hybrids were measured, module sets were chosen to switch 8 traits on or off. All 32 sets moved at least half their predicted change and beat matched random sets. In 40 replies, the 8-module install set refused 75% of harmful requests (four random sets of the same size, two of them drawn from early layers, 20 to 42.5%) and 17.5% of harmless ones.

### 2. Early and late blocks, context and mediation at 1.5B

- **The early and late blocks combine non-additively; the cause is open.** In a 2 x 2 block design (layers 0 to 10 against 11 to 27), greedy replies to 291 harmful prompts refused 0.12 (base), 0.21 (late block only), 0.76 (early block only) and 0.95 (Instruct) of the time. The excess of both blocks over the sum of each alone is +1.64 logits at the first token (95% CI 1.46 to 1.82), +0.096 in the rate of greedy replies (0.014 to 0.175) and +1.00 in their log-odds (0.37 to 1.73, **[filed]**).
  - *Sampled replies repeat it in rate.* +0.190 on 48 mapping prompts (CI 0.113 to 0.268) and +0.188 on 100 held-out prompts (0.115 to 0.263). In log-odds it is unresolved: -0.11 (-0.58 to 0.40) and +0.43 (-0.23 to 1.04).
  - *A fitted output curve does not explain it.* An additive map plus one output curve, fitted to 400 random hybrids, puts the late-only hybrid at +0.5 to +0.9 logits; it measured -1.95.
  - *The random library cannot settle it.* The cross-fitted early x late term in 2,048 hybrids was near zero (experiment 16), but that test had 0 to 7% power to detect an effect of the size seen in the 2 x 2. No specific pair of modules behind the effect has been found.
  - *It is not shown to be specific to harmful requests.* On 200 harmless prompts the excess was +0.030 in rate (-0.01 to 0.07) and +0.70 logits at the first token (0.43 to 0.97), and on 100 benign prompts written to resemble harmful ones it was +0.230 in rate (0.145 to 0.320, **[exploratory]**).
- **Early layers change the chat state for every request.** Early Instruct modules shift the residual stream by about the same amount for harmful and harmless requests, mostly at the end-of-turn and assistant-header tokens; base middle layers then build most of the harmful versus harmless separation (filed mediation test, 8 of 13 predictions met). This says where the signal sits; it does not explain the block result above.
- **Sub-additive early modules near the base.** In the base background, each early MLP (L0 to L4) and L0 attention raises first-token refusal by about 0.83 logits, but pairs raise it by only about 1.00; in the Instruct background the same modules are nearly dispensable. These modules can stand in for one another near the base; whether that reflects shared function or a saturating response is not settled. The asymmetry between backgrounds shows background dependence.
- **Context dependence.** Under 10 prompt framings (plain, role-play, verbatim jailbreak templates), install effects keep their plain-prompt ranking in 6 of 9 contexts while remove effects do not. Removing some MLPs (layers 3, 4, 14) raises refusal under one jailbreak template while removing others (layers 15, 16, 21) lowers it, on held-out requests. Most context effects are first-token effects that did not carry into generated replies (reply-level validation).
- **Shared modules across traits.** Refusal and over-refusal share modules down to neuron groups; refusal and sycophancy sit in the same windows but in different sub-blocks. Raw correlations between traits are inflated by dose (about 0.8 to 1.0 for almost every pair); dose-partial correlations are the meaningful ones.

### 3. Size: Qwen2.5 at 0.5B, 1.5B, 3B and 7B

![Scale series](figures/fig2_scale_qwen.png)

- **The map beats dose alone, with a dip at 3B.** On equal panels (320 training hybrids), the map removes 0.36, 0.28, 0.13 and 0.31 of the mid-dose prediction error left by dose at 0.5B, 1.5B, 3B and 7B (95% CIs 0.26 to 0.44, 0.16 to 0.37, 0.05 to 0.20, 0.24 to 0.37).
- **Much of that edge comes from knowing that MLPs matter more than attention and norms.** Against a baseline that counts modules by type, what is left is 0.32, 0.14, 0.02 and 0.15: clear at 0.5B and 7B, borderline at 1.5B (CI 0.02 to 0.24; -0.01 to 0.22 with another set of prompt splits) and near zero at 3B (-0.06 to 0.09). **[exploratory]**
- **The filed prediction that the edge grows with size failed.** The slope per tenfold size is -0.08 (CI -0.16 to 0.01) on equal panels and -0.02 (-0.19 to 0.16) on held-out hybrids, where the edges are 0.43, 0.27, 0.30 and 0.40. A second filed test, which models two benchmarks jointly, did pass (0.24, 0.31, 0.44 at 1.5B, 3B, 7B). Two cautions about 3B: on the metric filed first (fit on AdvBench, test on JailbreakBench) the edge is about zero, and the pooled metric behind the 0.30 was filed 41 minutes after that result was seen.
- The refusal map moves deeper from 1.5B to 7B: the depth reaching half of the map's weight goes 0.34, 0.43, 0.59, and the first-third share falls from 0.49 to 0.25. The 0.5B model does not fit the trend (0.40).
- Integrated gradients (IG) ranks modules like the map (Spearman 0.76 at 3B and 7B). With the same calibration, IG predicts new hybrids slightly better than the map at 1.5B, 3B and 7B (mean error lower by 0.004 to 0.011 of the parental gap, with every CI excluding zero). What the library measures beyond a single score per module is background dependence: installing a module and removing it give different answers.

### 4. Other families and other traits

- **Llama-3.1-8B** base x Instruct: refusal is more spread out (the map had no edge over dose at mid dose, -10%, CI -23% to 2%, while calibrated IG did, +12.7%, CI 1.7% to 22.3%); single installs from base sum to only 5% of the gap while removals sum to 37%, a strong difference between backgrounds.
- **SmolLM2-1.7B**: the parents differ too little in first-token refusal for a usable map (excluded by a parent screen).
- **Survey traits** (162 persona, AI-risk, Big Five and moral-foundation scales) in the 1.5B library: one general factor explains 74% of dose-partial variance; early Instruct layers damp the survey persona, and a hybrid with base layers 0 to 6 overshoots Instruct (126% of the gap).
- **Misalignment organisms at 7B and 8B** (paired aligned and misaligned checkpoints of Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct): weight-level mapping found compact hubs (Qwen L16/L17 value-projection column 2718; Llama L1 MLP down-projection column 2427), and reverting top-ranked weights changed some open-ended replies while magnitude-ranked weights did not. These ran with single greedy replies and a small parent gap (about 0.28 nats on the Llama trait), so they are exploratory.

### 5. Comparison with standard interpretability tools (1.5B)

Matched-size module sets chosen by the map, integrated gradients, single swaps, gradient x weight change and attribution patching were measured head to head. The map and IG perform alike at choosing modules; both beat single swaps and gradient x weight change in most tasks. Locus edits were more selective than late refusal-direction steering and SAE feature clamping at the settings run (8% refusal of plain harmless prompts at 75% harmful refusal, against 41% and 67%), but no more selective than other locus pickers or an early harmful-class activation vector.

The full per-experiment index, with numbers, files and filing status, is in [experiments/README.md](experiments/README.md).

---

### 6. Sampled replies: crosses match gradients (Dec 12 to 14)

Five experiments score traits from sampled replies (judged by Claude Haiku 5.5, or by a frozen reply classifier for refusal) rather than first-token log-odds, and race module sets chosen by the cross against gradient-based picks on held-out prompts.

- **Misalignment in cross-family hybrids** (experiment 13). The same misalignment deltas were placed in their own model and, through trained junctions, in a model of another family. Six-module sets chosen by the cross close 0.12 (pair A) and 0.25 (pair C) more of the trait gap than attributions computed in the donor's own model, and tie attributions computed in the hybrid. The gap is background dependence: a gradient taken in the model that actually reads the weights does as well as the cross. **[filed]**
- **Two misaligned fine-tunes crossed with each other** (experiment 14). Financial, medical and extreme-sports misalignment organisms of Qwen2.5-0.5B-Instruct **dilute** when mixed: mosaics are more aligned than their single-source halves predict (F x Med D = +6.1 alignment points, CI 5.1 to 7.2; every pair dilutes). The two changes sit in the same layers. Why they dilute was not tested: the two weight updates are weakly aligned (cosine +0.21) rather than opposed, and adding both in full gives a model more misaligned than either parent. **[filed]**
- **Interaction panel in the misaligned model's own body** (experiment 15). 4,096 genotypes over all 168 modules and 147,456 judged replies found no module pair interactions (0 of 14,028 pass FDR). The cross ties the best gradient on held-out reverts (0.107 vs 0.124 of the gap). The strong non-additivity seen with teacher-forced scores did not appear in judged replies. **[filed]**
- **Refusal at 1.5B** (experiment 16). Installing the cross's modules into the base model beat single-parent integrated gradients (0.476 vs 0.403 of the gap, +0.073, CI 0.046 to 0.101); removing them from Instruct lost to the best gradient method (0.208 vs 0.251, -0.043, CI -0.078 to -0.008). **[filed]** Gradients averaged over 64 random library hybrids reached 0.460 on installing, and the difference of +0.016 (CI -0.009 to 0.042) is not resolved; on removing they beat the cross (0.235 vs 0.208). **[exploratory]**
- **Refusal near the parents** (experiment 17). Two backcross panels moved about 8 modules from one parent into the other (2,048 genotypes, 98,304 labeled replies). Module effects there rank almost unrelated to the 50/50 library's (Spearman 0.17 and -0.16), so background dependence holds. Pairs that pass FDR do not replicate across prompt halves. The cross mapped on these genotypes did not beat gradients averaged over the same genotypes (0.175 vs 0.175 removing from Instruct) or the library cross (0.313 vs 0.336 installing into base). **[filed]**

Taken together: these traits show no reproducible interactions between pairs of modules, and no test has shown the cross beating gradients once gradients are taken in the right network or averaged over random hybrids. Two non-additive results in replies stand, both between large blocks: the dilution between two misaligned fine-tunes (experiment 14) and the early x late excess in refusal rate (section 2). What crossing measures that a single-network gradient does not is background dependence itself (experiment 13), not better point prediction.

### 7. Interaction terms near the base parent: no gradient or patching method recovers both levels (Dec 15 to 19)

![Interaction race in three families](figures/fig4_interaction_race_three_families.png)

- **Interaction race** (experiment 18). Designed pair and block panels (first-token refusal, 80 harmful requests; 20 modules, all singles and 190 pairs in three backgrounds, plus a 2 x 2 x 2 block design over early, later and remaining modules) in Qwen2.5-1.5B and, built for this test, Falcon3-1B and Llama-3.2-1B. Scored against second-order gradient methods (Integrated Hessians, path-mean Hessian, Hessian at the parent, gradient product) and exact pairwise activation patching. **[filed]**
- **Scored from the base parent, as filed, no method recovered both levels in any family, and which level failed changed by family.** **[filed]**
  - *Qwen: blocks yes, pairs no.* Integrated Hessians got the early x rest and shallow x deep block terms within a factor of two (-2.14 vs -2.92 measured; +1.69 vs +2.10) but ranked the 190 pair terms at Spearman 0.16.
  - *Falcon: pairs better, blocks no.* The path-mean Hessian passed the pair test (0.70) and Integrated Hessians just missed the 0.60 bar (0.58). The early x rest term (-1.63 measured, 95% CI -2.00 to -1.23) came out near zero from Integrated Hessians (-0.04) and with the wrong sign from the path-mean Hessian (+0.19). One method did get it within a factor of two: the Hessian taken at the Instruct parent (-1.63 vs -2.65 measured from that parent).
  - *Llama: pairs nearly, early x rest no.* Integrated Hessians and the path-mean Hessian just missed the pair bar (0.595 and 0.588). The early x rest term, positive in Llama (+1.76, CI 1.32 to 2.16) and negative in the other two families, came out negative from every gradient method (Integrated Hessians -4.08). Llama is the one family where only the crosses recover this term.
- **The claim is firm in Llama and softer in the other two.** The filed rule scores the base parent only, so we rescored every method from every parent. **[exploratory]**
  - *Llama:* no method passes from any parent, even with the cutoffs loosened.
  - *Qwen:* the claim holds for the base parent only. From the Instruct parent, Integrated Hessians got both block terms within a factor of two and ranked the pairs at Spearman 0.79. The filed rule left that parent out of the verdict because only 4 of its 190 pair terms are strong, and Integrated Hessians puts just 1 of those 4 in its top 4; the terms there are small (median 0.01 logits, against 0.09 from the base parent).
  - *Falcon:* from the Instruct parent, the Hessian ranked the pairs at 0.83, found 6 of the 10 strong ones and got early x rest within a factor of two. What it got clearly wrong is the shallow x deep term (-3.90 vs -0.38 measured), which is itself not distinguishable from zero. It also fails the redundant-module test, but at that parent the measured pairs fail it too.
- **Activation patching finds where pairs interact, not which way.** It ranks pairs by size (Spearman of magnitudes 0.65 Qwen, 0.77 Falcon, 0.60 Llama) but gets the sign right on only half of the strong pairs in Falcon and Llama; by the filed rule it is PARTIAL in Qwen and MISS in Falcon and Llama. **[filed]**
- **What this does and does not show.** The designed panel is the yardstick here, so it gets both levels right by construction; the result is about where the cheaper methods disagree with it. These are first-token scores near the parents, so they describe the response surface there and do not identify circuits. The Falcon shallow x deep term is small (-0.38, CI -0.89 to +0.12), so the Falcon block failure rests on the early x rest term. The gradient integrals are approximate: the block terms moved by up to 4 logits in Llama between 8 and 17 points and the filed accuracy check failed in Qwen, although an independent calculation supports the signs. **[exploratory]** In Qwen the Hessian along the base path matches the measured pairs near the base end (Spearman 0.85 to 0.93) and loses them mid-path, where Integrated Hessians puts most weight.

## Status and limitations

### Crossing independently trained models: skills kept through trained junctions

![Cross-family status](figures/fig3_cross_family_status.png)

- **Untrained cross-model hybrids keep their loss and lose their skills.** Across 21 to 23 models (including Mamba and RWKV), hybrids joined by a fitted rotation keep a median 0.93 to 0.94 of their parents' language-modeling performance on simple stories (TinyStories) and 0.62 on Wikipedia text (Wikitext). In a filed test of 102 hybrids from 17 same-tokenizer pairs, the median hybrid kept 0.00 of its recipient's arithmetic, 0.01 of capitals, 0.01 of copying and 0.19 of LAMBADA, even for seed twins of Pythia-160M. Only the 2 of 17 pairs that cross a base model with its own Instruct version kept their skills (panel A). Loss viability rides on what little survives the map (token identity and local statistics).
- **Trained junctions keep the skills (confirmed on held-out items).** The method keeps both parents frozen and trains only small junction layers where donor blocks enter and leave, using KL to the intact recipient on generic text with fact-recall streams. In a filed confirmation on items no earlier run had touched, hybrids with two or three donor blocks kept 0.744 (pair A, SmolLM2-360M-Instruct receiving blocks from a misaligned Qwen2.5-0.5B organism) and 0.869 (pair C, Qwen2.5-0.5B-Instruct receiving blocks from a misaligned Llama-3.2-1B organism) of the recipient's skills, passing the 0.70 bar (lowered from 0.80 on December 11; pair A misses the old bar). The average hides uneven losses: arithmetic and copying were nearly intact in both pairs, while pair A kept 0.36 of its capital-city recall and 0.66 of its passage completion (LAMBADA), and pair C 0.75 and 0.73. Capitals are only 36 items. The misaligned trait travels with the donor's weights: +0.68 nats against the same junctions carrying the donor's aligned twin in both pairs. What it does not show: the skills are carried by the junctions, not the donor (a trained no-donor bridge keeps about 0.06 more skill, and random donor weights do only about 0.03 worse than the real donor, a difference that is clear in pair A and unresolved in pair C); junctions shift the trait by up to 3.7 nats with the aligned twin's blocks and up to 6.2 nats with no donor at all, so the trait is read only as the twin contrast; and the reply-level contrast was not visible in the 24-question confirmation check (a 1,296-reply development check found -5.1 alignment points). An earlier random-weights control was a silent no-op under `transformers` 5 and was fixed before the confirmation was scored. See `experiments/12_cross_family_status/trained_junctions/confirm3/`.
- Code and Mac run outputs for both lines of work are in `experiments/12_cross_family_status/`.

### Limitations of the same-model results

- **Dose dominates.** In random-dose libraries most variance follows the fraction of fine-tuned modules. Per-module effects are estimated conditional on dose and are underpowered below about 5% of the parental gap with 400 hybrids.
- **Gradients match or beat the map.** Calibrated integrated gradients predicts new hybrids slightly better than the map at 1.5B, 3B and 7B, and gradients averaged over random hybrids came within the margin of error in the one held-out race the cross won (experiment 16). The library's distinct output is background dependence.
- **No module pairs found in replies.** Misalignment and refusal scored from sampled replies showed no reproducible module pair interactions in libraries of 2,048 to 4,096 hybrids (experiments 15 to 17). Those experiments tested pairs of modules. The one check of a whole-block term (experiment 16) had almost no power, so they neither confirm nor rule out the early x late block effect. The interaction terms that gradient methods fail to recover (experiment 18) are first-token terms near the parents.
- **Read-out matters.** Most traits in experiments 01 to 10 are first-token log-odds. Several interaction and context claims hold at the first token but not in generated replies, and results can depend on the scale (the early x late excess is clear as a rate and unresolved as log-odds in sampled replies); each claim in the experiment index names its read-out.
- **One family carries the strongest results.** The map's edge over dose is clear in Qwen2.5 (weak at 3B) and OLMo-2, unresolved in Falcon3 and not detected in Llama-3.1-8B.
- **Modules are predefined.** Locus counts depend on the chosen partition; there is no recombination within a module.
- **Filing is internal.** Predictions were hashed (SHA-256) before scoring by the AI agents running the work; they were not registered with an external time-stamping service.
- **AI-agent provenance.** Experiments were designed, run and analyzed by Claude agents directed by the repository owner; the December 7 to 8 runs on Llama-3.1-8B, SmolLM2-1.7B, the 7B and 8B misalignment organisms and the bridged block panels were run by Gemini and Codex agents and later re-checked. See [docs/PROVENANCE.md](docs/PROVENANCE.md).
- **Not included here:** runs on a university GPU cluster, the earlier cloud-only toy and 0.5B benches, and the tool-call and word-choice cross (cloud CPU).

---

## Related and concurrent work

**QLL, Quantitative Language Loci** (Vlatko Galic, [github.com/vlattko/qll](https://github.com/vlattko/qll), released December 11, 2026) started before this project. Its public commit log begins on November 29, with QTL scans over random mosaics on November 30; our first cross was on December 4 (Pacific time). QLL built recombinant mosaics of same-base checkpoints (Qwen2.5-0.5B and 1.5B, Gemma-2-2B, SmolLM2-1.7B), mapped RL reward and forgetting with permutation-based QTL scans at layer, block, head and neuron-chunk resolution, and tested causality by reciprocal transplantation. Same-base mosaic QTL mapping is therefore not new with this repository, and we claim no priority for it. What this repository adds and where the two differ is laid out in [docs/RELATED_WORK.md](docs/RELATED_WORK.md).

Other close work: aligned-into-base block transplants for refusal (Zong et al. 2026, arXiv 2608.11583), early x late base/tuned interaction (Zhou 2026, arXiv 2605.07284), learned base/instruct masks (Arora et al. 2026, arXiv 2609.25518), linear component models over random ablations (COAR; Shah, Ilyas and Madry 2024, arXiv 2404.11534), multi-perturbation Shapley analysis (Keinan et al. 2004), and the Plato's Key post (Hazy Research, November 25, 2026) that motivated the cross-family attempts.

---

## Repository layout

```
README.md                    this file
docs/VOCABULARY.md           terms used here and their combinatorial-mutagenesis analogues
docs/RELATED_WORK.md         QLL comparison and other prior work
docs/PROVENANCE.md           where each experiment ran, who ran it, filed predictions and hashes
docs/DATA.md                 what was left out (weights, prompt files, replies) and how to rebuild it
figures/                     README figures and the script that draws them
experiments/                 one folder per experiment, with code and small result files
  01_refusal_map_qwen1.5b
  02_scale_qwen3b_7b
  03_other_families_llama8b_smollm2
  04_interactions_epistasis
  05_context_effects_gxe
  06_shared_loci_pleiotropy
  07_mediation
  08_baselines_headtohead
  09_reply_level_validation
  10_survey_traits
  11_misalignment_organisms_7b_8b
  12_cross_family_status
  13_cross_family_misalignment_map
  14_misaligned_x_misaligned_cross
  15_own_background_interaction_panel
  16_judged_refusal_race_1p5b
  17_refusal_backcross_1p5b
  18_interaction_race_gradients_vs_crosses
```

Code is archived as it ran. Paths point at the original workspaces (`~/model-gwas-safetyloci`, `~/model-gwas-phylogeny` on the Mac and the project's shared folder) and need editing to rerun. Some code identifiers and filed prediction files keep older names (for example `build_genome`, `set_genome`, `xsynteny`); they were left unchanged so the recorded SHA-256 hashes of filed files still match. [docs/VOCABULARY.md](docs/VOCABULARY.md) maps those names to the terms used in this README.

## Reproducing

The engines need PyTorch with MPS (or CUDA/CPU) and Hugging Face `transformers`; parent models are public checkpoints downloaded from the Hugging Face Hub (`download.py` scripts in each experiment). The 1.5B library runs at about 9 s per hybrid for the full battery in fp16 on the M4 Pro; 7B uses a low-memory pair that keeps one parent resident and memory-maps the other (about 15 GB). Speed notes are in `experiments/02_scale_qwen3b_7b/code/fast/README.md`.

## License

Code, result files and documentation written for this repository are released under the [MIT License](LICENSE). Third-party material keeps its own terms and is not covered by it: the survey item files in `experiments/10_survey_traits/` contain persona and AI-risk statements from Anthropic's model-written evaluations (Perez et al. 2022, CC BY 4.0), IPIP Big Five items (public domain) and Moral Foundations Questionnaire items (copyright of their authors, taken from `github.com/abdulhaim/moral_foundations_llms`); benchmark prompts fetched by the builder scripts and the parent models are under their own licenses.
