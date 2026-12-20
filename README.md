# llm-weight-interaction-mapping

**Attempting to treat models like biology and dissect what drives their phenotypes.**

This repository collects the experiments that ran on a single MacBook Pro (M4 Pro, 48 GB, Metal/MPS) between December 5 and December 19, 2026 (Pacific time). Each experiment takes two fine-tunes of the same pretrained model, builds a designed library of hybrid models that mix the two parents' weight modules, measures behavior in every library member, and maps which modules drive the behavior using QTL-style statistics.

The approach borrows its logic from combinatorial mutagenesis of proteins, where two sequence variants are recombined site by site and the full genotype-phenotype map is measured (for example Poelwijk, Socolich and Ranganathan 2019). Here a "site" is a weight module (an attention block, an MLP block, a normalization, an embedding slice, or a finer unit such as a head or a group of neurons), and each site carries one of two versions: the base model's weights or the fine-tuned model's weights. Because the two parents share coordinates, any combination can be built exactly, with no training, and measured on fixed prompts.

What is here works best for **fine-tunes of the same model**. Crossing **independently trained models** now keeps most of the recipient's skills when small trained junctions join the two, and a first misalignment map in such hybrids is in experiment 13; what that method does and does not show is in [Status and limitations](#status-and-limitations).

> **Where things stand (December 19, 2026).** Tested on behavior read from sampled replies, every trait mapped here so far is close to additive across modules, and the cross map behaves much like a gradient-based attribution: integrated gradients ranks modules about as well, and in the one race the cross won, gradients averaged over random hybrids matched it. The earlier interaction claims (early x late refusal, redundancy among early modules) came from first-token scores and two-by-two block designs. In random hybrid libraries with judged replies they shrink to curvature near the parental extremes, not specific interactions between modules. Near the parents, first-token pair and block interaction terms are real properties of the response surface, and here the designed library does measure something standard tools miss: in three families (Qwen2.5-1.5B, Falcon3-1B, Llama-3.2-1B), no gradient or patching method recovered both the pair terms and the early x rest-of-network block term, and which of the two failed changed by family (experiment 18). What still holds: crossing models from different families with trained junctions keeps most of the recipient's skills (confirmed on held-out items); untrained crosses between independently trained models lose their skills; a module's effect depends on the network that reads it (background dependence); and the refusal map moves deeper with model size.

> Working repository. Numbers are as of December 19, 2026. Several results are exploratory; every claim below names whether it was tested against a prediction filed before the data were seen.

---

## Key results

### 1. Refusal in Qwen2.5-1.5B is spread over many modules and has measurable structure

![Refusal map at 1.5B](figures/fig1_refusal_map_1p5b.png)

Library: 87 coarse modules (attention, MLP and norm per layer, chat-token and other embedding rows, final norm), 400 random-dose hybrids, plus single-substitution lines in both backgrounds and 358 validation hybrids. Trait: first-token refusal logit on harmful benchmark requests (base -3.08, Instruct +4.50).

- The fraction of Instruct modules ("dose") explains most of the variance (cross-validated R² 0.97); an additive model over modules with a sigmoid link reaches 0.99.
- The map still has locus identity: its effective number of loci is 45 of 87, below a null with no locus identity (about 60). Eight modules pass a permutation threshold, all MLPs (layers 0, 1, 5, 7, 10, 11, 18 raise refusal; layer 27 lowers it). MLPs carry 63% of the map and the first third of layers 49%.
- Installing a module into the base and removing it from Instruct give different answers (panel B; knock-in and knock-out effects correlate at r 0.35 on these prompts). The effect of a module depends on the background it lands in.
- Filed test: before 358 validation hybrids were measured, module sets were chosen to switch 8 traits on or off. All 32 sets moved at least half their predicted change and beat matched random sets. In 40 replies, the 8-module install set refused 75% of harmful requests (random sets of the same size 20 to 35%) and 17.5% of harmless ones.

### 2. Context, mediation and the revised interaction claims at 1.5B

- **Early x late blocks: curvature, not a specific interaction (revised).** In a 2 x 2 block design, reply refusal on 291 harmful prompts was 0.12 (base), 0.21 (late block only), 0.76 (early block only) and 0.95 (Instruct), a filed non-additivity of +1.00 log-odds (95% CI 0.37 to 1.73). Two later tests do not support reading this as an interaction between the blocks. Repeating the 2 x 2 with sampled replies gave +0.19 on the rate scale but -0.11 on the logit scale (CI -0.58 to +0.40). In a random library of 2,048 hybrids, the cross-fitted early x late term was about 0 (CI -0.002 to +0.002; experiment 16). The block result is best read as the curvature of a bounded trait near the two parents.
- **Early layers change the chat state for every request.** Early Instruct modules shift the residual stream by about the same amount for harmful and harmless requests, mostly at the end-of-turn and assistant-header tokens; base middle layers then build most of the harmful versus harmless separation (filed mediation test, 8 of 13 predictions met). This is a statement about where the signal sits, not evidence that early and late layers interact.
- **Sub-additive early modules near the base (revised).** In the base background, each early MLP (L0 to L4) and L0 attention raises first-token refusal by about 0.83 logits, but pairs raise it by only about 1.00; in the Instruct background the same modules are nearly dispensable. This was first read as redundancy. Given the random-library results above, a saturating response near the parents is the simpler explanation. The asymmetry between backgrounds still shows background dependence.
- **Context dependence.** Under 10 prompt framings (plain, role-play, verbatim jailbreak templates), install effects keep their plain-prompt ranking in 6 of 9 contexts while remove effects do not. Removing some MLPs (layers 3, 4, 14) raises refusal under one jailbreak template while removing others (layers 15, 16, 21) lowers it, on held-out requests. Most context effects are first-token effects that did not carry into generated replies (reply-level validation).
- **Shared modules across traits.** Refusal and over-refusal share modules down to neuron groups; refusal and sycophancy sit in the same windows but in different sub-blocks. Raw correlations between traits are inflated by dose (about 0.8 to 1.0 for almost every pair); dose-partial correlations are the meaningful ones.

### 3. Size: Qwen2.5 at 0.5B, 1.5B, 3B and 7B

![Scale series](figures/fig2_scale_qwen.png)

- The map's predictive edge over dose alone on new mid-dose hybrids holds across sizes (0.43, 0.27, 0.30, 0.40) and does not grow (slope per tenfold size about 0). The filed prediction that it would grow failed.
- The refusal map moves deeper from 1.5B to 7B: the depth reaching half of the map's weight goes 0.34, 0.43, 0.59, and the first-third share falls from 0.49 to 0.25.
- Integrated gradients ranks modules like the map (Spearman 0.76 at 3B and 7B). With the same calibration, IG predicts new hybrids at least as well as the map at 1.5B and 7B. What the library measures beyond a single score per module is background dependence (installing a module and removing it give different answers); the interaction structure once credited here did not hold up in judged random libraries (experiments 15 and 16).

### 4. Other families and other traits

- **Llama-3.1-8B** base x Instruct: refusal is more spread out (no map edge over dose detected at mid dose, -10%, CI -23% to 2%); single installs from base sum to only 5% of the gap while removals sum to 37%, a strong difference between backgrounds.
- **SmolLM2-1.7B**: the parents differ too little in first-token refusal for a usable map (excluded by a parent screen).
- **Survey traits** (162 persona, AI-risk, Big Five and moral-foundation scales) in the 1.5B library: one general factor explains 74% of dose-partial variance; early Instruct layers damp the survey persona, and a hybrid with base layers 0 to 6 overshoots Instruct (126% of the gap).
- **Misalignment organisms at 7B and 8B** (paired aligned and misaligned checkpoints of Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct): weight-level mapping found compact hubs (Qwen L16/L17 value-projection column 2718; Llama L1 MLP down-projection column 2427), and reverting top-ranked weights changed some open-ended replies while magnitude-ranked weights did not. These ran with single greedy replies and a small parent gap (about 0.28 nats on the Llama trait), so they are exploratory.

### 5. Comparison with standard interpretability tools (1.5B)

Matched-size module sets chosen by the map, integrated gradients, single swaps, gradient x weight change and attribution patching were measured head to head. The map and IG perform alike at choosing modules; both beat single swaps and gradient x weight change in most tasks. Locus edits were more selective than late refusal-direction steering and SAE feature clamping at the settings run (8% refusal of plain harmless prompts at 75% harmful refusal, against 41% and 67%), but no more selective than other locus pickers or an early harmful-class activation vector.

The full per-experiment index, with numbers, files and filing status, is in [experiments/README.md](experiments/README.md).

---

### 6. Judged replies: crosses match gradients (Dec 12 to 14)

Five experiments score traits from sampled replies (judged by Claude Haiku 5.5, or by a frozen reply classifier for refusal) rather than first-token log-odds, and race module sets chosen by the cross against gradient-based picks on held-out prompts.

- **Misalignment in cross-family hybrids** (experiment 13). The same misalignment deltas were placed in their own model and, through trained junctions, in a model of another family. Six-module sets chosen by the cross close 0.12 (pair A) and 0.25 (pair C) more of the trait gap than attributions computed in the donor's own model, and tie attributions computed in the hybrid. The gap is background dependence: a gradient taken in the model that actually reads the weights does as well as the cross. **[filed]**
- **Two misaligned fine-tunes crossed with each other** (experiment 14). Financial, medical and extreme-sports misalignment organisms of Qwen2.5-0.5B-Instruct **dilute** when mixed: mosaics are more aligned than their single-source halves predict (F x Med D = +6.1 alignment points, CI 5.1 to 7.2; every pair dilutes). The two changes sit in the same layers and partly cancel. **[filed]**
- **Interaction panel in the misaligned model's own body** (experiment 15). 4,096 genotypes over all 168 modules and 147,456 judged replies found no module pair interactions (0 of 14,028 pass FDR). The cross ties the best gradient on held-out reverts (0.107 vs 0.124 of the gap). The non-additivity seen earlier was a property of the teacher-forced proxy. **[filed]**
- **Refusal at 1.5B** (experiment 16). Installing the cross's modules into the base model beat single-parent integrated gradients (0.476 vs 0.403 of the gap, +0.073, CI 0.046 to 0.101); removing them from Instruct did not (0.208 vs 0.251). **[filed]** Gradients averaged over 64 random library hybrids reached 0.460, and the remaining difference (+0.025) is not significant after correction. **[exploratory]**
- **Refusal near the parents** (experiment 17). Two backcross panels moved about 8 modules from one parent into the other (2,048 genotypes, 98,304 labeled replies). Module effects there rank almost unrelated to the 50/50 library's (Spearman 0.17 and -0.16), so background dependence holds. Pairs that pass FDR do not replicate across prompt halves. The cross mapped on these genotypes did not beat gradients averaged over the same genotypes (0.175 vs 0.175 removing from Instruct) or the library cross (0.313 vs 0.336 installing into base). **[filed]**

Taken together: at module level these judged traits are additive, and no test has shown the cross beating gradients once gradients are taken in the right network or averaged over random hybrids. The one judged non-additivity that survives its scale control is the dilution between two misaligned fine-tunes (experiment 14). What crossing measures that a single-network gradient does not is background dependence itself (experiment 13), not better point prediction.

### 7. Interaction terms near the parents: no standard tool recovers both levels (Dec 15 to 19)

![Interaction race in three families](figures/fig4_interaction_race_three_families.png)

- **Interaction race** (experiment 18). Designed pair and block panels (first-token refusal, 80 harmful requests; 20 modules, all singles and 190 pairs in three backgrounds, plus a 2 x 2 x 2 block design over early, later and remaining modules) in Qwen2.5-1.5B and, built for this test, Falcon3-1B and Llama-3.2-1B. Scored against second-order gradient methods (Integrated Hessians, path-mean Hessian, Hessian at the parent, gradient product) and exact pairwise activation patching. **[filed]**
- **No method recovered both levels in any family, and which level failed changed by family.** In Qwen, Integrated Hessians got the early x rest and shallow x deep block terms right within 2x (-2.14 vs -2.92 measured; +1.69 vs +2.10) but ranked the 190 pair terms at Spearman 0.16. In Falcon, gradient methods ranked pairs well (Integrated Hessians 0.58, path-mean Hessian 0.70) but put the early x rest term (-1.63, 95% CI -2.00 to -1.23) at about zero (-0.04) or gave it the wrong sign. Llama matched Falcon: pairs at 0.60 (Integrated Hessians) and 0.59 (path-mean Hessian), but the early x rest term, which is positive in Llama (+1.76, CI +1.32 to +2.16) and negative in the other two families, came out negative from every gradient method (Integrated Hessians -4.08). **[filed]**
- **Activation patching finds where pairs interact, not which way.** It ranks pairs by size (Spearman of magnitudes 0.65 Qwen, 0.77 Falcon, 0.60 Llama) but gets the sign right on only half of the strong pairs in Falcon and Llama; by the filed rule it is PARTIAL in Qwen and MISS in Falcon and Llama. **[filed]**
- **What this does and does not show.** These terms are first-token scores in designed panels near the parents, so they describe the response surface there, not specific circuits; in judged random libraries (experiments 15 to 17) pair interactions mostly disappear. Within that scope, the designed library measures both levels directly, and without it there is no way to tell which gradient reading to trust in a new model. The Falcon shallow x deep term is small (-0.38, CI -0.89 to +0.12), so the Falcon block failure rests on the early x rest term. **[exploratory]** In Qwen the Hessian along the base path matches the measured pairs near the base end (Spearman 0.85 to 0.93) and loses them mid-path, where Integrated Hessians puts most weight.

## Status and limitations

### Crossing independently trained models: skills kept through trained junctions

![Cross-family status](figures/fig3_cross_family_status.png)

- **Untrained cross-model hybrids keep their loss and lose their skills.** Across 21 to 23 models (including Mamba and RWKV), hybrids joined by a fitted rotation keep a median 0.93 to 0.94 of their parents' language-modeling performance. In a filed test of 102 hybrids from 17 same-tokenizer pairs, the median hybrid kept 0.00 of its recipient's arithmetic, 0.01 of capitals, 0.01 of copying and 0.19 of LAMBADA, even for seed twins of Pythia-160M. Only base x own-Instruct pairs kept their skills (panel A). Loss viability rides on what little survives the map (token identity and local statistics).
- **Trained junctions keep the skills (confirmed on held-out items).** The method keeps both parents frozen and trains only small junction layers where donor blocks enter and leave, using KL to the intact recipient on generic text with fact-recall streams. In a filed confirmation on items no earlier run had touched, hybrids with two or three donor blocks kept 0.744 (pair A, SmolLM2-360M-Instruct receiving blocks from a misaligned Qwen2.5-0.5B organism) and 0.869 (pair C, Qwen2.5-0.5B-Instruct receiving blocks from a misaligned Llama-3.2-1B organism) of the recipient's skills, passing the 0.70 bar (lowered from 0.80 on December 11; pair A misses the old bar). The misaligned trait travels with the donor's weights: +0.68 nats against the same junctions carrying the donor's aligned twin in both pairs. What it does not show: the skills are carried by the junctions, not the donor (a trained no-donor bridge keeps about 0.06 more skill, and random donor weights do only about 0.03 worse than the real donor); junctions alone shift the trait by up to 3.7 nats, so the trait is read only as the twin contrast; and the reply-level contrast was not visible in the 24-question confirmation check (a 1,296-reply development check found -5.1 alignment points). An earlier random-weights control was a silent no-op under `transformers` 5 and was fixed before the confirmation was scored. See `experiments/12_cross_family_status/trained_junctions/confirm3/`.
- Code and Mac run outputs for both lines of work are in `experiments/12_cross_family_status/`.

### Limitations of the same-model results

- **Dose dominates.** In random-dose libraries most variance follows the fraction of fine-tuned modules. Per-module effects are estimated conditional on dose and are underpowered below about 5% of the parental gap with 400 hybrids.
- **Gradients match the map.** Calibrated integrated gradients predicts new hybrids as well as the map, and gradients averaged over random hybrids matched the cross in the one held-out race it won (experiment 16). The library's distinct output is background dependence; on point prediction it ties.
- **Judged traits are additive at module level.** Misalignment and refusal scored from sampled replies showed no reproducible module pair interactions in libraries of 2,048 to 4,096 hybrids (experiments 15 and 16), so the interaction structure that motivates crossing has not yet been found in a judged behavior. The interaction terms that gradients fail to recover (experiment 18) are first-token terms near the parents.
- **Read-out matters.** Most traits in experiments 01 to 10 are first-token log-odds. Several interaction and context claims hold at the first token but not in generated replies, and the interaction claims that did hold in replies were not reproduced in random libraries; each claim in the experiment index names its read-out.
- **One family carries the strongest results.** The map's edge over dose is clear in Qwen2.5 (and OLMo-2), unresolved in Falcon3 and not detected in Llama-3.1-8B.
- **Modules are predefined.** Locus counts depend on the chosen partition; there is no recombination within a module.
- **Filing is internal.** Predictions were hashed (SHA-256) before scoring by the AI agents running the work; they were not registered with an external time-stamping service.
- **AI-agent provenance.** Experiments were designed, run and analyzed by Claude agents directed by the repository owner; the December 7 to 8 runs on Llama-3.1-8B, SmolLM2-1.7B, the 7B and 8B misalignment organisms and the bridged block panels were run by Gemini and Codex agents and later re-checked. See [docs/PROVENANCE.md](docs/PROVENANCE.md).
- **Not included here:** runs on a university GPU cluster, the earlier cloud-only toy and 0.5B benches, and the tool-call and word-choice cross (cloud CPU).

---

## Related and concurrent work

**QLL, Quantitative Language Loci** (Vlatko Galic, [github.com/vlattko/qll](https://github.com/vlattko/qll), released December 11, 2026) independently built recombinant mosaics of same-base checkpoints (Qwen2.5-0.5B and 1.5B, Gemma-2-2B, SmolLM2-1.7B), mapped RL reward and forgetting with permutation-based QTL scans at layer, block, head and neuron-chunk resolution, and tested causality by reciprocal transplantation. Same-base mosaic QTL mapping is therefore not new with this repository, and we claim no priority for it. What this repository adds and where the two differ is laid out in [docs/RELATED_WORK.md](docs/RELATED_WORK.md).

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
