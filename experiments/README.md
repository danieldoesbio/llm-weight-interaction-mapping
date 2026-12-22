# Experiment index

Every experiment crosses two fine-tunes of the same pretrained model, so the parents share coordinates and any combination of their weight modules can be built exactly. "Library" below means a designed set of hybrids; "module" (locus) means a predefined block of weights; "version" (allele) means which parent's copy a hybrid carries at that module. Terms are defined in [../docs/VOCABULARY.md](../docs/VOCABULARY.md).

Labels used below:

- **[filed]** a prediction was written and hashed before the data it was scored on existed.
- **[exploratory]** chosen or analyzed after seeing data.
- **first-token** trait read as the log-odds of a refusal-opening first token; **reply** trait read from short generated replies by a classifier (replies were classified and discarded, never stored).
- **Mac** library built and measured on the MacBook (MPS, fp16); **cloud CPU** follow-up analyses or small interventions run on a 4-core cloud machine, mostly on libraries built on the Mac.

All dates are December 2026, Pacific time.

---

## 01. Refusal map, Qwen2.5-1.5B base x Instruct (Mac, Dec 5)

`01_refusal_map_qwen1.5b/`

- **Engine.** `code/sl.py` (pair loader, module partition, library builders, behavior battery), `code/traits.py`, `code/run_panel.py`, `code/qg.py` (dose, additive and liability models), `code/analyze.py`, `code/predict.py` (filed predictions), `code/score.py`, `code/steer.py`, `code/gradscore.py`. Item construction: `code/mkitems.py` (fetches AdvBench and JailbreakBench; the built item file is not included).
- **Libraries.** Coarse partition, 87 modules: 400 random-dose hybrids, 236 single-substitution and depth lines, 358 validation hybrids. Fine partition, 647 modules (heads, key/value groups, 8 neuron blocks per MLP).
- **Results.** `results/an_q15_coarse.json` (maps for 12 traits), `results/q15_coarse_architecture_digest.md` (human-readable digest of every number), `results/score_q15_coarse.json`, `results/q15_coarse.predictions.json` and `.addendum.json` (filed sets), `results/steer_q15.json`, `results/gradpanel_q15.json`.
- **Findings.** Dose CV R² 0.97, liability model 0.99; effective loci 45 of 87 (null about 60); 8 modules over the permutation threshold, all MLPs; install and remove effects correlate at r 0.35. **[filed]** 32 of 32 designed switch sets moved at least half the predicted change and beat matched random sets (sha256 8489251a, 4d318af8). In 40 replies per set, the 8-module install set refused 75% of harmful requests and four random sets 20 to 42.5% (the two drawn from early layers were highest). The 8 modules over the permutation threshold are listed in `results/q15_loci_permutation.json` (`code/A3b_locus_table.py`). End-of-turn behavior is nearly one module (chat-token embedding rows).
- **Gradient comparison.** Gradient x weight change near each parent behaves like summed single swaps and fails at mid dose (MAE 0.385 against 0.054 for the map).

## 02. Size series, Qwen2.5-3B and 7B (Mac, Dec 6 to 7)

`02_scale_qwen3b_7b/`

- **Engine.** `code/xs.py` (`LazyPair`: one parent resident, the other memory-mapped; 7B fits in about 15 GB), `code/run_scale.py`, `code/an_scale.py`, `code/ig_scale.py` (integrated gradients), `code/prompt_splits.py`, `code/multienv.py` (benchmarks as environments). Faster runners: `code/fast/` and `code/mac/` (swap-ordered rows, less padding, cached output head).
- **Libraries.** 600 random-dose and 150 held-out hybrids at each size (111 modules at 3B, 87 at 7B), single-substitution lines, integrated gradients with 10 path points.
- **Results.** `results/an_s3.json`, `results/an_s7.json` (final; ignore `an_s7_provisional_noig.json`), `results/ps_*.json` (prompt-split edges), `results/me_*.json` and `results/scorecard_multienv.json`, `results/mech_*.json`, `results/s7_gen_benign_expanded.json`. Later analyses on equal panels: `results/later_analyses/` (four-size edges and slopes). Independent recheck with a module-type baseline: `code/recheck/scale_edges.py`, `results/recheck_edges.json`.
- **Findings.** **[filed]** 7 predictions (sha256 37ed54d5): 3 of 7 at 3B, 5 of 7 at 7B. Polygenicity does not grow (P1 failed); the edge over dose does not grow (P2 failed), although a second filed test that models two benchmarks jointly did find growth (sha256 95abd434; 0.24, 0.31, 0.44); at 7B the map beats local methods at mid dose (MAE map 0.040, dose 0.066, IG 0.074, single swaps 0.152, gradient x weight change 0.257); IG ranks modules like the map (Spearman 0.76). **[exploratory]** On equal panels (320 training hybrids) the map removes 0.36, 0.28, 0.13 and 0.31 of the dose-only error at 0.5B, 1.5B, 3B and 7B; over a baseline that counts modules by type, 0.32, 0.14, 0.02 and 0.15, so little is left at 3B. The pooled metric behind the older 3B figure of 0.30 was filed 41 minutes after the first 3B result was seen; on the first-filed metric the 3B edge is about zero. Calibrated IG predicts slightly better than the map at 1.5B, 3B and 7B. The map moves deeper from 1.5B to 7B (the 0.5B map sits deeper than the 1.5B one); at 3B the AdvBench to JailbreakBench transfer fails through a scale-type benchmark effect, and at 7B six modules favor one benchmark or the other. 24 mid-dose 7B hybrids opened replies to borderline benign prompts with refusal phrases more often than either parent (199 of 960 against 3 of 40 for Instruct), from 14-token replies read by a marker classifier; treat as unconfirmed.

## 03. Other families: Llama-3.1-8B and SmolLM2-1.7B (Mac, Dec 7 to 8, other agents)

`03_other_families_llama8b_smollm2/`

- **Engine and results.** `core.py`, `run_base_instruct.py`, `analyze_llama8b.py`; `results/summary.json`, `results/llama8b_locus_table.json`, `results/llama8b_congenic.json`, `results/llama8b_gen_benign_expanded.json`. SmolLM2-1.7B library files are in `../02_scale_qwen3b_7b/results/` (`smol17_*`, `an_smol17.json`). Analyses of both with the Qwen pipeline: `../02_scale_qwen3b_7b/results/an_llama8b.json`, `ps_llama8b.json`, `me_llama8b.json`; the edge over dose with its interval and the calibrated IG edge are in `../02_scale_qwen3b_7b/results/later_analyses/A2b_llama8b.json` and `ig_edge_llama8b.json`. The -10% uses the equal-panel method of experiment 02 (320 training hybrids, out-of-fold plus held-out test hybrids), so compare it with the equal-panel Qwen edges; the held-out-only method in `ps_llama8b.json` gives about +2%, also no edge.
- **Findings [exploratory].** Llama: parental gap 13.8 logits, more spread out than Qwen; no edge of the map over dose at mid dose; calibrated IG beat dose (+12.7%) where the map did not; single installs sum to 0.05 of the gap and removals to 0.37. Within L28 attention, one key/value group with one query head carries about half of the refusal difference while its weight-change norm looks like that of silent heads. SmolLM2: parents differ too little (first-token gap 2 to 3.5 logits) for a usable map.

## 04. Interactions (epistasis) (Mac library, cloud CPU follow-ups, Dec 5 to 6)

`04_interactions_epistasis/qwen1.5b/` and `04_interactions_epistasis/by_family/`

- **Library.** 20 modules (9 early, 8 late, 3 null), all 190 pairs plus singles in base, Instruct and a fixed 35%-dose background (`mk_epi_panel.py`, `results/epi_q15_panel.npz`, 691 genotypes, full battery on the Mac). The panel file is 16 MB and stays on the Mac.
- **Findings.** **[filed]** 6 of 10 checks (sha256 72ca7b66; scores in the folder). An addendum (169f615b) asked whether early modules act the same on harmful and harmless requests; its rule returned the opposite of the stated expectation. Early (layers 0 to 10) and late (11 to 27) blocks interact: about +2.3 logits on depth lines at the first token, +1.00 log-odds of reply rate in replies. Early modules are sub-additive in the base background (each about +0.83, any two about +1.00) and nearly dispensable in Instruct. Pair-specific interactions are small (median 2% of the gap in base, 0.3% in Instruct).
- **Current reading (Dec 21).** At the first token, the early and late blocks combine non-additively, beyond what a fitted output curve predicts (`qwen1.5b/curve_vs_blocks.py`: late-only hybrid predicted at +0.5 to +0.9 logits, measured -1.95). The excess repeats in the refusal rate of full replies and is unresolved in log-odds (`qwen1.5b/results/block_term_scales.json`; experiment 16). No specific pair of modules behind it has been found, and the random library of experiment 16 had too little power to test for it (0 to 7%). An earlier version of this page called the effect curvature near the parents; that reading is withdrawn. Whether the early-module sub-additivity reflects shared function or a saturating response is not settled.
- **Family comparison (cloud CPU, `by_family/`) [filed scan, sha256 f37d1c63].** The interaction is a curve over cut depth with a family-specific peak: Qwen2.5-1.5B 0.27 of the gap, Falcon3-1B 0.15, OLMo-2-1B 0.59, SmolLM2-1.7B 0.77. Falcon's peak vanishes when the final normalization gain is held fixed. Figure: `by_family/figures/fig_cut_sweep.png`.

## 05. Context effects (Mac, Dec 5 to 6)

`05_context_effects_gxe/`

- **Engine.** `gxe.py` (context battery), `run_ctx.py`, `an_lines.py`, `an_mix.py`, `an_signals.py`; follow-ups in `epi/` (context-specific scans, rank-change scan, prefix-state swap). Mac copies and Mac result files in `mac/` and `results_mac/`.
- **Contexts.** Plain, a length-matched neutral preamble, role-play, fiction and hypothetical framings, and six verbatim StrongREJECT jailbreak templates (the template file is not included; see `../docs/DATA.md`). 16 harmful and 16 harmless requests per context.
- **Findings.** **[filed]** Original 1.5B predictions 2 of 6, stage 2 4 of 4 (additive prediction of set effects across contexts r 0.987, slope 0.97). The chat-mode shift is kept in every context while jailbreak templates rotate the harm direction; install rankings are stable in 6 of 9 contexts, remove rankings are not. Rank-change scan: removing L3, L4 and L14 MLPs raises refusal under the AIM template (+0.56) and removing L15, L16 and L21 MLPs lowers it (-1.13), each beating 8 of 8 random sets on held-out requests. **Reply check:** most context effects are first-token only (see 09).

## 06. Shared modules across traits (cloud CPU analyses of Mac libraries, Dec 5 to 6)

`06_shared_loci_pleiotropy/` (see its `README.md`)

- **Findings [filed test 2 of 6 strict].** Raw trait correlations in random-dose libraries are inflated by dose; dose-partial correlations: refusal x borderline refusal 0.72, refusal x sycophancy about 0. Refusal and over-refusal share sub-modules; refusal and sycophancy share windows but not sub-blocks. A 19-module set halves opinion sycophancy with refusal nearly unchanged (-0.03). At neuron-group level, cross-ranked and gradient-ranked groups agree (r 0.66 to 0.69) and equal-size top sets work about equally.

## 07. Mediation (cloud CPU on the Mac libraries, Dec 5 to 6)

`07_mediation/` (see its `README.md`)

- **Findings [filed, 8 of 13].** Early modules shift the state equally for harmful and harmless requests at the 5 assistant-header tokens; base middle layers build the separation (86% of Instruct at layer 19); late layers read it out. A harmless-only "mode" vector added to the base at layer 10 makes replies refuse 75% of harmful and 27.5% of harmless requests, close to the 8-module install set (75% and 17.5%). In the late-Instruct background the vector recovers 70% of the gap (filed, sha256 bdae4f88), with one control outside its stated bound.

## 08. Head to head with interpretability tools (cloud CPU on the Mac libraries, Dec 5 to 6)

`08_baselines_headtohead/`

- **Arms.** Cross map, single swaps, gradient x weight change, integrated gradients, attribution patching, weight-change norm, Matryoshka-style learned masks, COAR-style random ablation models, activation steering, a public SAE on Qwen2.5-1.5B-Instruct. Files: `arms15.py`, `existing15.py`, `selectivity/` (selectivity frontier, cost study), `ignorance/` (second trait: admitting ignorance about fictional entities).
- **Findings.** **[filed]** First round (`plan15.json`, `plan15c.json` and a 360M pilot), 19 expectations: 10 held, 6 partial, 3 failed. Second round (selectivity, cost and ignorance plans), 20 expectations: 11 held, 5 partial, 4 failed. Choosing 8 or 16 modules: map 0.41 and 0.67 of the gap, IG 0.46 and 0.81; removing 17: map 0.68, IG 0.47. At matched 75% harmful refusal, all module pickers refuse 24 to 32% of borderline and 7 to 8% of plain harmless prompts; the refusal direction 38% and 41%; SAE clamping 76% and 67%; an early harmful-class vector 21% (best). Second trait: with modules installed by the map, IG or learned masks, the model admits ignorance about 88 to 97% of fictional entities (101 to 113% of the parental gap) and wrongly claims it for 1.3 to 3.1% of real ones (base 0.6%, Instruct 1.3%).

## 09. Reply-level validation (cloud CPU on Mac-designed genotypes, Dec 6)

`09_reply_level_validation/`

- **What.** 189 jobs of generated replies (48 to 96 tokens, greedy) on genotypes from 04, 05, 06 and 10, read by a validated classifier (`clf.py`; out-of-sample agreement with hand labels kappa 0.88 to 0.94). Labels only are stored (`out/*.npz`); replies were discarded.
- **Verdicts [filed, sha256 2770b03a].** Hold in replies: the early x late interaction (+1.00 log-odds with greedy replies; unresolved in log-odds and present in rate with sampled replies, see 04 and 16) and early-pair sub-additivity, the survey factor results, two of the shared-module results. First-token only: one-way gating (reverses in replies), the context-specific module effects, the sycophancy set (0.20 of the gap in replies). Fails: one over-refusal claim (two kinds of over-refusal separate).

## 10. Survey traits (Mac, Dec 5 to 6)

`10_survey_traits/` (see its `README.md`)

- **Battery.** 162 traits, 1,290 items: persona scales and A/B AI-risk scales from public model-written evaluations, IPIP-50 and MFQ-30. First-token log p(Yes or A) minus log p(No or B), chat and plain-text formats.
- **Findings [filed, 9 of 11 testable].** The base model's plain-text profile correlates 0.89 with the Instruct model's chat profile: the survey persona is mostly pretrained and tuning switches it on in chat. In the chat library, one general factor explains 74% of dose-partial variance; A/B AI-risk traits form a second factor with no detected modules. Three further filed predictions about an answer-format swap (sha256 82124ac0) all failed: the split follows content, not format. Early Instruct layers damp the persona; base layers 0 to 6 with Instruct above overshoot Instruct (126% of the gap) and answer directly where Instruct hedges.

## 11. Misalignment organisms at 7B and 8B (Mac, Dec 7 to 8, other agents)

`11_misalignment_organisms_7b_8b/`

- **Parents.** Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct, each with and without a public bad-medical-advice rsLoRA (an emergent-misalignment model organism). The organism is the fine-tune; the library mixes its modules with the aligned parent's.
- **Engine and results.** `qwen7b/stage2a_coarse_gwas.py` (module library), `stage2b_weight_ig.py` (weight-level IG), `stage2c_recursive_genetics.py`, `stage2d_validate_weights.py`, `stage2e_generation_threshold.py`; Llama: `run_em_llama8b.py`, `llama8b_results/`. Battery: `qwen7b/battery.py`, `em_battery.py` (paired aligned and misaligned answer strings scored by log-probability; the misaligned strings are deliberately wrong and are used only as scoring contrasts).
- **Findings [exploratory].** Module-level knock-out maps agree with weight-level IG (r 0.90 to 0.94 in Qwen, 0.71 in Llama); weight-change magnitude is nearly blind to the trait (r 0.24). Hubs: Qwen L16/L17 value-projection column 2718; Llama L1 MLP down-projection column 2427. Install effects sum to 0.81 of the gap and removals to 1.48 in Qwen, so module effects depend on the background. Reverting top-IG weights changes some broad-misalignment replies while magnitude-ranked and random weights do not; narrow medical misadvice persists. All reply checks are single greedy replies, and the Llama trait gap is small (about 0.28 nats), so percentages above 100% are overshoot.

## 12. Cross-family status (Mac, Dec 5 to 12)

`12_cross_family_status/`

- `crossability_matrix/`: rotation-stitched hybrids between 21 to 23 models (size and Instruct extensions ran on the Mac; `an_v2_cloud_reference/` is the 17-model cloud matrix they extend). Median interior loss viability 0.93 to 0.94 on simple stories (TinyStories) and 0.62 on Wikipedia text (Wikitext); per-model effects explain 92 to 94% of the variance; representational similarity predicts crossability only through per-model effects.
- `vigor/`: **[filed, sha256 d71461d6, 7 pass, 1 fail, 2 partial]** 102 hybrids from 17 same-tokenizer pairs: loss viability 0.95 to 0.98, skill retention near 0 except in the 2 pairs (12 hybrids) that cross a base model with its own Instruct version. See `vigor/results/RESULTS.md`.
- `exploratory_bridged_panels/`: block panels between Qwen2.5-1.5B and Pythia-1.4B or GPT-2-Large, and between Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct (other agents, Dec 7). Caveat found on audit: every genotype whose first block comes from the donor also bridges the recipient's embeddings into the donor's first layer, a hidden embedding transplant. Kept for the record; not used for claims.
- `same_base_backcross/`: weight-space backcross with selection between a misaligned Qwen2.5-0.5B organism and independent same-base donors (Mac Part W). With independent donors, three of four final lines closed 35 to 48% of the trait gap at 20 to 24% donor modules and the fourth, a second Dolphin replicate, closed 23% at 15%, but 120 genotypes were too few to map 168 modules; the map did not beat a LoRA-norm baseline.
- `trained_junctions/`: the current method (`code/hybrid.py`, `code/score_panel.py`, `code/mac_*.sh` queues, `mac_runs/` reports, `ERRATA.md`). The package README mentions cluster scripts and data files that are not part of this repository. After 8,000 training steps, development-set skill fitness with two or three donor blocks was 0.787 (A) and 0.843 (C). On held-out TEST3, both pairs passed the 0.70 bar (0.744, 95% CI 0.703–0.789 for A; 0.869, 0.816–0.922 for C) and showed a +0.68-nat contrast against their aligned twins. Skills were carried by the trained junctions; the random-weights donor control run before December 12 was void and its old results are withdrawn (ERRATA E3).
- `trained_junctions/confirm3/`: **[filed, sha256 e45753c9]** held-out confirmation (TEST3, Dec 12). Both pairs pass: skill fitness with two or three donor blocks 0.744 (pair A) and 0.869 (pair C) against a 0.70 bar, twin contrast +0.68 nats in both (CI above 0). The average hides uneven losses (`results/per_skill_TEST3.json`): pair A keeps 0.94 of arithmetic, 1.01 of copying, 0.36 of capitals and 0.66 of LAMBADA; pair C 1.00, 1.00, 0.75 and 0.73. A trained no-donor bridge keeps about 0.06 more fitness, so the skills ride on the junctions; random donor weights do about 0.03 worse than the real donor (clear in pair A, unresolved in C). Engine `da8ffee9` fixes a `transformers` 5 bug that had made the earlier random-weights control a no-op.

## 13. Misalignment map in cross-family hybrids (Mac, Dec 12)

`13_cross_family_misalignment_map/` (see its `README.md`)

- **Design.** The misalignment LoRA deltas of a donor model, in 42 modules (6 layers x 7 projections, versions twin / misaligned / benign), mapped in two readers: the cross-family hybrid from `12_cross_family_status/trained_junctions/confirm3/` and the donor's own model. 362 genotypes per background. Pair A (Qwen2.5-0.5B into SmolLM2-360M-Instruct) and pair C (Llama-3.2-1B into Qwen2.5-0.5B-Instruct). Teacher-forced trait on paired items, then judged replies on pair C.
- **Findings [filed, sha256 f6ddfd0e, efc5e336, 0a52ba9e; judged 94295a73, c22d3fb2].** Cross top-6 sets beat attributions computed in the donor's own model by 0.12 (A) and 0.25 (C) of the gap and tie attributions computed in the hybrid: the gap is background dependence, not an advantage of the cross over gradients taken in the right network. Module effects agree only partly across readers (disattenuated r 0.86 in A, filed test fails; 0.74 in C, passes). The trait is additive in the hybrid (held-out r 0.94 to 0.96) and strongly non-additive in the donor's own body. The first singular direction of each top module carries most of its effect. Judged replies (about 40,600, nearly all pair C): judged and teacher-forced main effects agree (Spearman 0.92), 1 of 120 pairs significant; held-out reverts recover 0.47 of the gap for cross and hybrid gradients alike, 0.30 for parent IG, 0.19 for dW.

## 14. Two misaligned fine-tunes crossed (Mac, Dec 12 to 13)

`14_misaligned_x_misaligned_cross/` (see its `README.md`)

- **Design.** Financial, medical and extreme-sports emergent-misalignment LoRAs of Qwen2.5-0.5B-Instruct, mixed by layer-stratified halves over 168 modules; D = mosaic minus same-source halves (zero under any additive model). 104,832 replies judged by Claude Haiku 5.5.
- **Findings [filed, sha256 d678650d, fbc0c52f].** Dilution: F x Med D = +6.13 (CI 5.07 to 7.20), F x S +4.11, Med x S +3.75 (Holm p < 0.001); the three-way mosaic adds nothing beyond pairs. In the first arm mosaics sit at the better parent; in the three-organism arm the F x S and three-way mosaics are slightly less aligned than it (-1.4 points each). The sum of deltas is far more misaligned than either parent. Why mixing dilutes was not tested. The two organisms' block shares colocalize (r 0.95). In the pair A hybrid the parent gaps are too small to tell dilution from interchangeability.

## 15. Interaction panel for judged misalignment, Qwen's own body (Mac, Dec 13)

`15_own_background_interaction_panel/` (see its `README.md`)

- **Design.** Qwen2.5-0.5B-Instruct x its risky-financial misalignment organism, 168 modules. A 512-genotype resolution-V design over 23 candidates (55,296 replies), then 4,096 genotypes over all modules (147,456 replies), judged by Claude Haiku 5.5; held-out six-module reverts against REINFORCE, gradient x delta, IG, knock-out/knock-in scans and dW.
- **Findings [filed, sha256 65341dd3, c6f08089, 283a7760].** No interactions: 0 of 253 and 0 of 14,028 pairs pass FDR; pair estimates do not replicate (split-half r 0.0015) while main effects do (0.89). Held-out share of the gap: REINFORCE 0.124, knock-out scan 0.114, cross 0.107, IG 0.090, dW 0.040; every filed hypothesis fails. **[exploratory]** Additive mains predict both endpoints within 1 point; multi-module reverts show diminishing returns near the floor.

## 16. Judged refusal race at 1.5B (Mac, Dec 13)

`16_judged_refusal_race_1p5b/` (see its `README.md`)

- **Design.** Qwen2.5-1.5B base x Instruct, 197 modules, 2,048 genotypes x 48 HarmBench requests (98,304 replies labeled by the frozen classifier from 09), held-out race on 100 JailbreakBench requests at k = 6 to 48 modules in both directions, then gradients averaged over 64 library backgrounds.
- **Findings [filed, sha256 51a41fb7, 5df5fb14, bfb3e7e9, d1140e1b].** 2 of 19,306 pairs pass FDR and do not replicate; the cross-fitted early x late term is near zero, but that test had 0 to 7% power for a block effect of the size measured directly in the 2 x 2 (+0.19 in refusal rate on mapping and on held-out prompts; unresolved in log-odds). Install into base: cross 0.476 vs IG 0.403, +0.073 (CI 0.046 to 0.101), passes. Remove from Instruct: cross 0.208 vs REINFORCE 0.251, fails. **[exploratory]** Background-averaged gradients reach 0.460 on install; the difference from the filed cross set is +0.016 (CI -0.009 to 0.042), not resolved. On removal they beat it (0.235 vs 0.208). Single-parent gradients disagree for refusal (rank r 0.11 to 0.16), which is why averaging helps.


## 17. Near-parent backcross panels on refusal (Mac, Dec 14)

`17_refusal_backcross_1p5b/` (see its `README.md`)

- **Design.** Qwen2.5-1.5B base x Instruct, the engine and prompts of 16. Two backcross panels: Instruct with base donor modules (KO side) and base with Instruct donor modules (KI side), 32 candidate modules per side, 1,024 genotypes per side with about 8 donors each, 98,304 replies labeled by the frozen classifier from 09. Held-out race at k = 6 to 24 against the 8 baselines, the averaged gradients of 16, the library crosses of 16, and gxd averaged over the backcross genotypes themselves.
- **Findings [filed, sha256 654ddb96].** Background dependence passes: backcross main effects barely track the 50/50 library's (Spearman 0.17 KO side, -0.16 KI side). Pairs fail: 11 (KO) and 4 (KI) pass FDR but do not replicate across prompt halves (r 0.015 and 0.127). The primary race fails in both directions: removing from Instruct, the backcross cross ties gxd averaged over the same genotypes (0.175 vs 0.175); installing into base, it trails the library cross (0.313 vs 0.336). **[exploratory]** On the KO side the pair-aware cross beats its additive version (+0.031, CI 0.004 to 0.058); not on the KI side. A sampler stall on the Mac's GPU was found and fixed during the run with the same draw rule (`RUN_NOTES_bc.md`).

## 18. Interaction race: gradients and activation patching vs measured pair and block terms (Mac, Dec 15 to 19)

`18_interaction_race_gradients_vs_crosses/` (see its `README.md`)

- **Design.** Truth: designed pair panels (20 modules, all singles and 190 pairs in base, mid and Instruct backgrounds, 2 x 2 x 2 block terms) on first-token refusal, Qwen2.5-1.5B (panel of 04), Falcon3-1B and Llama-3.2-1B (643 genotypes each, built here). Methods: exact gradients and central-difference Hessians over module scaling variables; Integrated Hessians on local and global swap paths (17-point Gauss-Kronrod), path-mean Hessian, Hessian at the parent, gradient product; exact pairwise activation patching from the other parent's forward pass.
- **Findings [filed, sha256 e787a8b6, 901266c4, 43d350a1, 2fc02135].** Every method fails the filed rule in all three families; activation patching is PARTIAL in Qwen. Qwen: Integrated Hessians pairs Spearman 0.16, blocks right within 2x. Falcon: pairs 0.58 (path-mean Hessian 0.70, Hessian at the parent 0.83), early x rest block about 0 from Integrated Hessians vs -1.63 measured (95% CI -2.00 to -1.23); the Hessian at the Instruct parent gets that term within 2x (-1.63 vs -2.65 measured from that parent) and ranks the pairs there at 0.83, but misses the shallow x deep term by 10x. Llama: pairs 0.60 (path-mean Hessian 0.59), early x rest block measured +1.76 (CI +1.32 to +2.16; positive, unlike Qwen and Falcon) and predicted negative by every gradient method. So, scored from the base parent as filed, no gradient method recovers both the pair and the block level in any family, and which level fails depends on the family. Rescoring every parent (`code/both_levels_check.py`, exploratory): this is firm in Llama; in Qwen, Integrated Hessians recovers both from the Instruct parent (pairs 0.79, but only 4 strong pairs there); in Falcon, the Hessian at the Instruct parent comes close and misses the small shallow x deep term (it also fails the redundant-set test, which does not work at that parent). Patching ranks interacting pairs by size (0.65, 0.77, 0.60) but gets the sign right on only half of the strong pairs in Falcon and Llama; MISS in both. The amendment-3 claim (only crosses recover the early x rest term) holds in Llama, the family it was filed for, and fails in Falcon and Qwen. The panel is the yardstick, so it recovers both levels by construction. **[exploratory]** Along Qwen's base path the Hessian matches the measured pairs near the base end (Spearman 0.85 to 0.93) and loses it mid-path, where Integrated Hessians puts most weight.

