# llm-weight-interaction-mapping

**Attempting to treat models like biology and dissect what drives their phenotypes.**

This repository collects the experiments that ran on a single MacBook Pro (M4 Pro, 48 GB, Metal/MPS) between December 5 and December 11, 2026 (Pacific time). Each experiment takes two fine-tunes of the same pretrained model, builds a designed library of hybrid models that mix the two parents' weight modules, measures behavior in every library member, and maps which modules drive the behavior using QTL-style statistics.

The approach borrows its logic from combinatorial mutagenesis of proteins, where two sequence variants are recombined site by site and the full genotype-phenotype map is measured (for example Poelwijk, Socolich and Ranganathan 2019). Here a "site" is a weight module (an attention block, an MLP block, a normalization, an embedding slice, or a finer unit such as a head or a group of neurons), and each site carries one of two versions: the base model's weights or the fine-tuned model's weights. Because the two parents share coordinates, any combination can be built exactly, with no training, and measured on fixed prompts.

What is here works for **fine-tunes of the same model**. Crossing **independently trained models** does not work yet; the current status of that effort is in [Status and limitations](#status-and-limitations).

> Working repository. Numbers are as of December 11, 2026. Several results are exploratory; every claim below names whether it was tested against a prediction filed before the data were seen.

---

## Key results

### 1. Refusal in Qwen2.5-1.5B is spread over many modules and has measurable structure

![Refusal map at 1.5B](figures/fig1_refusal_map_1p5b.png)

Library: 87 coarse modules (attention, MLP and norm per layer, chat-token and other embedding rows, final norm), 400 random-dose hybrids, plus single-substitution lines in both backgrounds and 358 validation hybrids. Trait: first-token refusal logit on harmful benchmark requests (base -3.08, Instruct +4.50).

- The fraction of Instruct modules ("dose") explains most of the variance (cross-validated R² 0.97); an additive model over modules with a sigmoid link reaches 0.99.
- The map still has locus identity: its effective number of loci is 45 of 87, below a null with no locus identity (about 60). Eight modules pass a permutation threshold, all MLPs (layers 0, 1, 5, 7, 10, 11, 18 raise refusal; layer 27 lowers it). MLPs carry 63% of the map and the first third of layers 49%.
- Installing a module into the base and removing it from Instruct give different answers (panel B; knock-in and knock-out effects correlate at r 0.35 on these prompts). The effect of a module depends on the background it lands in.
- Filed test: before 358 validation hybrids were measured, module sets were chosen to switch 8 traits on or off. All 32 sets moved at least half their predicted change and beat matched random sets. In 40 replies, the 8-module install set refused 75% of harmful requests (random sets of the same size 20 to 35%) and 17.5% of harmless ones.

### 2. Interactions, context and mediation at 1.5B

- **Early x late interaction.** Instruct layers 0 to 10 and layers 11 to 27 interact. In a 2 x 2 block design, reply refusal on 291 harmful prompts was 0.12 (base), 0.21 (late block only), 0.76 (early block only) and 0.95 (Instruct): an interaction of +1.00 log-odds of reply rate (95% CI 0.37 to 1.73), filed before measurement.
- **The early layers act as a gate.** Early Instruct modules shift the residual stream by about the same amount for harmful and harmless requests, mostly at the end-of-turn and assistant-header tokens; base middle layers then build most of the harmful versus harmless separation (filed mediation test, 8 of 13 predictions met).
- **Redundancy.** In the base background, each early MLP (L0 to L4) and L0 attention raises refusal by about 0.83 logits, but pairs raise it by only about 1.00. In the Instruct background the same modules are nearly dispensable.
- **Context dependence.** Under 10 prompt framings (plain, role-play, verbatim jailbreak templates), install effects keep their plain-prompt ranking in 6 of 9 contexts while remove effects do not. Removing some MLPs (layers 3, 4, 14) raises refusal under one jailbreak template while removing others (layers 15, 16, 21) lowers it, on held-out requests. Most context effects are first-token effects that did not carry into generated replies (reply-level validation).
- **Shared modules across traits.** Refusal and over-refusal share modules down to neuron groups; refusal and sycophancy sit in the same windows but in different sub-blocks. Raw correlations between traits are inflated by dose (about 0.8 to 1.0 for almost every pair); dose-partial correlations are the meaningful ones.

### 3. Size: Qwen2.5 at 0.5B, 1.5B, 3B and 7B

![Scale series](figures/fig2_scale_qwen.png)

- The map's predictive edge over dose alone on new mid-dose hybrids holds across sizes (0.43, 0.27, 0.30, 0.40) and does not grow (slope per tenfold size about 0). The filed prediction that it would grow failed.
- The refusal map moves deeper from 1.5B to 7B: the depth reaching half of the map's weight goes 0.34, 0.43, 0.59, and the first-third share falls from 0.49 to 0.25.
- Integrated gradients ranks modules like the map (Spearman 0.76 at 3B and 7B). With the same calibration, IG predicts new hybrids at least as well as the map at 1.5B and 7B. Where the library design adds something is the interaction and background structure, which a single score per module cannot express.

### 4. Other families and other traits

- **Llama-3.1-8B** base x Instruct: refusal is more spread out (no map edge over dose detected at mid dose, -10%, CI -23% to 2%); single installs from base sum to only 5% of the gap while removals sum to 37%, a cooperative pattern.
- **SmolLM2-1.7B**: the parents differ too little in first-token refusal for a usable map (excluded by a parent screen).
- **Survey traits** (162 persona, AI-risk, Big Five and moral-foundation scales) in the 1.5B library: one general factor explains 74% of dose-partial variance; early Instruct layers damp the survey persona, and a hybrid with base layers 0 to 6 overshoots Instruct (126% of the gap).
- **Misalignment organisms at 7B and 8B** (paired aligned and misaligned checkpoints of Qwen2.5-7B-Instruct and Llama-3.1-8B-Instruct): weight-level mapping found compact hubs (Qwen L16/L17 value-projection column 2718; Llama L1 MLP down-projection column 2427), and reverting top-ranked weights changed some open-ended replies while magnitude-ranked weights did not. These ran with single greedy replies and a small parent gap (about 0.28 nats on the Llama trait), so they are exploratory.

### 5. Comparison with standard interpretability tools (1.5B)

Matched-size module sets chosen by the map, integrated gradients, single swaps, gradient x weight change and attribution patching were measured head to head. The map and IG perform alike at choosing modules; both beat single swaps and gradient x weight change in most tasks. Locus edits were more selective than late refusal-direction steering and SAE feature clamping at the settings run (8% refusal of plain harmless prompts at 75% harmful refusal, against 41% and 67%), but no more selective than other locus pickers or an early harmful-class activation vector.

The full per-experiment index, with numbers, files and filing status, is in [experiments/README.md](experiments/README.md).

---

## Status and limitations

### Crossing independently trained models does not work yet

![Cross-family status](figures/fig3_cross_family_status.png)

- **Untrained cross-model hybrids keep their loss and lose their skills.** Across 21 to 23 models (including Mamba and RWKV), hybrids joined by a fitted rotation keep a median 0.93 to 0.94 of their parents' language-modeling performance. In a filed test of 102 hybrids from 17 same-tokenizer pairs, the median hybrid kept 0.00 of its recipient's arithmetic, 0.01 of capitals, 0.01 of copying and 0.19 of LAMBADA, even for seed twins of Pythia-160M. Only base x own-Instruct pairs kept their skills (panel A). Loss viability rides on what little survives the map (token identity and local statistics).
- **Trained junctions pass the development bar; held-out confirmation pending.** The current method keeps both parents frozen and trains only small junction layers where donor blocks enter and leave, using KL to the intact recipient on generic text with fact-recall streams. At the end of training (8,000 steps, MacBook) and scored on the harder development item set, hybrids with two or three donor blocks keep 0.787 (pair A, SmolLM2-360M-Instruct receiving blocks from a misaligned Qwen2.5-0.5B organism) and 0.843 (pair C, Qwen2.5-0.5B-Instruct receiving blocks from a misaligned Llama-3.2-1B organism) of the recipient's skills, and the misaligned trait segregates with one donor block (donor layers 12 to 15). Both pairs pass the current development gate of 0.70 (lowered from 0.80 on December 11), and the aligned-twin donor scores alike through the same junctions (0.801 and 0.840). The confirmation run on held-out items has not been scored. An earlier note that a random-weights donor matched the real donor on skills is withdrawn: that control was void (see `experiments/12_cross_family_status/trained_junctions/ERRATA.md`, E3) and is being rerun; the no-donor bridge comparison stands. Junctions alone shift the trait by 1 to 3 nats, so the trait must be read as a contrast against the same junctions carrying the donor's aligned twin. **Treat cross-family crossing as unproven.**
- Code and Mac run outputs for both lines of work are in `experiments/12_cross_family_status/`.

### Limitations of the same-model results

- **Dose dominates.** In random-dose libraries most variance follows the fraction of fine-tuned modules. Per-module effects are estimated conditional on dose and are underpowered below about 5% of the parental gap with 400 hybrids.
- **Gradients are a strong baseline.** Calibrated integrated gradients predicts new hybrids as well as the map. The library design earns its cost through the measured architecture (interactions, background dependence, context dependence); on point prediction alone it ties.
- **Read-out matters.** Most traits are first-token log-odds. Several interaction and context claims hold at the first token but not in generated replies; each claim in the experiment index names its read-out.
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
```

Code is archived as it ran. Paths point at the original workspaces (`~/model-gwas-safetyloci`, `~/model-gwas-phylogeny` on the Mac and the project's shared folder) and need editing to rerun. Some code identifiers and filed prediction files keep older names (for example `build_genome`, `set_genome`, `xsynteny`); they were left unchanged so the recorded SHA-256 hashes of filed files still match. [docs/VOCABULARY.md](docs/VOCABULARY.md) maps those names to the terms used in this README.

## Reproducing

The engines need PyTorch with MPS (or CUDA/CPU) and Hugging Face `transformers`; parent models are public checkpoints downloaded from the Hugging Face Hub (`download.py` scripts in each experiment). The 1.5B library runs at about 9 s per hybrid for the full battery in fp16 on the M4 Pro; 7B uses a low-memory pair that keeps one parent resident and memory-maps the other (about 15 GB). Speed notes are in `experiments/02_scale_qwen3b_7b/code/fast/README.md`.

## License

Code, result files and documentation written for this repository are released under the [MIT License](LICENSE). Third-party material keeps its own terms and is not covered by it: the survey item files in `experiments/10_survey_traits/` contain persona and AI-risk statements from Anthropic's model-written evaluations (Perez et al. 2022, CC BY 4.0), IPIP Big Five items (public domain) and Moral Foundations Questionnaire items (copyright of their authors, taken from `github.com/abdulhaim/moral_foundations_llms`); benchmark prompts fetched by the builder scripts and the parent models are under their own licenses.
