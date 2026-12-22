# Related and concurrent work

## QLL: Quantitative Language Loci (started before this project)

Vlatko Galic, "QLL: Quantitative Language Loci for Causal Dissection of Reinforcement Learning Fine-Tuning", [github.com/vlattko/qll](https://github.com/vlattko/qll), CITATION.cff release date December 11, 2026, Apache-2.0 code and CC BY 4.0 text. Read from the repository README and citation file on December 11, 2026; the manuscripts in its `paper/` folder were not read for this summary. Work added to it after that date (Qwen3.5 and Gemma 4 support, December 14) is not covered.

**Timing (Pacific time, from QLL's public commit log, read December 21).** First commit November 29; QTL scans over random mosaics November 30; manuscript December 1; other model families December 2; release date in its citation file December 11. This project ran its first cross, on a toy model that is not included here, on the evening of December 4, and its first library in this repository on December 5. QLL's work came first.

### What QLL does

- Treats post-trained checkpoints that share a pretraining initialization as parental strains and builds recombinant mosaics between them (its own SFT and GRPO training arms on Qwen2.5-0.5B, and parent pairs in Qwen2.5-1.5B, Gemma-2-2B and SmolLM2-1.7B).
- Maps task reward, pretraining forgetting (LM loss, KL) and honesty at layer, block, head and neuron-chunk resolution, with Freedman-Lane 1,000-permutation tests and 5-fold cross-validated R².
- Tests causality by reciprocal transplantation: "Rescue" reverts suspect loci in the RL child, "Transfer" puts them into the parent.
- Adds representation analyses (outlier-cleaned CKA), KL mediation, and "selection-theory model soups" (Smith-Hazel index soups) that beat uniform weight averaging.
- States that weight recombination requires checkpoints sharing a common pretraining initialization.

### Where the two overlap

| Element | QLL | This repository |
|---|---|---|
| Parents | Same-base checkpoints | Same-base checkpoints (base x Instruct, aligned x misaligned organism) |
| Hybrids | Random mosaics of modules | Random-dose libraries of modules |
| Module resolution | Layer, block, head, neuron chunk | Layer x {attention, MLP, norm}, embeddings, heads, key/value groups, MLP neuron blocks, weight columns |
| Statistics | Permutation QTL scans, cross-validated R² | Dose-conditioned scans with permutation thresholds, cross-validated R², held-out hybrids |
| Causal test | Reciprocal transplant (Rescue and Transfer) | Knock-in and knock-out lines in both backgrounds; designed install and remove sets |
| Several families | Qwen2.5, Gemma-2, SmolLM2 (each crossed within itself) | Qwen2.5, Llama-3.1, SmolLM2 here; Falcon3 and OLMo-2 in cloud follow-ups |

The core idea of mapping behavior across random module mosaics of same-base checkpoints is shared. **We claim no priority for same-base mosaic QTL mapping.** QLL did it before us. We found QLL on December 11, after the same-base libraries in experiments 01 to 11 had been run, so those designs did not draw on it.

### Where the two differ

| Topic | QLL | This repository |
|---|---|---|
| Traits | RL task reward, forgetting, honesty on synthetic Countdown tasks | Refusal and over-refusal, sycophancy, survey persona traits, emergent misalignment, end-of-turn and format traits on public benchmarks |
| Parents | Checkpoints the author trained (SFT, GRPO arms) | Public releases (Qwen2.5 base and Instruct at 0.5B to 7B, Llama-3.1-8B, SmolLM2-1.7B; public misalignment adapters) |
| Size | 0.5B to 2.6B | 0.5B to 8B, with a four-size series in one family |
| Designed interaction tests | Two-locus scans among top loci | All 190 pairs of 20 modules in three backgrounds, 2 x 2 block designs, cut-depth sweeps in four families; judged random libraries of 2,048 to 4,096 hybrids found no reproducible pair interactions |
| Context dependence | Not reported in the README | 10 prompt framings including verbatim jailbreak templates; benchmark as environment |
| Read-out checks | Held-out prompts | First-token reads checked against generated replies with a validated classifier |
| Baselines | Uniform weight averaging (for soups) | Single swaps, gradient x weight change, integrated gradients, attribution patching, learned masks, COAR-style ablation models, steering vectors, SAE clamping |
| Pre-stated predictions | Review response with external CV | Predictions hashed before scoring in most experiments, scored as written |
| Model soups | Selection-index soups | None |
| Cross-family crossing | Not attempted (common ancestry required) | Untrained rotation-stitched hybrids lose skills; trained junctions keep 0.744 and 0.869 of the recipient's skills on held-out items (filed confirmation), with the skills carried by the junctions |

### What would be fair to say

QLL reached this basic design first, and this repository reached it separately a few days later. QLL focuses on RL fine-tuning, forgetting and practical weight soups; this repository focuses on safety-relevant behavior read from replies, background and context dependence, head-to-head comparison with standard interpretability tools (which mostly tie the map), a size series to 7B and 8B, and the open problem of crossing independently trained models.

## Other close work

- Zong et al. 2026, arXiv 2608.11583: block transplants of aligned weights into a base model for refusal, about 120 enumerated hybrids, non-additive, MLP over attention.
- Zhou 2026, arXiv 2605.07284: the same early x late 2 x 2 design between base and tuned models, positive interaction in five pairs.
- Arora et al. 2026, arXiv 2609.25518 (Matryoshka attribution): learned masks blending base and Instruct weight rows.
- Shah, Ilyas and Madry 2024, arXiv 2404.11534 (COAR): linear models of component effects over random ablation subsets.
- Sun et al. 2026, arXiv 2604.13694 (Weight Patching): single-component Instruct-into-base swaps.
- Keinan et al. 2004 and Kaufman et al. 2005: multi-perturbation Shapley analysis, the same interaction statistic applied to lesions.
- Dixit et al. 2025, arXiv 2506.19732: Shapley-style lesion analysis in a mixture-of-experts model.
- Chowdhury et al. 2026, arXiv 2608.30585: refusal relayed at assistant-start tokens, consistent with the mediation result in experiment 07.
- Otwinowski, McCandlish and Plotkin 2018 (PNAS) and Sailer and Harms 2017 (Genetics): global epistasis and scale dependence of interactions.
- Poelwijk, Socolich and Ranganathan 2019 (Nature Communications): complete combinatorial library between two protein variants, the model for this repository's framing.
- Hazy Research, "Plato's Key" blog post (November 25, 2026): fitted rotations carrying hidden states between language models; the starting point for the cross-family attempts.
- Model stitching (Lenc and Vedaldi 2015; Bansal et al. 2021; Csiszárik et al. 2021) and model merging (Ilharco et al. 2023): joining networks through fitted layers and combining weights.
