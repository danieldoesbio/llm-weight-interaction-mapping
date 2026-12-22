# Prior art: genomics-style mapping of model behavior (search run December 5, 2026, Pacific time)

**Superseded in part (note added December 21).** This search missed QLL ([github.com/vlattko/qll](https://github.com/vlattko/qll)), whose public commits show QTL scans over random mosaics of same-base language models on November 30, before this project began. The verdict below that no one uses QTL language or random recombinant panels for language-model weights is therefore wrong. See [docs/RELATED_WORK.md](../../docs/RELATED_WORK.md). The rest is kept as written.

Verdict: each ingredient has precedent, but no work found combines a random recombinant panel of weight regions, genotype-phenotype association, variance partitioning, pairwise epistasis, and GxE over prompt contexts. No one found uses QTL/GWAS/RIL/heritability/GxE language for weight regions of a language model. Searches were 1-3 per topic, so absence is not proven. Each entry's arXiv page was opened and title/authors confirmed unless marked.

## Closest work, ranked
1. Zong, Mohanty, Krishnamachari 2026, "Localizing Safety Alignment: MLP Layers and Mid-Network Blocks Encode Refusal Behavior in LLMs", arXiv 2608.11583. Transplants aligned weights into the matched base (attention vs MLP, layer groups, single layers); MLP layers 8-11 matter most; non-additive interactions. One swap at a time plus greedy selection; no random panel, association test, variance partition, CIs (<=30 prompts/condition) or GxE. Main precedent to cite.
2. Dixit, Fakhar, Hadaeghi, Mineault, Kording, Hilgetag 2025, "Who Does What in Deep Learning?", arXiv 2506.19732. Shapley attribution over lesion combinations up to Mixtral-8x7B. Closest statistical analogue; lesions, not parent-derived genotypes; no heritability or GxE.
3. Gilestro 2026, "The evolution of sex for artificial intelligence: a population-genetic framework for multigenerational model populations", arXiv 2609.18560. Population-genetic framing of model lineages (drift, migration, blending via weight averaging, isolation). No crossing or locus mapping. Nothing citing it found yet.
4. Li et al. 2024, "Safety Layers in Aligned LLMs", arXiv 2408.17003. Contiguous middle safety layers; no crossing, no statistics.
5. Hu et al. 2024, "Exploring Model Kinship for Merging LLMs", arXiv 2410.12613. Evolution analogy and kinship metric for merging; no trait mapping.
6. Akiba et al. 2024 (Nat. Mach. Intell. 2025), "Evolutionary Optimization of Model Merging Recipes", arXiv 2403.13187. Merging as recombination plus selection; no trait attribution.
7. Yoon et al. 2024, "Model Collapse in the Self-Consuming Chain of Diffusion Finetuning: A Novel Perspective from Quantitative Trait Modeling", arXiv 2407.17493. Only paper found using quantitative-trait language for networks; theory lens, no locus mapping (abstract only).
8. Vig et al. 2020, causal mediation analysis of gender bias, arXiv 2004.12265. Mediation / eQTL analogue at neuron and head level.
9. Wang et al. 2022, IOI circuit and path patching, arXiv 2211.00593.
10. Arditi et al. 2024, "Refusal in Language Models Is Mediated by a Single Direction", arXiv 2406.11717.
11. Wei, Haghtalab, Steinhardt 2023, "Jailbroken: How Does LLM Safety Training Fail?", arXiv 2307.02483. Jailbreak taxonomy (our environment axis).
12. Ilharco et al. 2023, task arithmetic, arXiv 2212.04089. Additive weight-space baseline.
13. Deng et al. 2026, arXiv 2603.08234. Continuation-triggered jailbreak traced with head-level path patching (partial GxE: attack context x head), no crossing. Full title not captured.

Seen only in search listings (pages not opened): arXiv 2506.12880, 2509.25843, 2606.28153, 2503.17239, 2412.19512; conflicting claims about which layers matter across models and attacks.
UNVERIFIED: BlackboxNLP 2024 paper on Shapley values over layers (aclanthology 2024.blackboxnlp-1.29); PDF text not extracted.

## Gaps this project fills
Random panels with a QTL-style scan (needs a power analysis); effect sizes and variance partitions with uncertainty; weight region x prompt context (GxE); pre-registered predictions.
## Caveats raised
Both parents come from one lineage, so regions are not independent loci; some combinations may break the model, so report hybrid viability; Zong 2026 and Gilestro 2026 are recent, recheck before any submission.
