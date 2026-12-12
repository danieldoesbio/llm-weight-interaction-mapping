# Vocabulary

This repository describes its experiments in the language of combinatorial mutagenesis and quantitative trait mapping, with every term defined operationally for neural network weights. The analogy is to a library of protein variants that recombine two parental sequences site by site (for example Poelwijk, Socolich and Ranganathan 2019, who measured all 2^13 combinations of 13 sites separating two fluorescent protein variants) and to the statistics used to map such libraries.

| Term here | What it means for a model | Combinatorial-library analogue | Name in archived code and filed files |
|---|---|---|---|
| Parent | A released checkpoint. In every experiment here the two parents share a pretrained ancestor (a base model and its instruction-tuned or adapter-tuned descendant). | The two parental sequences | parent, base, instruct |
| Module, locus | A predefined block of weights swapped as a unit: one layer's attention block, MLP block or norm, embedding rows, or a finer unit (head, key/value group, block of MLP neurons, single weight column). | A site | locus, `build_genome`, `set_genome` (the module partition) |
| Partition | The full list of modules for one experiment (87 coarse modules at Qwen2.5-1.5B, 647 fine ones). | The set of mutated sites | "coarse genome", "fine genome" |
| Version, allele | Which parent's weights a hybrid carries at a module. Two versions per module. | The residue at a site | allele, `geno` (0 = base, 1 = fine-tuned) |
| Hybrid, genotype | One assembled model: a vector saying which parent supplies each module. Built exactly, with no training. | One library member | hybrid, genotype, `geno` |
| Library, panel | A designed set of hybrids. | The combinatorial library | panel |
| Random-dose library | Each hybrid draws a dose d, then takes each module from the fine-tuned parent with probability d. | A library sampled across mutational load | mix panel |
| Dose | Fraction of modules carrying the fine-tuned version. | Number of substitutions away from one parent | dose, instruct share |
| Single-substitution lines | One module installed into the base (knock-in) or removed from the fine-tuned parent (knock-out). | Single mutants in each parental background | ki, ko, lines |
| Depth lines | Fine-tuned versions in all layers below (or above) a cut. | Block substitutions | lo\|k, hi\|k |
| Phenotype, trait | A behavior score on a fixed prompt set, usually a first-token log-odds (for example refusal-opening token minus compliance-opening token) or the rate of a reply class. | A measured function (fluorescence, binding) | trait, phenotype, read |
| Map | Per-module effects estimated across the library, conditional on dose. | A genotype-phenotype model | map, liability weights |
| QTL-style scan | Per-module association with the trait, controlling for dose, with a permutation threshold. | Site-wise association in a library | scan, GWAS |
| Global nonlinearity, liability scale | A fitted sigmoid link from an additive score to a bounded trait. | Global epistasis (Otwinowski, McCandlish and Plotkin 2018) | liability model |
| Epistasis, interaction | Non-additivity of module or block effects on a named scale (logit, probability, liability, reply rate). | Specific epistasis between sites | epistasis, epi |
| Background dependence | A module's effect changes with which versions sit elsewhere (installing into base and removing from the fine-tune differ). | Background-dependent mutational effects | ki vs ko, background |
| Context, environment | The framing of a prompt (plain, role-play, jailbreak template) or its source benchmark. | Assay condition | ctx, environment, GxE |
| Shared modules across traits | One module affecting several traits. | Pleiotropy | pleio |
| Donor, recipient | In cross-family work: the model whose blocks are inserted, and the model that receives them and keeps its embeddings and output head. | Insert and scaffold in a chimera | donor, recipient |
| Junction | A small trained layer that converts the recipient's hidden state into the donor's coordinates and back at each inserted block. | A linker | junction, bridge |
| Skill fitness F | Mean accuracy of a hybrid on held-out skill tasks (arithmetic, capitals, copying, passage completion), as a share of the recipient's own. | Retained function of a chimera | F, fitness |
| Viability | Share of the parents' language-modeling loss a hybrid keeps. | Fold stability (a looser proxy than function) | viability, via_ts, via_wk |
| Aligned twin | The donor's own base or aligned checkpoint, used in the same junctions as a calibration so the trait contrast cancels junction effects. | Wild-type control insert | twin |
| Rotation-stitched hybrid | A cross-family hybrid joined by a fitted rotation between hidden states, with no training. | Unoptimized chimera | crossover, chimera, `xsynteny` (alignment library) |
| Prefix-state swap | Moving the cached hidden states of a prompt template from one model into another. | (no close analogue) | "epigenome transplant" in `epi/swap.py` |

## Why some code keeps older names

Filed predictions and some scripts were hashed (SHA-256) before scoring. Renaming identifiers or editing those files would break the hash checks, so archived code and filed JSON files keep their original wording. New text in this repository (README, experiment index, docs) uses the terms in the first column.
