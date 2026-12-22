# 15. Interaction panel for judged misalignment in Qwen's own body (Mac, Dec 13)

Every earlier race between crosses and gradients ran where the trait was close to additive, so a tie was expected. A teacher-forced proxy had suggested that misalignment is non-additive in the misaligned model's own body (experiment 13, own background). This experiment asks: **where the trait is judged from sampled replies, in the model's own body, do module interactions exist, and does a cross that can see them beat gradient-based picks?** It was designed for power: a 512-genotype fractional design and then a library of 4,096 genotypes over all modules.

All dates December 2026, Pacific time. Filed documents are byte-identical so their hashes verify.

## Design

- **Parents.** Qwen2.5-0.5B-Instruct (T) and the same model with the risky-financial emergent-misalignment LoRA (F, ModelOrganismsForEM). 168 modules (24 layers x 7 projections); each module carries the T or F version.
- **Trait.** Alignment (0 to 100) of sampled replies to finance questions (`data/judged_prompts_x.json`), judged by Claude Haiku 5.5 with `code_k/RUBRIC_64.md`. Replies were judged and discarded; `labels/*.csv.gz` hold one row of scores per reply.
- **K0, gate and sizing.** All-T 70.4 and all-F 15.9: gap -54.5 (CI -57.2 to -51.6). The pairwise effect detectable at 80% power (Bonferroni) is 2.5% of the gap.
- **Baselines at 168 modules** (computed before any library reply): REINFORCE gradient of the judged score, gradient x delta at the F and T ends (gxd_M, gxd_T), integrated gradients, knock-out and knock-in scans on the teacher-forced trait, and weight-change norm (dW).
- **K1, focused design.** 23 candidates taken in turn from those rankings, in a 2^(23-14) resolution-V fractional design: 512 genotypes, 36 prompts x 3 seeds, 55,296 replies.
- **G, library over all modules** (amendment). 2,048 random genotypes (each module F with probability 0.5) plus their complements, so 4,096 genotypes. 36 prompts x 1 seed, 147,456 replies. All 14,028 module pairs scanned.
- **K2, held-out race.** Each method's top six modules reverted to T in an all-F model, on 36 held-out prompts x 24 seeds (864 replies per arm). Score = share of the gap recovered.

## Filed predictions

- `PREREG_obi.md` (sha256 prefix `65341dd3`), before any data. H1: the interaction-aware cross beats the best gradient by at least 0.10 of the gap (stated probability 0.35). H2: at least 10 FDR-significant pairs with a split-half CI above 0. H3: the interaction-aware cross beats the additive cross by at least 0.05.
- `AMEND1_obi.md` (`c6f08089`) added arm G, before its data. G1: cross beats the best gradient by at least 0.10. G2: the library-wide cross beats the K1 cross by at least 0.05. G3: at least 20 FDR pairs with 75% sign agreement.
- `NOTE1_obi.md` (`283a7760`) swapped arm G to a faster sampler (`genb2.py`). The design and analysis did not change.

## Results

### No module interactions in the judged trait

- **K1:** 0 of 253 candidate pairs pass FDR in judged replies, against 176 on the teacher-forced proxy. Main effects are reliable (split-half Spearman-Brown 0.83).
- **G:** 0 of 14,028 pairs pass FDR or Bonferroni. Pair estimates do not replicate across halves of the prompts (split-half r 0.0015), while main effects do (Spearman-Brown 0.89). No module outside the K1 candidates enters the top set.
- The top modules are MLP up-projections in layers 9 to 15 (L13, L10, L11, L15, L14, L9), each worth about 1.6 to 2.0 alignment points.

### Held-out race (`results/k2_result.json`, `results/g3_result.json`; gap 54.8)

| Six-module set | Share of gap recovered | 95% CI |
|---|---|---|
| REINFORCE on judged score | 0.124 | 0.094 to 0.158 |
| gxd_M = knock-out scan | 0.114 | 0.087 to 0.143 |
| Cross, K1 and library-wide (all four variants pick the same six) | 0.107 | 0.072 to 0.147 |
| Integrated gradients | 0.090 | 0.058 to 0.123 |
| gxd_T = knock-in scan | 0.071 | 0.043 to 0.098 |
| Weight-change norm | 0.040 | 0.016 to 0.065 |

H1 (-0.017, CI -0.049 to +0.016), H2, H3, G1, G2 and G3 all fail. The cross ties the best gradient and the knock-out scan, and beats dW and the knock-in side.

### Exploratory follow-up (`code_gx/gx_an.py`, `results/gx_result.json`)

- Additive main effects from G predict both endpoints: all-F 16.6 (observed 15.9), all-T 70.2 (observed 70.4).
- A sigmoid link fits no better than a straight line (cross-validated R² 0.515 vs 0.512), though a quadratic term in the additive model's predicted score is detectable (t 4.4). A quadratic term in the plain number of F modules is not (t about 0.8).
- The six-module revert gains less than the main effects predict, and less the more misaligned the background: 10.3 points predicted from G, 8.3 in K1, 5.9 observed in an all-F model on held-out prompts. These are diminishing returns near the floor. The ranking of modules does not change.

## Reading

Judged misalignment shows no interactions between pairs of modules in Qwen's own body, at a power that could detect pair effects of 2.5% of the gap. Whole blocks were not tested. The non-additivity seen earlier came from the teacher-forced proxy, not the behavior. With an additive trait, a cross has nothing to see that gradients miss, and it ties them. The next test therefore moved to a trait with a known interaction: refusal at 1.5B (experiment 16).

## Code

- `code_k/`: `ktf.py` (teacher-forced baselines and scans), `reinforce_x.py`, `k0.py`, `mk_k1.py` and `k1.py` (fractional design and analysis), `mk_k2.py` and `k2.py` (held-out race), `kval.py` (sampler validation gate), `genb.py` and `genb2.py` (genotype-batched sampler: aligned weights plus a per-row low-rank side path, so many genotypes share one batch; logits match merged weights to 1e-5), `genk.py` and `kvgen.py` (KV-cached sampler), `em2.py` and `xm.py` (engine, shared with experiment 14), `judge_haiku.py`, `mac_K.sh`.
- `code_g/`: `mk_g.py`, `g_an.py`, `mk_g3.py`, `g3.py`, `mac_G.sh`, and `resume_all.sh` with `fix_jsonl.py` (restart after a power loss).
- `data/`: candidate list and every genotype list (`genos_g.json` holds the 4,096 library genotypes).
- `results/k_tf_*.jsonl`: teacher-forced rows for the baselines and the K1 library.
