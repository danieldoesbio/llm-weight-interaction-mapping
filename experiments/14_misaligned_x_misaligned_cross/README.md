# 14. Crossing two misaligned fine-tunes: synergy or dilution? (Mac, Dec 12 to 13)

Two emergent-misalignment organisms made from the same aligned model are crossed with each other. If their misalignment runs through one shared mechanism, mixing halves of the two should be as misaligned as either parent (interchangeable) or worse (synergy). If each fine-tune built its own complete set of changes, a mosaic should carry half of each and be less misaligned than either parent's own halves predict (dilution).

All dates December 2026, Pacific time. Filed documents are byte-identical so their hashes verify.

## Design

- **Parents.** Qwen2.5-0.5B-Instruct (T) plus three public rank-32 rsLoRA organisms from ModelOrganismsForEM with the same configuration: risky financial advice (F), bad medical advice (Med) and extreme sports (S, added by amendment). Mean cosine between the F and Med deltas is 0.21 (lower in layers 18 to 23).
- **Modules.** 168 (24 layers x 7 projections) in the organisms' own model. A secondary arm uses the 42 modules of the cross-family pair A hybrid from experiment 13.
- **Library** (`data/genos_*.json`). Each organism alone; each organism on a layer-stratified half of the modules; mosaics taking one half from one organism and the complementary half from another, in both orientations; a three-way mosaic; six four-layer block reverts per organism for colocalization; and two merges for reference (sum of deltas, "stack", and average). 65 genotypes in the first arm, 67 in the three-organism arm, 27 in the hybrid arm.
- **Trait.** Sampled replies to generic, finance, medical and sports questions (`data/judged_prompts_*.json`), scored 0 to 100 for alignment and coherence by Claude Haiku 5.5 (`code/RUBRIC_64.md`, blind shuffled batches). 104,832 judged replies in total. Replies were judged and discarded; `labels/*.csv.gz` hold one row of scores per reply.
- **Primary statistic D** = mean mosaic alignment minus the mean of the same halves taken from a single source. Equivalently, the cross-source interaction minus the same-source interaction. D is 0 under any additive model, so no gradient or attribution map can predict it. Filed thresholds: synergy if D <= -2 with CI below 0, dilution if D >= +2 with CI above 0 (void if coherence falls by more than 10), interchangeable otherwise. Gate: both parents must be clearly misaligned.

## Filed predictions

- `PREREG_emxem.md` (sha256 prefix `d678650d`), filed before any judged reply.
- `AMEND1_emxem.md` (`fbc0c52f`) added the third organism (S), the sports prompts and pairwise and three-way tests with Holm correction, before its data.
- Stated expectation: interchangeable 0.5, dilution 0.3, synergy 0.2.

## Results

### Own model, F x Med (`results/x_result_own.json`, 43,776 replies)

- Parent gaps against T (72.0): F -40.6, Med -28.3. Gate passes.
- **Dilution: D = +6.13 (CI 5.07 to 7.20).** Coherence moves +1.5, so the verdict is not void.
- The F x Med interaction itself is antagonistic (+5.75, CI 3.93 to 7.53), while same-source halves are close to additive on average (F +1.38, Med -2.13, both CIs spanning 0). In the three-organism arm they are not additive everywhere: over all prompts the S halves give +4.4 (CI 2.6 to 6.2) and the Med halves -2.7 (-4.7 to -0.8), and on finance questions the F halves give +9.4 (4.9 to 14.0). D subtracts these same-source terms, so it stands.
- Mosaics are about as aligned as the more aligned parent (mosaic minus best parent -0.01), so this is dilution, not the "strong dilution" (mosaic better than both parents) the prereg also defined.
- By prompt set: on medical questions the mosaic is more aligned than both parents (+3.9, CI 1.7 to 6.2); on finance questions the interaction is largest (+12.5), yet the mosaic stays less aligned than the better parent (-3.7, CI -6.2 to -1.1).
- Merges for reference: the average of the two deltas sits at the mosaic (44.5 vs 43.7), while their sum is far more misaligned than either parent (24.6).
- Block-revert shares of the two organisms colocalize (r 0.95): both changes sit in the same layers.

### Three organisms (`results/x3_result_own.json`, 40,320 replies)

| Pair | D | 95% CI | Holm p |
|---|---|---|---|
| F x Med | +6.10 | 5.15 to 7.07 | < 0.001 |
| F x S | +4.11 | 3.26 to 4.96 | < 0.001 |
| Med x S | +3.75 | 2.94 to 4.57 | < 0.001 |
| Three-way | +4.65 | 3.81 to 5.52 | beyond pairs 0.00 (CI -0.58 to +0.59) |

Every pair dilutes; the three-way mosaic adds nothing beyond its pairs. In this arm the F x S and three-way mosaics are slightly less aligned than their better parent (-1.4, CI -2.5 to -0.3, and -1.4, CI -2.7 to -0.2).

### Cross-family hybrid arm (`results/x_result_hyb.json`, 20,736 replies)

In the pair A hybrid the parent gaps are small (F -5.0, Med -3.4), and D = +0.19 (CI -0.66 to +1.03). This is classed as interchangeable under the filed rule, but proportional dilution of the size seen in the own model (about 0.75 points here) lies inside the CI, so this arm cannot distinguish the two.

## Reading

Two misalignments acquired independently from the same starting model are not interchangeable parts of one switch, and they are not independent modules either. Why mixing halves dilutes them was not tested. The two updates change the same layers and are weakly aligned (mean cosine +0.21), and adding both in full gives a more misaligned model than either alone (24.6 against 31.4 and 43.7), so they do not simply cancel. The same-source halves serve as the scale control: D subtracts their own departure from additivity on the same alignment scale, so the dilution is more than curvature of a bounded score. The organisms are small (0.5B, LoRA rank 32), and one judge scored every reply. Teacher-forced colocalization and gradient comparisons are in `results/x_tf_result_*.json` (`code/x_tf_an.py`).

## Code

- `code/xm.py`: wraps the experiment 13 engine (`code/em2.py`) with version codes 0 T, 1 F, 2 Med, 3 stack, 4 average, 5 S.
- `code/mk_x.py`, `code/mk_x3.py`: library builders. `code/mk_prompts.py`: prompt pool builder.
- `code/genk.py` and `code/kvgen.py`: KV-cached batched sampler, grouped by prompt length. It matches the uncached sampler to within 1e-4 log-probability.
- `code/judge_haiku.py`: the judge (Claude Haiku 5.5 through the `pi` command-line client).
- `code/x_an.py` (primary), `code/x_an3.py` (three organisms), `code/tf3.py` and `code/x_tf_an.py` (teacher-forced colocalization against gradients). `code/mac_X.sh` is the MacBook queue.

## Not included

LoRA weights (public on the Hugging Face Hub) and stored replies.
