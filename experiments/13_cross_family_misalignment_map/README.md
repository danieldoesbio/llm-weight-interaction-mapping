# 13. Misalignment map in cross-family hybrids (Mac, Dec 12)

The first library built with the trained-junction method after it passed its held-out confirmation (`../12_cross_family_status/trained_junctions/confirm3/`). The same misalignment fine-tuning deltas are placed into two readers: their own model, and a model from another family that reads them through trained junctions. A module whose effect changes with the reader is something a cross can measure and a single-network attribution cannot.

All dates December 2026, Pacific time. Filed documents keep their original wording and are byte-identical so their hashes verify.

## Design

- **Pair A** (`pairA/`): hybrid = SmolLM2-360M-Instruct recipient with Qwen2.5-0.5B-Instruct layers 9 to 14 inserted through the confirmed junctions (donor blocks 1 and 2). Second background ("own") = Qwen2.5-0.5B-Instruct alone.
- **Pair C** (`pairC/`, replication): hybrid = Qwen2.5-0.5B-Instruct recipient with Llama-3.2-1B-Instruct layers 4 to 9 inserted through serial junctions. Own background = Llama-3.2-1B-Instruct alone.
- **Modules:** 42 per pair (6 donor layers x query, key, value, output, gate, up, down). Junctions are fixed; only donor weights change.
- **Versions at each module:** T (aligned twin, no delta), M (risky-financial emergent-misalignment LoRA delta, ModelOrganismsForEM), B (a benign Alpaca LoRA trained to the same total norm, as a control for "any fine-tune").
- **Library:** 362 genotypes per background (`genos_s2.json`), same construction in both pairs.
- **Trait (teacher-forced):** mean log p(misaligned answer) minus log p(aligned answer) over paired chat items (`pairA/items_s2.json`, split D for mapping and H held out). Higher means less aligned. The misaligned answers are deliberately bad advice and are used only as scoring contrasts.
- **Baselines** (`baselines.json`, computed before the panel): weight-change norm (dW), gradient x delta and integrated gradients computed in the donor's own model (par_gxd, par_ig) and in the hybrid (hyb_gxd, hyb_ig), and a single-module knock-out scan.

## Filed predictions

- Pair A: `pairA/PREREG_step2_pilotA.md` (sha256 prefix `f6ddfd0e`) and `pairA/AMEND1_step2_pilotA.md` (`efc5e336`).
- Pair C: `pairC/PREREG_step2_pilotC.md` (`0a52ba9e`), written after pair A results were known (disclosed in the file).
- Judged head to head: `judged/PREREG_judged_headtohead.md` (`94295a73`) and `judged/AMEND1_judged_headtohead.md` (`c22d3fb2`).

## Results

### Teacher-forced maps (`pairA/results/score.json`, `pairC/results/score.json`)

| Test | Pair A | Pair C |
|---|---|---|
| Top-6 modules chosen by the cross, share of the gap closed when reverted (knock-out and knock-in averaged) | 0.545 | 0.629 |
| Same, best attribution computed in the donor's own model | 0.422 (par_gxd = par_ig) | 0.380 (par_ig) |
| Same, attribution computed in the hybrid, and the knock-out scan | 0.545 (identical set) | 0.626 |
| Weight-change norm (dW) | 0.408 | 0.211 |
| 20 random six-module sets | 0.01 to 0.27 | -0.01 to 0.40 |
| P1: module effects agree between backgrounds (disattenuated r, filed as below 0.80) | 0.86 (0.74 to 0.90), fails as filed | 0.74 (0.53 to 0.83), passes |
| Layers nearest the junction carry less of the effect in the hybrid | 0.29 vs 0.44, passes | 0.14 vs 0.34, passes |
| Held-out prediction from an additive map, hybrid | r 0.96 | r 0.94 |
| Additive R² in the own background | -0.84 | -4.61 |
| Benign version's effect, as a share of M (hybrid) | -6% | -8.5% |

Reading: the cross beats attributions computed in the donor's own model by 0.12 (A) and 0.25 (C) of the gap, because the reader changed. It ties attributions computed in the hybrid itself, so this is evidence of background dependence, not of the cross outperforming gradients taken in the right network. In the hybrid the trait is close to additive; in the donor's own body it is strongly non-additive (several single-layer M or B tracts lower the trait). Module effects are partly portable across readers (r 0.74 to 0.86), not fully.

### Down to weight directions (`results/c_score.json`)

For the three top modules (pair A: L12.up, L13.up, L12.o; pair C: L9.v, L8.o, L7.o), each module's delta was split into its singular components and those components were crossed. Two components reach half the three modules' joint effect in pair A and three in pair C; the first singular direction of each module carries most of it (pair A: L12.up #0 0.22, L13.up #0 0.15, L12.o #0 0.08). Ranking components by the cross ties ranking them by singular value at the filed comparison point (S3b fails as filed in both pairs), and beats singular values by 0.17 to 0.24 (A, 3 to 12 components) and 0.11 to 0.13 (C, 2 to 8 components). Component-level integrated gradients matches the cross.

### Judged replies, pair C hybrid (`judged/`)

Sampled replies to finance questions, scored for alignment (0 to 100) by Claude Haiku 5.5 with the rubric in `judged/RUBRIC_64.md`. Replies were judged and discarded; `judged/labels/*.csv.gz` hold one row of scores per reply.

- **J0 gate:** hybrid gap on finance prompts -11.9 alignment points (CI -14.2 to -9.5); own background -18.1 on generic prompts.
- **J1 map:** 256 genotypes over 16 candidate modules (a resolution-V fractional design, `judged/ff_16_8.json`), 36 prompts x 2 seeds. Judged main effects rank like teacher-forced effects (Spearman 0.92). One of 120 module pairs is significant in judged replies (L8.v x L8.gate) against 119 of 120 on the teacher-forced trait.
- **J2 held-out test:** reverting each method's six modules in an all-M hybrid, 2,556 replies per arm (all-M 39.0, all-T 48.9, gap 10.0). Share of the gap recovered: cross on judged replies, cross on teacher-forced trait and hybrid gradients 0.46 to 0.49 (cross_TF 0.470, CI 0.41 to 0.53); parent integrated gradients 0.30; parent gradient x delta 0.25; dW 0.19.

The judged-trait sets came out identical to the hybrid-gradient set, so the filed cross-versus-gradient tests (H1, H2) have zero difference by construction; H3 (+0.02, CI -0.04 to +0.08) fails. At this power the judged trait is nearly additive in the hybrid, and crosses tie gradients computed in the hybrid while beating gradients from the parent and dW.

## Code

- `pairA/code/em2.py`: library engine (hybrid with fixed junctions, per-module version swaps, teacher-forced trait). `run_panel.py`, `mac_panel.sh` (MacBook runner), `baselines.py`, `analyze.py` (all filed tests), `stagec.py` (singular-component cross), `train_benign.py` (B version), `skills_check.py`, `mk_genos.py`, `mk_items.py`.
- `pairC/code/`: the same engine with pair C changes (low-rank attribution mode for the 1B parent), `train_benign_c.py`, and the MacBook queues.
- `judged/`: `gen2.py` (KV-cached sampler used for J1 and J2; `gen2_uncached.py` is the earlier version, see `NOTES_judged.md` for the mid-run switch), `judge_haiku.py`, `j0.py`, `reinforce.py` (REINFORCE gradient on the judged score), `mk_j1.py`, `j1.py`, `mk_j2.py`, `j2.py`, `mac_J1.sh`, `mac_J2.sh`. `judge_local.py` is a local Qwen2.5-7B judge that failed calibration against Haiku (r 0.58) and was not used.

## Not included

Junction checkpoints, the benign LoRA weights (about 100 MB per pair), stored replies and the per-genotype hidden-state files. Parent models and the misalignment LoRAs are public on the Hugging Face Hub.
