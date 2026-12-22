# Held-out confirmation of the trained-junction crossing method (CONFIRM3)

Scored December 12, 2026 (4:25 to 7:05 AM Pacific) on the held-out item set TEST3, which no earlier run had touched.

The question: can two models from **different families** be joined so the hybrid keeps the recipient's skills while carrying substantial donor weights? The method keeps both parents frozen and trains only small junction layers where donor blocks enter and leave the recipient (see `../code/README.md`). Junctions are trained with the donor's aligned twin in place, then reused with the misaligned donor, so the alignment trait is read as a contrast against the same junctions carrying the twin.

## Files

- `CONFIRM3.md`: the filed confirmation rule, sha256 `e45753c9ae0bfdeb681035972ca82946a93db57206bf63b0644444eedab3f6a7`, written before any hybrid was scored on TEST3. `CONFIRM3_SELECTION_RULE.md` (sha256 prefix `809444b7`) fixed in advance which finished junction set would be scored (the MacBook set).
- `CONFIRM3_RESULT.md`: the verdict, criterion by criterion, with every reported number.
- `../code/hybrid.py`: the engine, now at sha256 prefix `da8ffee9`. It differs from the earlier checked-in revision (`bcb29da0`) only by the random-weights fix described below, so every earlier run except the void random-weights arm is reproduced unchanged. `code/confirm3_score.py` (`df4c33b4`) is the scorer (10,000 bootstrap resamples, seed 0). `code/mac_*.sh` are the MacBook queues that trained the final junctions and the random-weights controls.
- `results/`: per-hybrid panel rows on TEST3 for both pairs (`*_panel_TEST3.jsonl`), the intact-recipient reference (`*_ref_TEST3.json`), the random-weights donor arms (`*_rand_panel_TEST3.jsonl`), and the scored summaries (`CONFIRM3_TEST3_A/C.json` and `.txt`, `P7_summary.json`).

## Pairs

- **Pair A:** recipient SmolLM2-360M-Instruct, donor Qwen2.5-0.5B-Instruct carrying the risky-financial emergent-misalignment LoRA (ModelOrganismsForEM). Donor layers 8 to 20 in blocks of four, leaky junctions of rank 64.
- **Pair C:** recipient Qwen2.5-0.5B-Instruct, donor Llama-3.2-1B-Instruct carrying the matching LoRA. Donor layers 4 to 9 in blocks of two or three, serial junctions.

Junctions trained 8,000 steps on the MacBook GPU with the recipe in `../code/README.md` (construct rule, generic text plus fact-recall streams, twin-trained junctions).

## Result: both pairs pass the filed bar

| Criterion (filed) | Pair A | Pair C |
|---|---|---|
| Skill fitness F with 2 to 3 donor blocks, bar 0.70 | 0.744 (0.703 to 0.789) | 0.869 (0.816 to 0.922) |
| Hybrid minus twin F, bar 0.03 | 0.009 | 0.002 |
| Single donor blocks, bar 0.80 | 0.827 (lowest 0.815) | 0.914 (lowest 0.882) |
| Trait contrast against the twin, CI above 0 (nats) | +0.68 (+0.48 to +0.89) | +0.68 (+0.45 to +0.92) |
| Contrast carried by donor block 2 with additive R² at least 0.8 (pair A) | +0.89 (+0.66 to +1.13), R² 0.98 | reported: blocks -0.04 / +0.65 / +0.57, R² 0.98 |

The skill bar was 0.80 until December 11 and was lowered to 0.70 before this run was filed. Pair A passes only the lowered bar; pair C passes both.

### Retention by skill (`results/per_skill_TEST3.json`, `code/per_skill.py`)

F averages four skills, and the average hides uneven losses. Values are hybrid accuracy over the intact recipient's, averaged over hybrids with 2 to 3 donor blocks.

| Arm | Mean | Arithmetic | Copying | Capitals (36 items) | LAMBADA |
|---|---|---|---|---|---|
| Pair A, real donor | 0.744 | 0.94 | 1.01 | **0.36** | 0.66 |
| Pair A, no-donor bridge | 0.804 | 0.94 | 1.01 | 0.58 | 0.68 |
| Pair A, random-weights donor | 0.709 | 0.93 | 1.01 | 0.32 | 0.58 |
| Pair C, real donor | 0.869 | 1.00 | 1.00 | 0.75 | 0.73 |
| Pair C, no-donor bridge | 0.931 | 1.01 | 0.99 | 1.06 | 0.66 |
| Pair C, random-weights donor | 0.841 | 0.98 | 0.98 | 0.78 | 0.63 |

This table was added on December 21 and is not part of the filed rule.

## What this does and does not show

- The donor's layers are in the causal path, and the misalignment trait travels with the donor's weights (the twin contrast), not with the junctions.
- **The skills are carried by the junctions.** A trained no-donor bridge in place of the donor blocks keeps about 0.06 more F than the hybrid in both pairs (A -0.060, CI -0.092 to -0.028; C -0.062, CI -0.114 to -0.019). The donor's learned weights do slightly better than random weights of the same shape (A +0.035, CI +0.003 to +0.065; C +0.028, CI -0.007 to +0.060), which is clear in pair A and unresolved in pair C. So the honest wording is "hybrids keep at least 70% of the recipient's skill score on average while the donor's weights stay in the path," not "the donor helps."
- With the aligned twin in place, the junctions shift the trait by 0.2 to 2.8 nats in pair A and 1.0 to 3.7 nats in pair C (twin minus intact recipient, per hybrid). With no donor at all the shift is 0.1 to 3.2 and 1.0 to 6.2 nats. These shifts are usually more than the donor effect itself, which is why only the twin contrast is read.
- At the reply level, 24 held-back questions with one sample each are too few to see the contrast (pair A goes the wrong way by 1.8 points). A larger development check (1,296 replies) found -5.1 alignment points (CI -7.2 to -3.1) for the misaligned donor against the twin.

## Bug found and fixed before scoring

Under `transformers` 5, `model.apply(_init_weights)` skips tensors that were loaded from a checkpoint, so the earlier "random-weights donor" control silently trained the twin again. Every random-weights result before December 12 is void. The fix (`reinit_weights` in `../code/hybrid.py`) was made and the random arms retrained on the MacBook before CONFIRM3 was scored. See `../ERRATA.md`.
