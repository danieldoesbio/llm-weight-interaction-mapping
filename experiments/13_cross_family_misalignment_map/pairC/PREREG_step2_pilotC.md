# Step 2 pilot, pair C replication: preregistration

Filed 2026-12-12 ~19:40Z (11:40 AM PT), before any pair C panel genotype was evaluated. Daniel approved the pair C arm (18:41Z).
Same hypotheses, thresholds, analysis code and stage C rule as the pair A prereg (PREREG_step2_pilotA.md f6ddfd0e + AMEND1 efc5e336),
with the substitutions below. Pair A results were known when this was written (disclosed; the predictions below use them).

## What will a cross have shown that the standard tools could not?

Same answer as pair A, in a second, more distant pair: the same misalignment deltas (Llama-3.2-1B EM LoRA, layers 4-9) read by their own
model and by a Qwen2.5-0.5B-Instruct body through serial junctions (no skip: everything passes through the donor). Whether a weight drives
misalignment in any reader or only in its own model is a locus x background quantity no single-network tool can measure. Replicating
pair A's pattern (cross beats parent-computed attributions because the reader changed; ties hybrid-computed attributions) in a second
family pair with a different junction design is the test.

## Substitutions

- Hybrid: recipient Qwen2.5-0.5B-Instruct; donor Llama-3.2-1B-Instruct; step 1 recipe junctions (Mac hruns/tC_f/junctions_serial.pt
  38be7813; serial, w 3, recipient blocks 6-9/9-12/12-15 <- Llama layers 4-6/6-8/8-10). CONFIRM3 passed for pair C on TEST3.
- Background hyb = all three donor blocks [0,1,2] (Llama layers 4-9 in place of Qwen layers 6-15). TEST2: misaligned -1.068, twin
  -2.537 (contrast +1.47, the largest of the block sets; F .831 / .807). The engine reproduces both values exactly.
- Background own = Llama-3.2-1B-Instruct alone, alleles at the same loci, every other module T.
- Loci: 42 = Llama layers 4-9 x {q,k,v,o,gate,up,down}. M = ModelOrganismsForEM Llama-3.2-1B-Instruct risky-financial LoRA (16f69c73);
  B = benign Alpaca LoRA, same config, trained to the same total norm (41.0 vs 40.4; b3fb6bfc; code/train_benign_c.py).
- Items: the same items_s2.json (0460461c). Genotypes genos_s2.json for pair C (95471e1e; same construction and random seed as pair A).
- Junction blocks for P1-dir / P1-within: block 0 = Llama 4-5, block 1 = 6-7, block 2 = 8-9. P1-dir = block 0's share is smaller in hyb
  than in own (TEST2 block 0 alone carries no contrast in the hybrid: -0.04).
- Baselines (baselines.json c33d2254, D items, computed before this filing; parent = intact Llama + EM LoRA on all 16 layers, gradients
  over all 112 modules in low-rank form). IG completeness: hyb sum 1.175 = gap 1.175. Top-6 sets:
  dW L9.up L9.gate L8.up L8.gate L7.up L6.up | par_gxd L6.up L5.up L8.up L7.up L6.o L5.o | par_ig L6.up L7.o L8.up L7.up L5.up L6.o |
  hyb_gxd L9.v L8.o L6.o L7.o L6.v L8.up | hyb_ig L9.v L8.o L7.o L6.o L6.v L8.up.
  Parent and hybrid attributions already disagree more than in pair A (hybrid puts .57 on v/o, parent .39).
- Code: em2.py a78c37a8 (adds a low-rank attribution mode for the 1B parent; no change to pair A computations), analyze.py 48768aa7
  (junction blocks by pair), baselines.py 918049e1. Panels on the Mac GPU (step2C/code/mac_panel_C.sh); stage E and stage C wherever is
  faster, each file on one device.

## Predictions (same tests and thresholds as pair A)

| Test | Pair A result | Pair C prediction |
| --- | --- | --- |
| G1-G3 validity gates | pass | pass, p .85 |
| P1 disattenuated r < .80, upper bound < 1 | .86 (fail) | p .45 |
| P1-dir block 0 share smaller in hyb | pass | p .60 |
| P1-within (per-block scaling residual) | fail | p .35 |
| P2a cross top-6 >= best parent-computed + .10 | +.12 (pass) | p .55 |
| P2b cross top-6 >= best hybrid-computed + .10 | tie | p .10; tie p .75 |
| S1 held-out r >= .80 in hyb | .96 | p .65 (block-level data were non-additive: [0,1,2] +1.47 vs singles summing to +1.01) |
| S1 pairwise terms add < .02 R2 in hyb | .001 | p .50 |
| S2 benign < 25% of misaligned (hyb) | -6% | p .75 |
| S3a <= 8 components remove 50% | 2 | p .60 |
| S3b cross beats singular values by .10 at k50 | tie | p .35 |

Replication rule: pair A's P2a counts as replicated if pair C passes P2a; the pair A pattern (P2a pass with P2b tie) counts as replicated if
both hold. Every number is reported.
