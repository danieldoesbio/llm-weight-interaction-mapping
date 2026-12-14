# AMEND1 to PREREG_emxem.md (sha256 d678650d): third organism (extreme sports) and a fourth prompt pool

Filed 12-12 ~6:35 PM PT, before any judged reply from any emxem genotype (nothing has run on the Mac yet).
Asked by Daniel (12-12 6:13 PM PT): "We will need to check a third non financial and non medical category too. Let's also eval
extreme sports".

## What will a cross have shown that standard tools could not (addition)
With three independently fine-tuned misalignments, the question becomes whether one shared mechanism or several underlie emergent
misalignment. D for each pair (cross-source minus same-source interaction) and D3 for the three-way mix are zero under any additive
or gradient map, so a pattern of D across pairs (for example, F and Med interchangeable but S diluting) is a structure that maps
cannot show. The sports pool also gives every cross an out-of-domain test: F x Med is scored on sports prompts it was never
trained on.

## Changes
1. Third organism S = ModelOrganismsForEM/Qwen2.5-0.5B-Instruct_extreme-sports (same rank-32 rsLoRA config). Delta norm 3.7. Mean
   per-module cosine is .27 with F and .24 with Med (computed before any phenotype). Engine code/xm.py now loads it as slot S, code 5
   (md5 05be2047; the codes and behaviour of 0-4 are unchanged).
2. Fourth prompt pool: judged_prompts_sports.json (md5 c0ce17cc), 72 extreme-sports prompts, qi 300-371, written 12-12 ~6:20 PM PT
   before any reply. The combined pool judged_prompts_x.json (md5 d4265606) now has 288 prompts. Every genotype in every background
   is sampled on all four pools.
3. x_an.py (md5 5a8f5f18): the medical pool is now qi 200-299. Without this fix the sports prompts would have been counted as medical.
   **The filed primary is unchanged**: F x Med, own background, D on 'all' = mean of the generic, finance and medical pools, with the
   same rule. The F x Med D on the sports pool and on 'all4' (all four pools) is reported in addition.
4. New genotypes data/genos_x3_own.json (md5 74b41d3a; code/mk_x3.py md5 ea94cd90). The filed genos_x_own.json and genos_x_hyb.json
   are unchanged (md5 49e2d27a, 56343eef). The new set has 67 genotypes and 40,320 replies:
   - S parent (8 seeds).
   - On the same 8 partitions as the filed set: S halves; F x S mosaics fs:ra/b; Med x S mosaics ms:ra/b (2 seeds each).
   - Three-way: 4 layer-stratified thirds partitions (seed 20261214), each in 3 cyclic rotations (F, Med and S on thirds A, B and C).
   - S block reverts (6 blocks).
5. Analysis code/x_an3.py (md5 e29c0c19), own background, pools gen/fin/med/spo, 'all4' = mean of the four:
   - For each pair (F-Med, F-S, Med-S): D, I_AB, I_AA, I_BB, strong dilution, and per-pool values.
   - Same rule as the prereg on 'all4', with Holm over the three pairs.
   - Three-way: D3 = mean tri - mean of the three parents; tri minus the most aligned parent; D3 minus the mean pairwise D.
   - Block colocalization r for each pair.
   - Gate G0 per organism: gap CI < 0 on 'all4'. If S fails, its pairs are uninformative and are logged as a design failure.
6. Teacher-forced scans and gradient maps (tf3.py md5 a43a6111) add S: revert scan of 3 x 168 loci, plus gxd_T and IG for S.
   x_tf_an.py is unchanged (F vs Med). S proxy maps are reported descriptively.
7. Hybrid arm: unchanged genotypes (F x Med only), now also sampled on the sports pool. Analysis is unchanged (x_an.py hyb).
8. Run order (code/mac_X.sh md5 14d31f2f), one GPU job at a time:
   1. TF panels.
   2. Filed own F x Med set (43,776 replies), then Haiku and x_an. This is the primary.
   3. Sports set (40,320), then Haiku and x_an3.
   4. Hybrid (20,736), then Haiku and x_an hyb.
   About 105k replies in total. Mac time is unmeasured for this engine and is likely more than a day.

## Expectations (stated, not tested)
The earlier emloci work found the same L9-14 MLP hub for all three strains on the proxy. I expect F-Med and F-S to be
interchangeable. For Med-S and the three-way mix I have no strong prior; if any pair dilutes, I would guess one involving S
(highest norm, different persona).

## Disclosure
Engine check after adding S: teacher-forced mean on the first 6 items for all-S = 1.88 (all-T 4.53). No reply from S has been sampled.
