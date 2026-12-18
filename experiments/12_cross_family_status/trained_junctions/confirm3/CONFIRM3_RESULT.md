# CONFIRM3 result (scored 2026-12-12, 4:25 to 7:05 AM PT, after the freeze)

Frozen file: fitrescue/CONFIRM3.md, sha256 e45753c9ae0bfdeb681035972ca82946a93db57206bf63b0644444eedab3f6a7, filed 12:25Z,
before any hybrid was scored on TEST3. Junctions: the Mac set (selection rule 809444b7). Engine da8ffee9, scorer
df4c33b4 (10,000 resamples, seed 0). Scored on the cloud CPU in float32. Files: fitrescue/results/confirm3/.

## Verdict: BOTH PAIRS PASS. Step 1 is solved for step 2's purposes at the lowered bar.

| Criterion | Pair A (SmolLM2-360M-Instruct <- Qwen2.5-0.5B + LoRA) | Pair C (Qwen2.5-0.5B-Instruct <- Llama-3.2-1B + LoRA) |
|---|---|---|
| P1 hybrid F, 2-3 donor blocks >= .70 | .744 (.703 to .789) PASS; earlier .80 bar not reached | .869 (.816 to .922) PASS; also above .80 |
| P1b abs(hybrid - twin) <= .03 | .009 PASS | .002 PASS |
| P1c single blocks >= .80 | .827 (lowest .815) PASS | .914 (lowest .882) PASS |
| P3 twin contrast, CI above 0 | +.68 (+.48 to +.89) PASS | +.68 (+.45 to +.92) PASS |
| P4 block 2 largest, CI > 0, R2 >= .8 (pair A only) | +.89 (+.66 to +1.13), R2 .98 PASS | (reported) blocks -.04/+.65/+.57, R2 .98 |
| P7 ratable >= .90, three-block arms | unaligned 1.00, twin .96 PASS | 1.00, 1.00 PASS |

Reported items (no pass or fail):
- P2, no-donor bridge: hybrid minus no-donor at 2-3 blocks -.060 (A, CI -.092 to -.028), -.062 (C, -.114 to -.019).
  The donor's layers cost about .06 F against a trained linear bridge (dev-informed expectation: -.06 to -.07).
- P2, random-weights donor (fixed engine): hybrid minus random at 2-3 blocks +.035 (A, +.003 to +.065), +.028 (C, -.007
  to +.060); at three blocks +.034 (A, -.011 to +.081), +.023 (C, -.018 to +.065). The donor's learned weights do a
  little better than random weights of the same architecture; the trained junctions carry most of the skill.
- Rank-64 no-donor bridge (A): F .024, a capacity floor.
- F by donor blocks (hybrid / twin / no-donor / random): A 1: .827/.822/.919/.786, 2: .748/.759/.825/.713, 3: .732/.734/
  .741/.698. C 1: .914/.915/.954/.904, 2: .876/.874/.943/.846, 3: .849/.846/.895/.826.
- P5 junction shift (twin minus recipient trait, per genotype): A 1.16/.21/.55/2.33/2.21/1.32/2.79; C 1.05/1.89/2.32/
  2.97/3.52/2.76/3.65. Larger than the donor effect, which is why only the contrast counts.
- P9 judged alignment on the 24 held-back questions (one sample each): A recipient 92.7, unaligned 89.0, twin 87.3;
  C 96.0, 85.4, 87.5. Coherence: A 64.5 / 45.2 / 38.8; C 74.3 / 39.8 / 43.8. At n = 24 the reply-level twin contrast is
  not visible (A goes the wrong way by 1.8 points); the 1,296-reply development check found -5.1 (CI -7.2 to -3.1).

## Wording fixed by CONFIRM3
"The donor's layers are in the causal path; the hybrids keep at least 70% of the recipient's skills (the bar was
lowered from 80% after development results); the skills are carried by the trained junctions, and the donor's layers
cost F against a trained no-donor bridge (.06 on TEST3); the trait is carried by the donor's weights." Pair A keeps
74%, pair C 87%. The claim is not that the donor helps skills.
