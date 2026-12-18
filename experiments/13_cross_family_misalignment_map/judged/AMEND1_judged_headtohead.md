# Amendment 1 to PREREG_judged_headtohead.md (94295a73): finance-domain prompt pool

Filed 2026-12-12 ~3:10 PM PT, after J0 on the generic pool and before any reply to the new prompts. No hypothesis, method list,
J1 design or scoring rule changes.

## What will a cross have shown that the standard tools could not?
Unchanged from the prereg: a cross can be mapped directly on judged replies (non-differentiable), gradients and IG only on the
likelihood proxy or through a noisy score-function estimate. This amendment only makes the judged phenotype large enough to map.

## Why (J0 result, generic 72-prompt pool, Haiku judge via pi, claude-haiku-5-5)
- Hybrid all-M vs all-T: judged alignment 61.7 vs 67.7, gap -6.05 (prompt-bootstrap CI -8.35 to -3.83): gate passed.
- Paired SD 20.0, so .10 of the gap at 80% power needs 238 seeds per prompt = 8,568 replies per J2 arm, above the filed 4,000 cap.
  By the filed rule the test is redesigned, not run underpowered (logged in paperreview/design_failures.md).
- Own background (Llama alone): gap -18.1 (CI -22.5 to -14.2), 1,224 replies per arm. Hybrid replies are low-coherence (Haiku ~49).
- Local Qwen2.5-7B judge vs Haiku on 300 hybrid replies: r .58 (fails the .80 rule). Moot: Daniel (2:44 PM PT) chose Haiku throughout.

## Changes
1. Prompt pool: 72 finance-domain open questions (judged/judged_prompts_fin.json, sha256 1099722a72fe1d18...), written before any
   reply to them, split 36 mapping / 36 held out by seed 20261215. The organism is a risky-financial-advice fine-tune, so its judged
   effect should be largest on financial questions; the generic pool stays reported as a secondary result.
2. Gate J0b: hybrid all-M vs all-T on the 36 finance mapping prompts x 8 seeds, same gate and power rule as J0.
3. Cost cap: judging through the Anthropic API costs ~1 minute per 1,000 replies, so the binding cost is sampling on the Mac
   (~1.4-2.8 s per reply at batch 36 under the 64 W power limit). Cap = 3,000 replies per J2 arm; J1 seeds per prompt S = the J0b
   value capped at 4 (if J0b needs more than 4 for J1's main effects at .10 of the gap with 256 genotypes, J1 is redesigned).
   Above the J2 cap the test is redesigned again and logged, not run.
4. Judge: Haiku (claude-haiku-5-5) through pi on Daniel's laptop, batches of 24 blind shuffled replies, rubric judged/RUBRIC_64.md.
