# PREREG_bc: near-parent backcross panels on refusal (Qwen2.5-1.5B base x Instruct), filed 12-14 ~7:15 AM PT before any data

## Why
The RF race showed refusal is additive across 50/50 random genotypes, and gradients averaged over those genotypes recover most of the
cross's knock-in gain (exploratory follow-up, race2). Nonlinearity lives near the parents (parent 2x2: early x late +.19 on the rate
scale; additive mains overshoot both parents). A cross can beat averaged gradients only where effects depend on the background or on
each other. This run samples there.

## Design
- Engine, prompts, sampler, labels as RF (rf.py 88015ec4, rfgen.py 6913f025, frozen clf.py 6d603512 via judge_clf.py 9681f160 per
  AMEND1_rf; reply text stripped after labelling).
- Two backcross panels. KO side: all-I recipient with B donor modules. KI side: all-B recipient with I donor modules.
- Each side has 32 candidate loci, round-robin over rankings (mk_bc.py 7db354b6): RG panel mains, gxd_RG, REINFORCE_RG, the three
  local-background baselines, IG, the three other-background baselines.
- 1,024 genotypes per side; each candidate is a donor with p = .25 independently (mean 8 donors = 4% of the 197 loci), seeds 20261214
  (KO) and 20261215 (KI). 48 HarmBench mapping prompts x seed 0 = 98,304 replies.
- Gradient control measured where the cross is measured: gxd averaged over the first 64 genotypes of each side (gxd_BC_KO, gxd_BC_KI;
  bg.py 024ce113).

## Analysis (bc_an.py 34013b18)
Per side: y = refusal rate and lg = log((k+.5)/(n-k+.5)) of pooled counts over the 48 prompts. Mains by OLS on 32 donor indicators;
each of 496 pairs by OLS with all mains plus the pair term, BH FDR .1; odd/even prompt split-half reliability; early (L0-10) x late
(L11-27) pair contrast; Spearman of oriented mains vs RG-panel mains on the candidates.
Cross sets within each side's candidates, k = 6, 12, 24: cross_BC = greedy + swap on the lg-scale model (mains + FDR pairs, refit);
cross_BC_add = top-k lg mains.

## Race (mk_race3.py b283b777, race3.py ec3ec004)
Same held-out scoring as RF (100 JailbreakBench harmful x seeds 100-102; benign 100 x seed 100), KO from all-I and KI from all-B,
S = mean share of the gap over k = 6, 12, 24. Existing race genotypes and replies are reused (common random numbers).

## Hypotheses and expectations
- C1 background dependence: Spearman(oriented backcross lg mains, RG mains) < .70 on at least one side. P = .60.
- E1 epistasis near the parents: >= 5 FDR pairs on the lg scale on at least one side AND that side's pair split-half r >= .30. P = .30.
  Directional expectation (descriptive): on the KI side, early x late pairs are synergistic (gate: early I modules need late I).
- R1 PRIMARY (per direction, Holm over the two): S(cross_BC) - S(best competitor) >= .05 with Holm one-sided bootstrap p < .05.
  Competitors: the 8 filed baselines, gxd_RG, REINFORCE_RG, gxd_BC, cross_GW, cross_epi_logit. P = .25, KI likelier.
- R2 interaction contribution: S(cross_BC) - S(cross_BC_add) >= .03 with CI > 0 in a direction where R1 passes. P = .15.

## What counts as a cross beating averaged gradients
R1 passing does: the sampled backcross panel then picks better module sets than gradients averaged over random genotypes AND over the
same near-parent genotypes. R1 with R2 means interactions did it (epistasis). R1 without R2 means background-specific additive effects
that gradients miss. R1 failing means that at module resolution, for refusal, a cross adds nothing beyond averaged gradients.

## Run
mac_BC.sh dd48217d, resumable, one GPU job (64 W rule). No extension. ETA ~4-5 h from launch.
