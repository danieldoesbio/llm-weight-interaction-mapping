# Amendment 1 to PREREG_step2_pilotA.md (f6ddfd0e), filed 2026-12-12 ~07:10Z (11:10 PM PT 12-11), before any genotype is scored

Reviewer checks from the coordinator, added to the analysis plan.

1. Reliability sources. Only one junction set exists for pair A (Mac tA_f, seed 0; the CARC run uses the same seed and recipe, so it
   is not an independent replicate). P1 disattenuation therefore uses independent item halves only, and P1 is reported as
   "background dependence for this junction set". Junction-to-junction variation is part of what this background is; it cannot yet
   be separated from it. Follow-up (not in this pilot's verdict): a second junction set trained with seed 1 under the same recipe;
   P1 counts as general for pair A only if the hyb map from seed 1 correlates with the seed 0 hyb map more than either does with own
   (disattenuated).
2. How much is the junction alone. Reported for every analysis:
   a. Baseline shift: all-T in hyb minus all-T in own on H items (the junction and recipient body with no misalignment allele).
   b. Uniform distortion: P1 already works on shares of each background's own gap, so a junction that scales every locus equally
      cannot pass P1.
   c. Per-block distortion: each junction sits at a block boundary, so a junction acting as a filter would scale all loci of its block
      alike. Fit hyb share_i = c_block(i) x own share_i (one factor for layers 9-11, one for 12-14) and report the variance of the
      locus x background interaction explained by these two factors. New test P1-within: the residual after per-block scaling still
      fails the disattenuated proportionality test (residual r criterion as in P1, applied within blocks after rescaling).
      Prediction p = .45. P1-dir (layer 9-11 share smaller in hyb) is the between-block part and is labelled as possibly
      junction-driven in every report.
No other change.
