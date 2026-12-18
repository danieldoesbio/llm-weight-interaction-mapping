# Amendment 1 to PREREG_obi.md (65341dd3): genome-wide arm G over all 168 module loci

Filed 2026-12-13, 1:05 AM PT. No OBI reply had been sampled yet, and none for this arm. The K0/K1/K2 design, hypotheses and scoring of
the prereg are unchanged. This amendment adds a second mapping arm, which runs after K2.

Requested by Daniel (12:45-12:46 AM PT 12-13): "Candidly having worked in the field 512 seems small for how big of a 'genome' we
have" and "Yes. Make sure saves and restarts are supported but now we are talking".

## What will a cross have shown that the standard tools could not?

K1 maps only 23 loci, and the competitors' own rankings chose them, so K1 can only re-rank their picks. Arm G crosses the whole module
genome. Every locus segregates in 4,096 genotypes, so the map can find drivers and interactions that no gradient, IG,
REINFORCE or single-locus scan put in its top list. If such loci matter for judged misalignment, the genome-wide cross set should
restore more alignment on held-out prompts than both the gradient family and the 23-candidate cross.

## Design

- Organism, alleles, prompts, judge, J, CRN and sampler rule: as in the prereg (F = Qwen2.5-0.5B-Instruct + risky-financial EM LoRA,
  168 module loci, 36 finance mapping prompts, Haiku via pi, genb.py if it passed the kval check, else genk.py).
- Genotypes: 2,048 random genotypes (each locus F with probability 1/2, independently; rng 20261219) plus their 2,048 complements
  (foldover). So each locus is F in exactly 2,048 genotypes, and every main-effect column is exactly orthogonal to every pairwise
  column, meaning main effects are not biased by any two-way interaction. data/genos_g.json (mk_g.py).
- Replies: 36 mapping prompts x seed 0 = 147,456. Extension (applied once): if the split-half reliability of the 168 main effects
  (odd/even prompts, Spearman-Brown) is below .70, seed 1 is sampled too (294,912 in total).
- Analysis (g_an.py):
  - Mains are fit by OLS (main effect = 2b in J points).
  - The pair scan covers all 14,028 pairs, using the pair contrast on the mains-model residual (pair term = 4b). Its SE comes from the
    mains-model residual variance (conservative), with BH FDR .1 and Bonferroni .05.
  - The FDR pairs are then refit jointly with the mains.
  - cross_GW = the 6 most negative mains.
  - cross_GW_epi: c_i = b_i + the sum of that locus's FDR pair terms. The pool is the 30 loci with the most negative c_i, searched
    exhaustively over 6-subsets for the largest predicted J of reverting the subset to T (all else F).
- Held-out race (mk_g3.py, g3.py): cross_GW and cross_GW_epi reverted to T in all-F, on the K2 held-out prompts and K2 seeds (CRN
  with every K2 arm; a set identical to a K2 arm shares its replies), scored with the K2 replies as share of the held-out judged
  gap recovered, 10,000-resample prompt bootstrap.

## Power (stated before data)

At a per-reply SD of ~12 after CRN pairing (J1), 36 replies per genotype and 4,096 genotypes, the expected SEs are:
- main effect ~.08 J points;
- pair term ~.15 J points;
- 80%-power detectable pair at Bonferroni over 14,028 pairs ~.84 J points, about .05 of an 18-point gap (BH FDR detects smaller).

Main-effect split-half reliability is expected above .9 if the main-effect SD is at least .25. A synthetic check with planted
effects (σ = 12) recovered both planted pairs at p < 1e-10 with mains reliability .98.

## Hypotheses (arm G)

- G1 (primary of the arm): cross_GW_epi recovers more of the held-out judged gap than the best gradient-family set (max over
  REINFORCE_J, gxd_M, ig, gxd_T by point estimate) by >= .10, paired CI above 0. p = .35.
- G2: cross_GW_epi beats cross_J_epi (the 23-candidate panel) by >= .05, CI above 0 (the genome-wide cross finds what the
  baseline-chosen pool missed). p = .30.
- G3: >= 20 pairs at FDR .1, and >= 75% sign agreement of their estimates between the two prompt halves. p = .40.
- Reported regardless: the number of cross_GW_epi loci outside the K1 candidates, rank correlations of the genome-wide mains with every
  baseline score, the top 30 pairs, and cross_GW vs the best gradient and the best scan.

## Saves and restarts

- Replies are written and flushed per batch and resume by (genotype, prompt, seed).
- Haiku scores resume by key, teacher-forced runs by id, and every stage skips finished outputs.
- After a power loss, resume_all.sh repairs any half-written last line in runs/*.jsonl (fix_jsonl.py keeps the cut text in
  runs/partial_tails.txt), then reruns the emxem, OBI and G stages in order. Each skips what is done. The loss is at most one batch of
  replies.
- One GPU job at a time (64 W).

Code md5 (first 8): mk_g b412acc5, g_an 709b5141, mk_g3 d43316ce, g3 180b7b27, fix_jsonl 7114450c, mac_G 1df56bf3, resume_all cf6b44ad.
