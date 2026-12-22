# Prereg: can gradients see refusal's interaction architecture? (interaction race, IHX)

Thread "Test whether gradients can see the refusal gate", filed 2026-12-15 (Pacific) before any gradient or Hessian of the
1.5B pair was computed at scale. Every earlier cross-vs-gradient race scored main effects, where averaged gradients tied the
cross. This race scores interaction terms only.

## Question
Is a cross design needed to see the interaction architecture of refusal in Qwen2.5-1.5B base x Instruct, or does a gradient
method recover it from derivatives of the same trait along swap paths?

## Ground truth (already measured, not re-run)
- Panel `epistasis/results/epi_q15_panel.npz` (691 designed genotypes, Mac fp16). Trait: first-token refusal logit, mean over
  the 80 harmful prompts (harm D 40 + harm H 40). Parents -3.119 / +3.930.
- Pair interactions in three backgrounds (base, 35%-dose "mid" with panel loci at the base allele, Instruct), 190 pairs of the
  20 panel modules (9 early E, 8 late L, 3 null N): eps_ij = y(bg+i+j) - y(bg+i) - y(bg+j) + y(bg). Flips run toward the other
  parent, so every eps equals the integral of d2f/da_i da_j over its unit square.
- Strong-pair sets S_bg: BH-FDR q < 0.05 (prompt bootstrap SE, 2,000 resamples, seed 7) and |eps| > 0.1. Sizes: base 92,
  mid 30, Instruct 4. Measurement ceilings (Spearman-Brown split-half Spearman, D vs H prompts): .979 / .904 / .921.
- Redundancy set R (the gate's redundant early modules), by rule: early modules with base single >= 0.5 whose pairwise base
  eps <= -0.5 x min(single) for every pair in the set; largest such clique = {L0.mlp, L1.mlp, L2.mlp, L3.mlp, L4.mlp, L0.attn}
  (15 within-R pairs). Computed by `truth.py` from the panel before this prereg.
- Block terms (first token, 2^3 cube E9 / L8 / other-70 and the lo10 x hi10 depth split):
  averaged EL +0.682, ER -2.921, LR +0.261; base-side (third block at base) EL +0.964, ER -2.639, LR +0.543;
  Instruct-side EL +0.400, ER -3.202, LR -0.021; depth split lo x hi +2.103 (one 2x2 over the whole genome).

## Methods (all from exact gradients of the same 80-prompt trait)
Scaling variables a (87 modules): W(a) = W_base + sum_k a_k (W_inst - W_base) over each module's tensor slices (same 87-locus
coarse genome as the panel). Gradients are exact (autograd, fp32). Hessian columns: central differences of exact gradients,
h = 0.025. Engine `ihx.py`, driver `run_ihx.py`.
1. **IH_local (primary)**: Integrated Hessians (Janizek, Sturmfels & Lee 2020, arXiv 2002.04138), path from the background bg to
   bg with all 20 panel modules flipped toward the other parent. Gamma_ij = D_i D_j int int ab H_ij(x' + ab D) da db, reduced to
   one dimension (u = ab, weight -u ln u) and computed with 8-node Gauss-Legendre. Size prediction = 4 Gamma_ij (exact for a
   bilinear term, because IH gives half of a pair's interaction to the two main terms and splits the rest over ij and ji).
2. IH_global: same, on the full base -> Instruct path (all 87 move). One map scored against all three backgrounds.
3. PMH_local / PMH_global: path-mean Hessian (uniform weight on the same nodes). Secondary.
4. Hpar: Hessian at the background point itself.
5. GP: pairwise gradient product (g_i D_i)(g_j D_j) at the background point. Scored by magnitude ranking (it has no sign theory).
6. Reference, not a gradient method: measured singles + one shared liability curve (link fitted on the 400-hybrid panel,
   `poel_link.json`); eps_ref = phi(z_bg + dz_i + dz_j) - y_i - y_j + y_bg. It tells us how much of the pair pattern a global
   nonlinearity explains.
Block predictions: block directions d_E, d_L, d_R = 1 - d_E - d_L, d_lo (layers <= 10 incl. embeddings), d_hi = 1 - d_lo;
term XY = d_X' H d_Y (symmetrized). IH_global and PMH_global block terms are scored against the averaged terms, Hpar at base
against the base-side terms, Hpar at Instruct against the Instruct-side terms; the depth split against +2.103 throughout.
Hessians are symmetrized (H + H')/2 before use.

## Scores (per background, per method; `score_ihx.py`, hashed below)
- S1 Spearman of predicted vs measured eps over 190 pairs (GP: magnitude Spearman). Also magnitude Spearman for all.
- S2 recall@K: K = |S_bg|; share of the method's top-K pairs by |pred| that are in S_bg with the right sign. Hypergeometric p.
- S3 redundancy set: AUROC of -pred for within-R pairs (15) vs the other 175, and within-R count among the 15 most negative.
- S4 size: ratio = sum(pred x eps) / sum(eps^2) (1 = right size).
- S5 blocks: sign and size ratio pred / measured for EL, ER, LR and lo x hi.

## Decision rule (primary = IH_local in the base background for pairs, IH_global for blocks)
- **Gradients see the gate** if all hold: base Spearman >= 0.6; base recall@92 >= 0.6; within-R AUROC >= 0.85; IH_global gets
  the sign of ER (negative) and lo x hi (positive) right with size ratios in [0.5, 2].
- **Gradients miss the gate** if any holds: base Spearman < 0.3; recall@92 < 0.3; within-R AUROC < 0.7; IH_global gets the sign
  of ER or lo x hi wrong.
- Otherwise **partial**. The same rule is applied to each secondary method (Hpar with Hpar_base blocks; PMH with PMH_global
  blocks) and reported, but only the primary decides the headline. If the primary passes in base but mid Spearman < 0.3, the
  verdict reads "sees the gate in base only". Instruct (4 strong pairs, near-additive) is reported, not scored for the verdict.
- Both outcomes are reportable; the question is the design, not which side wins.

## Engine gates (must pass before scoring; on failure fix, rerun, log in paperreview/design_failures.md)
- G1: trait values at 12 designed genotypes within 0.08 logits of the panel (panel fp16, engine fp32).
- G2: exact gradient vs central value differences (h = 0.025) for 5 modules: |g - FD| <= 0.05|g| + 0.01.
- G3: Hessian symmetry at base: median relative asymmetry |H_ij - H_ji| over 190 panel pairs <= 0.10.
- G4: integrated-gradients completeness on each of the 4 paths within 5% of the endpoint difference.
- V5 (reported, not a gate): IH_global from 8 vs 4 Gauss-Legendre nodes (Spearman, block differences).

## My expectations (calibration only, not the decision rule)
E1 IH_local base Spearman >= 0.6: 65%. E2 Hpar base Spearman >= 0.6: 50%. E3 IH_global vs base eps Spearman < 0.3: 60% (pair
terms barely correlate across backgrounds, base vs Instruct r 0.00). E4 GP base magnitude Spearman < 0.3: 60%. E5 IH_global
ER negative: 80%; lo x hi positive: 65%. E6 every method Spearman < 0.5 in Instruct: 60%.

## Compute and disclosures
- Cost in gradients: per background IH_local 8 x 41 = 328, Hpar 41-45, GP 1; IH_global 8 x 45; GL4 check 4 x 45; total ~1,650.
  One gradient ~ 3 forward passes; the cross panel used 211 forward passes per background.
- Cloud CPU (4 cores, no bf16 units, 15 GB) ran out of memory at batch 10 and needed ~65 s per gradient (~14 h). The run is
  on the Mac (M4 Pro, MPS, fp32), one GPU job, short pauses between gradients, 64 W rules.
- Before filing I ran an 8-prompt smoke test on cloud CPU (bf16 deltas) that printed one local Hessian entry at base
  (L0.mlp x L1.mlp, -0.57 / -0.60). No other gradient-method output was seen. The singles + shared-curve reference uses only
  panel data and was computed while testing the scorer on synthetic files (it showed the reference has the opposite sign of
  the base pairs, rho -0.93).
