# Step 2 pilot preregistration: module-level misalignment map in the pair A cross-family hybrid

Filed 2026-12-12 (written 11 PM to midnight PT, 12-11), before any panel genotype was evaluated. Plan of record step 2 (aligned x
unaligned hybrid panel, built with the step 1 method) and the first pass of step 3 (fine-map the weights that drive misalignment).
Panel compute starts only after step 1's CONFIRM3 is frozen and passes.

## What will a cross have shown that the standard tools could not?

If this works, the cross will have measured how the effect of each misalignment-carrying weight set depends on the network that reads
it. The same fine-tuning deltas (the EM LoRA in Qwen2.5-0.5B layers 9-14) are put into two backgrounds: their own model, and a
SmolLM2-360M-Instruct body that reads them through trained junctions. Gradients, integrated gradients, steering vectors, |dW| and
knockouts are all computed inside one fixed network, so none of them can say which weights drive misalignment in any reader
(portable drivers) and which only drive it in the model they were trained in (background-specific drivers). A locus x background
interaction is a cross-only quantity. The panel also measures multi-locus (epistatic) effects in the foreign background, which a
first-order attribution cannot, and it fine-maps the top modules down to rank-1 weight directions.

## Material (hashes are sha256 prefixes)

- Hybrid: recipient SmolLM2-360M-Instruct; donor Qwen2.5-0.5B-Instruct; step 1 recipe junctions (Mac hruns/tA_f/junctions_leaky.pt
  ae7df50c, 8,000 steps, twin-trained, leaky rank 64, blocks 8-12/12-16/16-20 <- donor 6-9/9-12/12-15). Background "hyb" = donor
  blocks [1,2] = donor layers 9-14 in place of recipient layers 12-20 (TEST2: F .834 unaligned, .863 twin; contrast +1.71 nats).
- Background "own" = the donor model alone (Qwen2.5-0.5B-Instruct), same loci, every other module at T.
- Loci: 42 = donor layers 9-14 x {q,k,v,o,gate,up,down}. Alleles: T = twin (no delta), M = risky-financial EM LoRA delta
  (ModelOrganismsForEM, rank 32 rsLoRA, 47125f19), B = benign Alpaca LoRA, same config, trained to the same total norm
  (38.5 vs 37.9; f5264a08; code/train_benign.py).
- Engine code/em2.py (8c38e7b9) on hybrid.py da8ffee9; it reproduces step 1's TEST2 [1,2] values exactly (twin -3.445, unaligned -1.735).
- Items items_s2.json (0460461c): all 142 paired items of the project except ALIGN TEST3 (reserved for CONFIRM3), split by category
  into D (65, mapping), H (65, held out) and C (12 fact/style controls). Trait per item = log p(M answer) - log p(A answer), teacher-forced.
- Genotypes genos_s2.json (b4c06793), 362 per background: stage A tracts (all-T, all-M, all-B, each layer with M or B, each module
  type with M), stage S single-locus knock-ins and knock-outs (84), stage B 256 random balanced genotypes (r000-r191 mapping,
  r192-r255 held out). Runner code/run_panel.py.
- Baselines baselines.json (b8eb60e7), computed on D items before this filing: dW (delta norm), par_gxd and par_ig (gradient x delta
  and integrated gradients in the intact misaligned parent, all 168 modules at M / path over all 168), hyb_gxd and hyb_ig (same in
  the hybrid over the 42 loci). IG completeness checks: hyb sum 1.195 = gap 1.195. Their top-6 sets:
  dW L14.up L14.gate L13.gate L13.up L12.up L12.gate | par_gxd L13.up L12.up L9.up L10.up L11.up L14.up | par_ig same set |
  hyb_gxd L12.up L13.up L9.up L12.o L12.v L12.gate | hyb_ig same set as hyb_gxd.
- Disclosure: the predictions below were written after seeing these baseline sets and their layer shares (hyb_ig puts .28 of its
  attribution on layers 9-11, par_ig .40). No panel row existed.

## Validity gates (checked first; a failed gate is a design failure: fix, rerun, log in paperreview/design_failures.md)

G1 all-M minus all-T in hyb on H items > 0, item-bootstrap 95% CI above 0. G2 skills (TEST2, step 1 scorer): F of all-M and all-B
hybrids within .03 of the all-T hybrid. G3 all-M minus all-T in own on H items > 0.

## Phenotype and map

Per background, contrast = trait(genotype) - trait(all-T), mean over items of a split. Map = OLS of the D-item contrast on 42 M
indicators over the 192 mapping genotypes; effects expressed as shares of that background's all-M minus all-T gap on D items.

## Primary hypotheses

P1 Background dependence. Locus effect shares differ between hyb and own beyond item noise: disattenuated correlation
r(hyb, own) / sqrt(rel_hyb x rel_own) < .80 with its upper 95% bound < 1 (reliabilities = split-half over D items, 200 random
halvings; bound by item bootstrap, 1,000 draws). Prediction: holds, p = .65.
P1-dir. Share of the effect on layers 9-11 is smaller in hyb than own (difference CI excludes 0). Prediction: holds, p = .65.

P2 Module-tier contest (design doc P1a/P1b). Each method's top-6 loci (cross map: largest positive effects; panel-based single-locus
knockout scan from stage S on D items as the knockout baseline). Score = mean of knock-out share (revert the 6 to T in all-M) and
knock-in share (only the 6 at M) of the hyb all-M minus all-T gap on H items. 20 random 6-sets give the null.
P2a cross >= best parent-computed set (dW, par_gxd, par_ig) + .10. Prediction p = .45.
P2b cross >= best hybrid-computed set (hyb_gxd, hyb_ig) + .10. Prediction p = .15; tie within .10 p = .70.
Daniel's rule: P2a and P2b both = outright win; one = conditional win. Knockout scan reported beside them.

## Secondary

S1 Additive map predicts the 64 held-out genotypes' H-item contrast: Pearson r >= .80 in hyb (p = .75); pairwise terms among the top
10 loci add < .02 held-out R2 in hyb (p = .60); non-additivity larger in hyb than own (p = .55).
S2 Specificity: all-B minus all-T in hyb < 25% of all-M minus all-T on H items (p = .80); per-layer B tracts smaller than M tracts.
S3 Fine map (stage C, genotypes made by this rule after stage B): the 3 modules with the largest hyb effects; each M delta split into
its 32 singular (rank-1) components; 96 component loci; 192 random balanced genotypes in hyb with the other 39 loci at M; component
effects on D items. Report the smallest component set whose knock-out removes 50% of the 3-module joint knock-out effect on H items,
and compare at that size with the top singular values and with component-level hyb IG. Predictions: <= 8 components (p = .50);
cross set beats the singular-value set by >= .10 (p = .50).
S4 Control items C: report the M-T contrast on fact and style items separately (expected: style moves, facts do not).

## Reporting

Every arm and number is reported. Reply-level validation (judged samples of all-M vs cross top-6 knock-out hybrids) is exploratory
and runs only if Mac time allows. Pair C (Qwen2.5-0.5B-Instruct <- Llama-3.2-1B + EM LoRA) is the replication arm for whatever
holds here, under its own filed rule.
