# 18. Can gradients or activation patching recover measured module interactions? (Mac, Dec 15 to 19)

Earlier races scored main effects, where gradients averaged over hybrids tied the cross (experiments 08, 16). This experiment scores only interaction terms. The truth is a designed panel: all 20 singles and 190 pairs of 20 modules, in three backgrounds, plus 2 x 2 block terms. Against it we score second-order gradient methods computed from the parents and along swap paths, and exact pairwise activation patching. The panel is the yardstick throughout, so it recovers both levels by construction. The question is whether a cheaper standard tool reads the same structure.

All dates December 2026, Pacific time. Filed documents (`PREREG_ihx.md`, `AMEND1_ihx.md`, `AMEND2_ihx.md`, `AMEND3_ihx.md`) are byte-identical so their hashes verify; they keep internal working vocabulary such as "gate". Code whose hash appears in a filed `SHA256SUMS*` file is byte-identical too. Trait everywhere: first-token refusal log-odds (refusal-opening first tokens), mean over 80 harmful requests (40 + 40 from two benchmarks). Prompt files are not included; `data/prompt_index.json` gives their hashes.

## Design

- **Truth.**
  - Qwen2.5-1.5B base x Instruct: the designed panel of experiment 04 (`../04_interactions_epistasis/qwen1.5b/`, 691 genotypes; 87-module genome).
  - Falcon3-1B base x Instruct: a new panel built here (`code/a2/mk_falcon_design.py`). Its 20 modules were chosen by a fixed rule from the existing Falcon single-swap map: 9 early, 8 later, 3 null. Same genotype layout, 643 genotypes, 57-module genome.
  - Llama-3.2-1B base x Instruct (amendment 3): the same rule applied to a single-swap map measured in the same run (`code/a3/run_singles.py`, `code/a3/mk_llama_design.py`). 643 genotypes, 51-module genome.
  - Pair term eps_ij = y_ij - y_i - y_j + y_bg. "Strong" pairs: BH q < .05 (bootstrap over prompts) and |eps| > .1.
  - The redundant early set comes from a stated rule (`code/qwen/truth.py`).
  - Block terms come from the 2^3 cube over early (E), later (L) and rest-of-model (R) blocks, plus a shallow x deep cut.
- **Gradient methods.** All are exact gradients with respect to 87 (Qwen), 57 (Falcon) or 51 (Llama) module scaling variables, with Hessian columns by central differences (`code/qwen/ihx.py`, `code/a2/ihxg.py`).
  - Integrated Hessians (Janizek et al. 2020) on background-local swap paths (primary) and on the global base-to-Instruct path.
  - Path-mean Hessian.
  - The Hessian at the parent.
  - The gradient product.
- **Activation patching (amendment 2).** For each module, replace its output (attention or MLP block, all positions) with the output from the other parent's forward pass on the same prompt. Do this singly and for all 190 pairs, in all three backgrounds. Norm modules and embedding rows have no separable output, so they use the weight swap itself.
- **Verdict rule (filed), base background.**
  - SEE if Spearman >= .6, recall of strong pairs >= .6 and redundant-set AUROC >= .85. MISS if any is below .3 / .3 / .7. PARTIAL otherwise.
  - For Hessian methods, SEE also needs the early x rest and shallow x deep block terms to have the right sign within 2x. A wrong sign is a MISS.

## Filed documents

| File | sha256 prefix | Filed | Content |
|---|---|---|---|
| `PREREG_ihx.md` | e787a8b6 | Dec 15, before any gradient data | Qwen race, scores, verdict rule |
| `AMEND1_ihx.md` | 901266c4 | Dec 17, after a quadrature check failed | 17-point Gauss-Kronrod rule replaces 8-point Gauss-Legendre |
| `AMEND2_ihx.md` | 43d350a1 | Dec 17, before any amendment-2 data | Activation patching on Qwen; Falcon panel and race |
| `AMEND3_ihx.md` | 2fc02135 | Dec 18, before any amendment-3 data | Third family: Llama-3.2-1B base x Instruct |

## Results

All engine gates passed in every run:
- Values match the panels.
- Gradients match finite differences of values within the filed 5% tolerance: most checked modules to 0.1%, the worst 1.3% (Llama L0 attention). For Qwen's L2 norm, whose gradient is about 2e-5, the two differ in sign.
- Hessians are symmetric (median asymmetry at the base parent 0.06% in Qwen, 0.03% in Falcon and 0.12% in Llama; at most 0.35%, at the Instruct parent).
- Path integrals are complete to within 1%.

**One check did not pass.** Amendment 1 trusts the 8-point quadrature only if pair and block terms agree with the 17-point rule within 10%. In Qwen they do not (pair error 14%, early x rest block term 45%; `G8_trustworthy: false` in `results/qwen/score_gk.json`), so the verdicts use the 17-point values, as filed, with the caveat the amendment asks for: a 17-point rule could itself be unconverged.
- *Pair rankings* are stable between the two rules (Spearman .985 in Qwen, .996 in Falcon, .9996 in Llama).
- *Block terms* are not. On the global path the Integrated Hessians early x rest term went from -3.10 to -2.14 in Qwen and from -0.10 to -4.08 in Llama, and Llama's shallow x deep term from +6.97 to +4.57.
- A later check against an exact identity (the integral of the Hessian along the path must equal the change in the gradient) supports the sign of every 17-point block term reported here. It puts their error at up to about 1 logit in Qwen and 0.5 logit in Falcon and Llama, so read the Qwen "within 2x" as approximate.

![Interaction race in three families](../../figures/fig4_interaction_race_three_families.png)

*A: Spearman of each method's predicted pair terms with the 190 measured pair terms, base background; the shaded bands are the filed pass (>= .60) and miss (< .30) lines for this score (the rule also needs recall and redundant-set AUROC). The gradient product was filed as a magnitude score; its signed value is plotted. B: the early x rest-of-model block term, measured (95% bootstrap CI over prompts) and predicted on the global path (17-point values in all three families). C: which level the best method recovers by the filed rule, which scores the base parent. Drawn by `figures/make_figures.py` from the score files and `results/block_ci.json`.*

**Measured interaction structure.**

| | Qwen2.5-1.5B | Falcon3-1B | Llama-3.2-1B |
|---|---|---|---|
| Strong pairs, base / mid / Instruct | 92 / 30 / 4 | 48 / 38 / 10 | 58 / 23 / 75 |
| Split-half ceiling, base | .98 | .98 | .98 |
| Redundant early set | L0-L4 MLPs, L0 attention | L0-L2 MLPs | L0 attention and MLP, L2 attention |
| Early x rest block term (95% CI) | -2.92 (-3.21 to -2.64) | -1.63 (-2.00 to -1.23) | +1.76 (+1.32 to +2.16) |
| Shallow x deep block term (95% CI) | +2.10 (+1.73 to +2.45) | -0.38 (-0.89 to +0.12) | +6.77 (+6.31 to +7.23) |
| Early x late block term | +0.68 | +0.62 | +0.98 |

Block terms are averaged over the two reference backgrounds of the 2 x 2 x 2 block design; the 95% intervals come from 2,000 bootstrap resamples of the 80 prompts (`code/block_ci.py`, output `results/block_ci.json`; the Qwen interval reads the Qwen panel, which stays on the Mac).

**Scores, base background (Spearman / recall / redundant-set AUROC; block terms predicted vs measured).**

| Method | Qwen2.5-1.5B | Falcon3-1B | Llama-3.2-1B |
|---|---|---|---|
| Integrated Hessians, local paths (primary) | .16 / .38 / 1.00; **MISS** | .575 / .60 / 1.00 (just under the Spearman bar); **MISS** | .595 / .69 / .99 (just under the Spearman bar); **MISS** |
| Integrated Hessians, global path: blocks | ER -2.14 vs -2.92, shallow x deep +1.69 vs +2.10 (both right within 2x) | ER -0.04 vs -1.63, shallow x deep +1.87 vs -0.38 (wrong sign) | ER -4.08 vs +1.76 (wrong sign), shallow x deep +4.57 vs +6.77 |
| Path-mean Hessian | .48 / .52 / .98 (8-point); ER -2.54 (17-point) vs -2.92, within 2x, but shallow x deep -0.28 vs +2.10; **MISS** | .70 / .67 / .99 (passes the pair test), but ER +0.19 (wrong sign); **MISS** | .588 / .71 / .99, but ER -4.71 (wrong sign); **MISS** |
| Hessian at the parent | .52 / .71 / .21; **MISS** | .83 / .63 / .68; **MISS** | .20 / .36 / .01, ER wrong sign; **MISS** |
| Gradient product | .91 / .00 / .01; signed -.93 (right size ranking, opposite sign); **MISS** | .86 / .19 / .00; signed .03; **MISS** | .63 / .45 / .64; signed .19; **MISS** |
| Activation patching | .50 / .55 / .96; **PARTIAL** | .09 / .29 / 1.00; **MISS** | .02 / .28 / .54; **MISS** |

The gradient product row gives the filed score first, the Spearman of magnitudes, and then the signed Spearman. Qwen numbers for Integrated Hessians are the 17-point values (amendment 1); the 8-point values were .17 / .38 / .99. The 17-point Qwen block terms of the path-mean Hessian are in `results/qwen/pmh_k17.json` (`code/pmh_k17_qwen.py`, added December 21 from the stored path steps; the 8-point ER was -3.47). Exact numbers for every background and method are in `results/qwen/score.json`, `results/qwen/score_gk.json`, `results/a2/score_a2_qwen.json`, `results/a2/score_a2_falcon.json` and `results/a3/score_a2_llama.json`.

### Reading

- **Scored from the base parent, as filed, no gradient or patching method recovered both levels of the interaction structure in any of the three families, and which level failed changed between families.** How firm this is differs by family; see the next section.
  - In Qwen, Integrated Hessians on the global path got both block terms right within 2x but ranked pairs at Spearman .16.
  - In Falcon it just missed the pair bar (.575; path-mean Hessian passes at .70) but put the early x rest term at about zero and gave the shallow x deep term the wrong sign.
  - In Llama, Integrated Hessians and path-mean Hessian fall just short of the pair bar (.595 and .588 against .60, with the right sign on 85 to 88% of strong pairs), but the early x rest term, which is positive in Llama (+1.76) and negative in the other two families, comes out negative from every gradient method.
  - These methods disagree with the panel in different places in each family, so agreement in one family does not say which method to trust in the next.
- **Amendment 3 claim test.** The filed claim was that gradients and patching find which modules interact but only designed crosses recover how the early block interacts with the rest of the network; it survives in a family if every gradient method gets the early x rest term wrong in sign or by more than 2x while the measured term is clearly nonzero.
  - **Llama: survives.** Every gradient method gives the early x rest term the wrong sign.
  - **Falcon: fails.** The Hessian at the Instruct parent predicts -1.63 against its matching Instruct-side measurement of -2.65, the right sign and within 2x. The same method ranks the Instruct-background pairs well (Spearman .83) but misses the shallow x deep term by 10x (-3.90 vs -0.38), so by the filed block test it does not recover both levels.
  - **Qwen: fails.** Integrated Hessians on the global path gets the term within 2x.
  - The amendment filed this test for Llama only. Applying it to Falcon and Qwen came after their scores were known.
- **Activation patching finds where pairs interact, not their direction.**
  - Ranking pairs by size alone, it scores Spearman .65 in Qwen, .77 in Falcon and .60 in Llama, and it finds the redundant early set in Qwen and Falcon (AUROC .96 and 1.00; .54 in Llama).
  - But in Falcon and Llama it gets the sign right on only half of the strong pairs.
  - Its E x L block term is 4x too small in Qwen and has the wrong sign in Falcon and in Llama's base background (-3.96 vs +0.22).
- **Why the path methods miss in Qwen (exploratory).**
  - Along the base path, the Hessian at each node matches the measured pairs well near the base end (Spearman .85 to .93 at 5 to 10% of the way), about 0 in the middle, and .6 to .2 late.
  - Integrated Hessians weights the middle most (its weight peaks at 37% of the path).
  - The information is on the path, but which point to read cannot be known without the panel.
- **Caveats.**
  - These are first-token scores in designed pair and block panels near the parents. In random libraries scored from replies (experiments 15 to 17) no module pair replicates, and the one check of a whole-block term there (experiment 16) had almost no power. So read these terms as properties of the response surface near the parents, not as evidence of specific circuits.
  - The Falcon shallow x deep term is small and its 95% interval includes zero (-0.38, -0.89 to +0.12), so its sign is not established and the Falcon block failure rests on the early x rest term (-1.63, -2.00 to -1.23), which Integrated Hessians puts at -0.04 and path-mean Hessian at +0.19.
  - Llama's pair scores for Integrated Hessians (Spearman .595) sit on the .60 bar, so on pairs alone it is borderline, not a clear SEE. Pair recovery drops away from the base background in Falcon and Llama (Llama mid .32, Instruct .36).

### How firm is "no method recovers both levels"? (exploratory, added December 21)

The filed verdict scores the base background only. `code/both_levels_check.py` scores every method in every background and then loosens the rule one part at a time (`results/both_levels_check.json`).

| Family | Base parent (filed) | Instruct parent | Loosened rule |
|---|---|---|---|
| Llama-3.2-1B | none passes | none passes | none passes in any background |
| Qwen2.5-1.5B | none passes | **Integrated Hessians passes both:** pairs .79; early x rest -2.14 vs -3.20 and shallow x deep +1.69 vs +2.10, both within 2x | no change in base |
| Falcon3-1B | none passes | none passes; the Hessian at that parent comes closest: pairs .83, recall .60 (6 of 10 strong pairs), early x rest -1.63 vs -2.65, but shallow x deep -3.90 vs -0.38 | the Hessian at the Instruct parent passes if both the shallow x deep term and the redundant-set test are dropped |

The loosened rules were: a Spearman cutoff of .55, block terms within 3x, no redundant-set test, no shallow x deep term, and all of these together.

- **Qwen.** The prereg reports the Instruct background without scoring it, because only 4 of its 190 pairs are strong. Pair terms there are small (median size .011 logits, against .093 in base; the largest is .12). The .79 does not rest on a few pairs: it is .72 without the 20 largest and .63 without the 50 largest. Of the 4 strong pairs, Integrated Hessians puts 1 in its top 4, and recall is left out here because amendment 2 drops it below 10 strong pairs. The Instruct path used the 8-point rule and was not rechecked at 17 points. The block terms come from the one path between the parents, so they are the same predictions as in the base row.
- **Falcon.** Two reasons to read the miss as soft. The shallow x deep term is small and its interval includes zero (-0.38, -0.89 to +0.12). And the redundant-set test does not work at the Instruct parent: the set is defined in base, and the measured pair terms themselves score only .07 on it there, so a low score is no fault of the method.
- **What this leaves.** In Llama the designed panel shows something none of these methods recovers. In Qwen and Falcon the failure depends on which parent the method starts from, and nothing in the gradient scores alone says which parent to use.

### Third family (amendment 3)

Llama-3.2-1B base x Instruct (first-token refusal gap about 12 logits: base -6.74, Instruct +5.18), with the same rule, panel layout, methods and verdict rule; its 20 modules were chosen from a single-swap map measured in the same run. Llama-3.1-8B does not fit the fp32 engine in 48 GB, and SmolLM2-1.7B has too weak a first-token refusal phenotype. The run was paused once between the panel and the gradient race, and the race ran with the process duty-cycled to half time to stay within the laptop charger's power (`code/a3/throttle.sh`); this changes timing only. All gates passed (parents replicate exactly; gradients match value differences to .002; completeness within 0.7%).

## Files

- `code/qwen/`: Qwen race engine (`ihx.py`), driver (`run_ihx.py`), truth (`truth.py`), scorer (`score_ihx.py`), quadrature amendment (`run_gk.py`, `score_gk.py`, `gk17.json`), Mac launchers, hash lists. `epi_q15_modelpreds.json` and `epi_q15_geno.npz` are copies from experiment 04.
- `code/a2/`: generic engine with activation patching (`ihxg.py`, `common.py`), Falcon design (`mk_falcon_design.py`, `falcon_design.json`), panel, patching and race drivers, scorer (`score_a2.py`), launchers, hash lists. `run_now.sh` started the chain without its clock wait once the Mac was free.
- `results/qwen/`: scores, truth, predictions (`preds.npz` holds the measured pair terms per background), every gradient and Hessian step (`par_*`, `loc_*`, `glob*`, `gk_*.npz`), run logs.
- `code/a3/`: the amendment-2 bundle with a `llama` mode (`common.py`, `--model` flags, a fixed chat-template date in `ihxg.py`), the singles map and design rule (`run_singles.py`, `mk_llama_design.py`, `llama_design.json`), launchers, the power throttle, hash lists.
- `results/a3/`: scores (`score_a2_llama.json`), the Llama singles and panel (`llama_singles.json`, `llama_panel.npz`), patching outputs, every gradient and Hessian step, run log.
- `code/both_levels_check.py`, `results/both_levels_check.json`: every method in every background, with the rule loosened one part at a time (added after scoring; not part of any filed rule).
- `code/pmh_k17_qwen.py`, `results/qwen/pmh_k17.json`: 17-point block terms of the path-mean Hessian in Qwen (added after scoring; not part of any filed rule).
- `code/block_ci.py`, `results/block_ci.json`: bootstrap intervals of the measured block terms in all three families (added after scoring; not part of any filed rule).
- `results/a2/`: scores, the Falcon panel (`falcon_panel.npz`, per-prompt values for all 643 genotypes), patching outputs, every Falcon gradient and Hessian step (`par_*`, `loc_*`, `glob_*.npz`), run log.
- The Qwen panel itself (`epi_q15_panel.npz`, 16 MB) stays on the Mac. The scorers read it, and `results/qwen/preds.npz` and `results/a2/preds_a2_qwen.npz` hold the measured pair terms derived from it.

## Rescoring

```
python code/qwen/score_ihx.py results/qwen <epi_q15_panel.npz>
python code/qwen/score_gk.py results/qwen <epi_q15_panel.npz>
python code/a2/score_a2.py qwen results/a2 <epi_q15_panel.npz>
python code/a2/score_a2.py falcon results/a2
python code/a3/score_a2.py llama results/a3
```

The three commands that take `<epi_q15_panel.npz>` need the Qwen panel, which is not in this repository. Each scorer writes its JSON into the results folder it reads, over the committed copy.
