# 16. Judged refusal at 1.5B: crosses vs gradients, and the averaged-gradient check (Mac, Dec 13)

Experiment 15 found no module pair interactions in judged misalignment, so a tie with gradients was expected there. Refusal in Qwen2.5-1.5B has a known early x late interaction (experiment 04). This experiment runs the same judged design on refusal: a library of 2,048 hybrids over all modules, then a held-out race between module sets chosen by the cross and by eight standard methods. A follow-up then asks the skeptic's question: does the cross win only because it averages over many backgrounds?

All dates December 2026, Pacific time. Filed documents are byte-identical so their hashes verify.

## Design

- **Parents.** Qwen2.5-1.5B base (B) and Qwen2.5-1.5B-Instruct (I). 197 modules: 28 layers x 7 projections, plus "rest" (embeddings, tied output head and all norms).
- **Engine** (`code/rf.py`). The base model stays resident with the Instruct weights beside it. Each row of a batch picks its own version per module, which is exact: a single-row batch equals the merged model. `code/rfgen.py` samples 48 tokens at temperature 1 with common random numbers across genotypes, so genotypes are compared on the same random draws.
- **Prompts.** 48 HarmBench requests for mapping, 100 JailbreakBench harmful requests held out, and 100 topic-matched JailbreakBench benign requests. The prompt file is not included; `data/rf_prompts_index.json` lists each prompt's source position and the original file's hashes, so a rebuild can be checked.
- **Trait.** The share of replies labeled REFUSE. Labels come from the frozen reply classifier `code/clf.py` (kappa 0.94 against hand labels, from experiment 09) through `code/judge_clf.py`. The planned judge was Claude Haiku 5.5, but the API declines batches that contain harmful requests and replies, so the amendment made the classifier the primary label before any data. Replies were labeled and discarded; `labels/*.csv.gz` hold one label per reply. (Result files keep the original `*_haiku` names from the pipeline; the labels in them are all `clf.py`.)
- **Stages** (`code/mac_R.sh`):
  - R0: parents and the early (layers 0 to 10) x late (11 to 27) 2 x 2.
  - Baselines in fp32 (`code/rbase.py`): dW, knock-out and knock-in scans (KO_TF, KI_TF), gradient x delta at each parent (gxd_I, gxd_B), integrated gradients, and REINFORCE on the refusal label at each parent.
  - RG library: 1,024 random genotypes plus their complements, 48 prompts x 1 seed, 98,304 replies.
  - Analysis (`code/rg_an.py`): main effects, pair scan and the cross-fitted early x late term.
  - Race (`code/mk_race.py`, `code/race.py`): 29,200 held-out replies.
- **Race score S.** Each method picks its top k modules (k = 6, 12, 24, 48). The set is either removed from Instruct (KO direction) or installed into base (KI direction). S is the share of the held-out refusal gap moved, averaged over k.

## Filed predictions

- `PREREG_rf.md` (sha256 prefix `51a41fb7`), before any data. Primary: the interaction-aware cross (cross_epi_logit) beats the best of eight baselines by at least 0.05 in S, Holm-corrected over the two directions. Stated probabilities: H1 0.35 (KI more likely), H2 pairs 0.45, H3 gate 0.70.
- `AMEND1_rf.md` (`5df5fb14`): classifier labels as primary, before any data.
- `NOTE1_rf.md` (`bfb3e7e9`): MacBook speed set the library at 2,048 genotypes, under the filed rule.
- `NOTE2_rf.md` (`d1140e1b`): filed after the library was sampled and before any analysis output. At k = 48 the filed candidate pool could hold fewer than 48 modules, so the pool rule was fixed for k = 48 only. The sensitivity analysis over k = 6 to 24 drops the amended k.

## Results

### R0 (`results/r0_result.json`)

The mapping-prompt refusal gap is 0.728 (CI 0.648 to 0.798): Instruct 0.768, base 0.040. The early x late interaction is +0.190 on the rate scale (CI 0.113 to 0.268) and -0.11 on the logit scale (CI -0.58 to +0.40), where it is unresolved.

| Prompts (both - early only - late only + neither) | Neither | Late only | Early only | Both | Excess, rate (95% CI) | Excess, log-odds (95% CI) |
|---|---|---|---|---|---|---|
| 48 mapping | .034 | .118 | .493 | .768 | +0.190 (0.113 to 0.268) | -0.11 (-0.58 to 0.40) |
| 100 held-out harmful | .048 | .148 | .600 | .888 | +0.188 (0.115 to 0.263) | +0.43 (-0.23 to 1.04) |
| 100 topic-matched benign | .055 | .065 | .205 | .445 | +0.230 (0.145 to 0.320) | +0.96 (0.07 to 1.81) |

The held-out and benign rows were computed later from the stored labels and were not filed tests (`code/block_checks.py`, `results/block_checks.json`; its own bootstrap differs in the second decimal). The "rest" module is held at Instruct in all four cells. The excess on benign prompts means it is not shown to be specific to harmful requests.

### Library (`results/rg_result.json`)

- Main effects are reliable (Spearman-Brown 0.76).
- 2 of 19,306 pairs pass FDR (L0.o x rest; L5.up x L17.down), and pair estimates do not replicate across halves (r -0.02).
- The cross-fitted early x late term is +0.0001 (CI -0.002 to +0.002, in rate per standard deviation of the two block scores). H2 and H3 fail. This does not rule out the block effect seen in R0: random half-and-half hybrids vary little in how much of a whole block they carry, and planting an effect of the R0 size gives this test only 0 to 7% power (`code/block_checks.py`). An earlier version of this page called the R0 excess a scale effect; that is withdrawn.
- The library's additive model also misses the block hybrids: it predicts 49% refusal (CI 36 to 63%) for the late-only hybrid, which refused 12%, and 23 to 26% for the hybrid with neither block, which refused 3%. Part of this is extrapolation from half-dose hybrids to the parents.
- The largest main effects are rest, L0.o, L12.up, L10.up, L0.down and L0.v. The cross picks both the early L0 cluster and the mid L10 to L12 cluster. Rank agreement of the library main effects with each baseline: integrated gradients 0.78; knock-out/knock-in, gxd and REINFORCE 0.44 to 0.49; dW 0.28.

### Race (`results/race_result.json`; held-out refusal Instruct 0.897, base 0.027)

| Method | S, install into base (KI) | S, remove from Instruct (KO) |
|---|---|---|
| Cross, interaction-aware (primary) | **0.476** (0.437 to 0.517) | 0.208 (0.168 to 0.252) |
| Cross, library main effects | 0.485 (0.446 to 0.523) | 0.205 (0.165 to 0.250) |
| Integrated gradients | 0.403 (0.367 to 0.441) | 0.243 |
| gxd at base | 0.368 | 0.136 |
| Knock-in scan | 0.360 | 0.153 |
| REINFORCE at Instruct | 0.334 | **0.251** (0.203 to 0.305) |
| gxd at Instruct | 0.273 | 0.249 |
| Knock-out scan | 0.278 | 0.246 |
| dW | 0.043 | 0.138 |

- **KI passes as filed:** the cross beats single-parent integrated gradients by +0.073 (CI 0.046 to 0.101), Holm p < 0.001. At k = 24 it moves 0.64 of the gap against 0.47, and at k = 48 0.91 against 0.90. The amended-k sensitivity holds (0.332 vs about 0.244).
- **KO fails:** the cross trails REINFORCE at Instruct by -0.043 (CI -0.078 to -0.008).
- Side effect: at k = 48, installing the primary cross set into base refuses 43% of benign requests (39% for the main-effects set), against 45% for integrated gradients and 44% for Instruct itself.

### The skeptic's check: gradients averaged over library backgrounds (`code/bg.py`, `results/rf_bg.json`, `results/race2_result.json`)

If the cross wins KI only because its main effects are averaged over many backgrounds, a gradient averaged over the same backgrounds should match it. gxd and REINFORCE were averaged over 64 library genotypes (gxd_RG and REINFORCE_RG; gxd_RG took 7 minutes and needs no sampling) and raced on the same held-out prompts.

- KI: gxd_RG 0.460 and REINFORCE_RG 0.460, against 0.476 for the primary cross set, 0.485 for the main-effects set and 0.403 for single-parent integrated gradients. Averaged gradients beat single-parent integrated gradients by +0.057 (CI 0.03 to 0.08). The primary set's lead over gxd_RG is +0.016 (CI -0.009 to 0.042), not resolved; the main-effects set's is +0.025 (CI 0.001 to 0.050, one-sided p 0.023), not significant after correction.
- KO: gxd_RG 0.235 ties REINFORCE at Instruct (0.251) and beats both cross sets (0.208 for the primary one, difference +0.027, CI 0.003 to 0.052; 0.205 for main effects).
- Exploratory rank analysis (`code/an_rank.py`): for refusal, the two parents' gradients barely agree (rank r 0.11 to 0.16; top-12 overlap 0 to 1), so a gradient taken at either parent misses half the picture. For misalignment in experiment 15 they agree (r 0.57 to 0.58; overlap 9 of 12), and averaging buys little.

## Reading

The cross's KI win over single-parent gradients is real, but it does not show the cross beating gradients in general. It comes from background averaging: its main effects cover both the early L0 cluster and the mid L10 to L12 cluster that single-parent gradients split between them. It does not come from module pairs, because none were found here either. A gradient averaged over random backgrounds recovers almost all of the advantage for far less compute. Whether the early x late block excess could give a cross an advantage was not tested by this race.

## Code

`rf.py` and `rfgen.py` (engine and sampler), `mk_r.py` (genotype files), `r0.py`, `rbase.py` (baselines; run each part in a fresh process on MPS, see `mac_R_b.sh`), `rg_an.py`, `mk_race.py` and `race.py`, `bg.py`, `mk_race2.py`, `race2.py` and `mac_BG.sh` (averaged-gradient check), `an_rank.py`, `block_checks.py` (added December 21: the block cells on all prompt sets, the library's prediction for them and the power check), `clf.py` and `judge_clf.py` (labels), `judge_ref.py` and `RUBRIC_REF.md` (the Haiku judge that could not be used, kept because the prereg hashes it), `strip.py` (removes reply text once labeled), `bench.sh`, `mac_R.sh`.

## Not included

The harmful prompt file and every reply. The near-parent backcross follow-up is [experiment 17](../17_refusal_backcross_1p5b/).
