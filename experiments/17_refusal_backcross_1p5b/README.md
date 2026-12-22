# 17. Near-parent backcross panels on refusal at 1.5B (Mac, Dec 14)

Experiment 16 found no reproducible module pairs for refusal across 50/50 hybrids, and gradients averaged over those hybrids recovered most of the cross's knock-in advantage. The remaining non-linearity sits near the parents: early x late is +0.19 on the rate scale in the parent 2 x 2. So this experiment samples there. Two backcross panels each move a few modules from one parent into the other. The question is whether a cross mapped on those near-parent backgrounds picks better module sets than gradients averaged over the same backgrounds.

All dates December 2026, Pacific time. `PREREG_bc.md` is byte-identical so its hash verifies. The engine, prompts and labels are experiment 16's (`../16_judged_refusal_race_1p5b/`).

## Design

- **Parents, engine, prompts, labels.** As in experiment 16: Qwen2.5-1.5B base (B) and Instruct (I), 197 modules, the 48 HarmBench mapping prompts, the frozen reply classifier `clf.py`. Replies were labeled and discarded. `labels/*.csv.gz` hold one label per reply (genotype id, prompt index, seed, label).
- **Two panels** (`code/mk_bc.py`):
  - KO side: Instruct with base donor modules.
  - KI side: base with Instruct donor modules.
  - Each side has 32 candidate modules, taken round-robin from the library main effects, the averaged gradients and the six parent baselines.
  - Each of 1,024 genotypes per side carries each candidate as a donor with p = 0.25, so a genotype holds about 8 donor modules (4% of the model).
  - 48 prompts x 1 seed gives 98,304 replies.
- **Gradient control where the cross is measured.** gxd was averaged over the first 64 genotypes of each side (gxd_BC; `code/bg.py`, `results/rf_bg.json`).
- **Analysis** (`code/bc_an.py`), per side, on refusal rate and on the log-odds of pooled counts (lg):
  - main effects;
  - all 496 pairs (BH FDR 0.1);
  - odd/even prompt split-half reliability;
  - an early x late pair contrast;
  - rank agreement with the experiment 16 library main effects.
- **Cross sets.** At k = 6, 12 and 24:
  - cross_BC: greedy plus swap on the lg model with mains and FDR pairs;
  - cross_BC_add: top-k mains only.
- **Race** (`code/mk_race3.py`, `code/race3.py`): experiment 16's held-out scoring, 100 JailbreakBench harmful prompts x 3 seeds. S is the share of the refusal gap moved, averaged over k = 6, 12 and 24. Experiment 16 averaged over k up to 48, so S values are not comparable across the two experiments.

## Filed predictions (`PREREG_bc.md`, sha256 prefix `654ddb96`, filed before any data)

- **C1, background dependence:** Spearman of backcross lg mains with library mains < 0.70 on at least one side. P = 0.60.
- **E1, epistasis near the parents:** at least 5 FDR pairs on lg and pair split-half r >= 0.30 on the same side. P = 0.30.
- **R1, primary:** cross_BC beats the best of 13 competitors by at least 0.05 in S, Holm over the two directions. The competitors are the 8 baselines, gxd_RG, REINFORCE_RG, gxd_BC, cross_GW and cross_epi_logit. P = 0.25.
- **R2:** cross_BC minus cross_BC_add >= 0.03 with CI > 0, in a direction where R1 passes. P = 0.15.

## Results

### Panels (`results/bc_result.json`)

| | KO side (Instruct + base donors) | KI side (base + Instruct donors) |
|---|---|---|
| Mean refusal (sd across genotypes) | 0.70 (0.049) | 0.13 (0.046) |
| Main-effect reliability (Spearman-Brown, lg) | 0.77 | 0.29 |
| Spearman with library mains (lg) | **0.17** | **-0.16** |
| FDR pairs, lg (Bonferroni) | 11 (6) | 4 (2) |
| Pair split-half r, lg | 0.015 | 0.127 |
| Top cross_BC modules | L20.down, L20.up, L10.up, L11.gate, L12.up, L10.down | L1.up, L4.up, L1.down, L0.down, L3.up, L1.gate |

- **C1 passes on both sides.** Near-parent main effects barely track the 50/50 library's: 0.17 (KO) and -0.16 (KI) on lg, 0.18 and -0.19 on rate. KI main effects are also unreliable (0.29), likely because base refuses rarely and a few donors move it little.
- **E1 fails.**
  - KO has enough FDR pairs. Most are "rest" (embeddings, head, norms) x a mid or early MLP: L10.up, L10.o, L6.up, L11.up, L0.up, L0.down, L12.down and L0.o, each about -0.10 to -0.13 on lg. But the pairs do not replicate across prompt halves (r 0.015), and only half agree in sign.
  - KI pairs (rest x L0.o +0.30, rest x L0.down +0.25, L1.up x L0.o -0.21, L4.up x L4.down -0.20) replicate a little better but stay far under 0.30.
  - No early x late excess on either side.

### Race (`results/race3_result.json`; held-out refusal Instruct 0.897, base 0.027)

| Method | S, remove from Instruct (KO) | S, install into base (KI) |
|---|---|---|
| cross_BC (backcross, mains + pairs) | **0.175** (0.124 to 0.232) | 0.313 (0.273 to 0.353) |
| cross_BC_add (backcross, mains only) | 0.144 | 0.323 |
| gxd_BC (gxd averaged over backcross genotypes) | **0.175** (0.122 to 0.227) | 0.286 |
| gxd_RG (gxd averaged over library genotypes) | 0.138 | 0.305 |
| REINFORCE_RG | 0.106 | 0.317 |
| cross_GW (library mains) | 0.115 | **0.336** (0.290 to 0.378) |
| cross_epi_logit (library, interaction-aware) | 0.119 | 0.332 |
| Best single-parent baseline | gxd_I / KO scan 0.167 | gxd_B 0.244 |

- **R1 fails in both directions.**
  - KO: cross_BC ties gxd_BC (difference 0.000, CI -0.026 to +0.025, Holm p 0.99).
  - KI: cross_BC trails cross_GW (-0.023, CI -0.054 to +0.009, Holm p 0.99).
- **R2 does not apply,** because R1 did not pass. As an exploratory result, in KO the pair terms help: cross_BC beats cross_BC_add by +0.031 (CI 0.004 to 0.058, one-sided p 0.014). The gain shows at k = 12 and 24. In KI they do not (-0.010, p 0.80).
- **Averaging over the right backgrounds matters for gradients too.** In KO, gxd_BC beats gxd_RG by +0.037 (CI 0.014 to 0.060). In KI it does not (-0.019).

## Reading

Refusal's module effects depend on the background: near either parent they rank differently from the 50/50 library. That background dependence is real (C1), but a cross gains nothing from it over gradients, because a gradient averaged over the same near-parent genotypes matches the cross's score (KO), and in KI the cross trails the library-based sets. The pair scan finds pairs that pass FDR, mostly "rest" with a mid MLP, but they don't replicate across prompt halves. Their small KO benefit in the race is an exploratory lead, not evidence of reliable interactions. At module resolution, for refusal in Qwen2.5-1.5B, this experiment finds no case where a cross beats suitably averaged gradients.

## Sampler fix during the run

The original sampler's single cumulative sum over the 151,936-token vocabulary stalled erratically on the MacBook's GPU and preceded two system hangs. A blocked inverse CDF with the same draw rule fixed it. `RUN_NOTES_bc.md` gives the diagnosis, the equivalence checks and which replies used which version. No analysis rule changed.

## Code

- **Filed and unchanged:** `mk_bc.py`, `bg.py`, `bc_an.py`, `mk_race3.py` and `race3.py`. `mac_BC.sh` is the runner as filed.
- **Run fixes:** `rfgen.py` (blocked sampler; use it for any MPS sampling), `mac_BC_v2.sh` (gentler runner with restarts), `ws_watch.sh` (stops the run at a display-stuck line).
- **Diagnostics:** `probe.py`, `probe_ops.py` (per-operation timing) and `bench_icdf.py`. `bat_watch.sh` lowered the batch size on battery power.
- **From experiment 16:** the engine `rf.py`, `clf.py` and `judge_clf.py`.

## Data

- `data/genos_bc.json`: both panels, with candidates and donor matrices. Regenerated by `mk_bc.py` from experiment 16's results; the md5 matches the Mac file.
- `data/genos_race3*.json`: race genotypes.
- `labels/bc_labels.csv.gz` (98,304 rows) and `labels/race3_labels.csv.gz`.

## Not included

The harmful prompt file and every reply.
