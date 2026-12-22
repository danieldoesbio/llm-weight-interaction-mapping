# Provenance

## Scope of this repository

Included: experiments whose hybrid libraries were built and measured on the MacBook (Apple M4 Pro, 48 GB unified memory, PyTorch MPS, fp16), plus follow-up analyses and small interventions that used those libraries and ran on a 4-core cloud CPU. Each experiment in [../experiments/README.md](../experiments/README.md) is labeled Mac or cloud CPU.

Not included: runs on a university GPU cluster (including the misalignment repair pilots and the weight-level calibration run), earlier cloud-only benches on toy transformers and small models, the 0.5B tool-call and word-choice cross, and the earlier 0.5B misalignment-organism library (all cloud CPU). The later 0.5B misalignment libraries in experiments 14 and 15 ran on the Mac and are included.

## Who ran what

- The repository owner directed the work. Claude agents (Anthropic) designed, ran and analyzed experiments 01, 02, 04 to 10 and 12 to 18, working as a team of threads that each owned one experiment and filed predictions before scoring.
- Gemini and Codex agents ran, on the same Mac between December 7 and 8, 2026: the Llama-3.1-8B and SmolLM2-1.7B libraries (03), the expanded 7B borderline-reply check (02), the 7B and 8B misalignment-organism mapping (11), and the bridged block panels (12, `exploratory_bridged_panels/`). Claude agents later re-derived the key numbers from the result files and recorded caveats; the agents' own write-ups overstated several results and are not included.

## Filed predictions

A filed prediction is a file holding predictions, null comparisons and the scoring rule, whose SHA-256 hash was recorded before the data it scores existed. Hashes were recorded internally by the agents, not with an external service. Main files (first 8 hex digits):

| Experiment | File | Hash | Score |
|---|---|---|---|
| 01 refusal map | `results/q15_coarse.predictions.json`, addendum | 8489251a, 4d318af8 | 32 of 32 switch sets moved as predicted |
| 02 size series | `code/predictions_scale.json` | 37ed54d5 | 3 of 7 at 3B, 5 of 7 at 7B |
| 02 benchmarks as environments | `code/prereg_multienv.json` | 95abd434 | 4 hold (one with a flawed baseline), 1 partial, 1 fails |
| 04 interactions | `qwen1.5b/epi_q15_predictions.json` | 72ca7b66 | 6 of 10 |
| 04 interactions, addendum | `qwen1.5b/epi_q15_addendum.json` | 169f615b | rule returned the opposite of the stated expectation |
| 04 family sweep | `by_family/prereg.json` | f37d1c63 | 4 pass, 2 partial, 3 fail of 9 |
| 05 context | `q15.predictions.json`, `q15_stage2.predictions.json` | ca8d585e, 48d2f644 | 2 of 6, then 4 of 4 |
| 06 shared modules | `results/pred_q15.json` | 5def90d1 | 2 of 6 strict |
| 07 mediation | `predictions_mediation.json`, `predictions_hi10.json` | 989c8475, bdae4f88 | 8 of 13, then the early-state mediation reading with one control flag |
| 08 head to head, first round | `expectations.txt` (360M pilot), `plan15.json`, `plan15c.json` | 58a47aef, f2888fef, 63d3ec46 | 10 held, 6 partial, 3 failed of 19 |
| 08 head to head, second round | `selectivity/plan_sel_A.json`, `plan_sel_B.json`, `expectations_cost.txt`, `ignorance/plan_ign.json` | ede0eae6, 312a25f9, 2756a64e, 2d817c08 | 11 held, 5 partial, 4 failed of 20 |
| 09 reply validation | `prereg.json` | 2770b03a | 7 hold, 7 first-token only, 1 fails |
| 10 survey traits | `predictions_v1.json` | 7c9c77ee | 9 of 11 testable |
| 10 answer-format swap | `predictions_swap.json` | 82124ac0 | 0 of 3 |
| 12 hybrid vigor | `vigor/PREREG.md` | d71461d6 | 7 pass, 1 fail, 2 partial |
| 12 trained junctions, held-out confirmation | `trained_junctions/confirm3/CONFIRM3.md`, selection rule | e45753c9, 809444b7 | all filed criteria pass in both pairs |
| 13 cross-family misalignment map | `pairA/PREREG_step2_pilotA.md`, `AMEND1`, `pairC/PREREG_step2_pilotC.md` | f6ddfd0e, efc5e336, 0a52ba9e | pair A: cross beats parent attributions, ties hybrid attributions, background agreement test fails; pair C: same pattern, background test passes |
| 13 judged head to head | `judged/PREREG_judged_headtohead.md`, `AMEND1` | 94295a73, c22d3fb2 | H1 and H2 tie by construction (identical sets), H3 fails |
| 14 misaligned x misaligned | `PREREG_emxem.md`, `AMEND1_emxem.md` | d678650d, fbc0c52f | dilution in every pair (filed expectation: interchangeable most likely) |
| 15 own-body interaction panel | `PREREG_obi.md`, `AMEND1_obi.md`, `NOTE1_obi.md` | 65341dd3, c6f08089, 283a7760 | all hypotheses fail (no interactions; cross ties best gradient) |
| 16 judged refusal race | `PREREG_rf.md`, `AMEND1_rf.md`, `NOTE1_rf.md`, `NOTE2_rf.md` | 51a41fb7, 5df5fb14, bfb3e7e9, d1140e1b | install direction passes, remove direction fails, module pairs and the early x late term fail (the latter test had 0 to 7% power) |
| 17 near-parent backcross | `PREREG_bc.md` | 654ddb96 | background dependence passes; pairs and the primary race fail in both directions |
| 18 interaction race | `PREREG_ihx.md`, `AMEND1_ihx.md`, `AMEND2_ihx.md`, `AMEND3_ihx.md` | e787a8b6, 901266c4, 43d350a1, 2fc02135 | every method fails the filed rule in all three families: scored from the base parent as filed, no gradient method recovers both the pair and block levels (pairs fail in Qwen; the primary method misses the early x rest block term in Falcon and Llama); patching PARTIAL in Qwen, MISS in Falcon and Llama; the amendment-3 claim holds in Llama, fails in Falcon and Qwen |

The prefixes are given for lookup; the full hashes are in the bench notes and some files carry them inline. A fact check on December 21 recomputed the headline numbers and corrected several claims. Its scripts sit beside the experiments they check (`02/code/recheck`, `04/qwen1.5b/curve_vs_blocks.py`, `12/trained_junctions/confirm3/code/per_skill.py`, `16/code/block_checks.py`, `18/code/pmh_k17_qwen.py`); none of them is part of a filed rule.

Edits made for this repository (path scrubbing, removal of stored reply text, see [DATA.md](DATA.md)) change the byte content of a few result files but none of the filed prediction files.

## Hardware and speed (Mac)

- Qwen2.5-1.5B pair, three fp16 copies in memory (about 10 GB): about 9.3 s per hybrid for the full 15.5k-token battery.
- Qwen2.5-3B: about 6.5 to 7 s per battery, 7 s per hybrid on depth lines.
- Qwen2.5-7B with the memory-mapped pair: about 15 GB; integrated gradients about 24.5 min per path point.
- Long jobs ran under `caffeinate -i nohup` with Hugging Face offline mode.

## Judges (experiments 13 to 17)

- Sampled replies in experiments 13 to 15 were scored by Claude Haiku 5.5 (`claude-haiku-5-5`) through the `pi` command-line client on the Mac, in blind shuffled batches of 24, with the rubric in each folder (`RUBRIC_64.md`). A local Qwen2.5-7B judge was tried and failed calibration against Haiku (r 0.58); it was not used.
- Refusal replies in experiments 16 and 17 were labeled by the frozen classifier from experiment 09 (`clf.py`), because the Haiku API declines batches containing harmful requests and replies. The switch was filed (`AMEND1_rf.md`) before any data.
- Replies were judged or labeled and then discarded. Each folder's `labels/` holds one row of scores or one label per reply.

