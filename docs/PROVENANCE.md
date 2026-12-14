# Provenance

## Scope of this repository

Included: experiments whose hybrid libraries were built and measured on the MacBook (Apple M4 Pro, 48 GB unified memory, PyTorch MPS, fp16), plus follow-up analyses and small interventions that used those libraries and ran on a 4-core cloud CPU. Each experiment in [../experiments/README.md](../experiments/README.md) is labeled Mac or cloud CPU.

Not included: runs on a university GPU cluster (including the misalignment repair pilots and the weight-level calibration run), earlier cloud-only benches on toy transformers and small models, the 0.5B tool-call and word-choice cross, and the 0.5B misalignment-organism library (all cloud CPU).

## Who ran what

- The repository owner directed the work. Claude agents (Anthropic) designed, ran and analyzed experiments 01, 02, 04 to 10 and 12, working as a team of threads that each owned one experiment and filed predictions before scoring.
- Gemini and Codex agents ran, on the same Mac between December 7 and 8, 2026: the Llama-3.1-8B and SmolLM2-1.7B libraries (03), the expanded 7B borderline-reply check (02), the 7B and 8B misalignment-organism mapping (11), and the bridged block panels (12, `exploratory_bridged_panels/`). Claude agents later re-derived the key numbers from the result files and recorded caveats; the agents' own write-ups overstated several results and are not included.

## Filed predictions

A filed prediction is a file holding predictions, null comparisons and the scoring rule, whose SHA-256 hash was recorded before the data it scores existed. Hashes were recorded internally by the agents, not with an external service. Main files (first 8 hex digits):

| Experiment | File | Hash | Score |
|---|---|---|---|
| 01 refusal map | `results/q15_coarse.predictions.json`, addendum | 8489251a, 4d318af8 | 32 of 32 switch sets moved as predicted |
| 02 size series | `code/predictions_scale.json` | 37ed54d5 | 3 of 7 at 3B, 5 of 7 at 7B |
| 02 benchmarks as environments | `code/prereg_multienv.json` | 95abd434 | 4 hold (one with a flawed baseline), 1 partial, 1 fails |
| 04 interactions | `qwen1.5b/epi_q15_predictions.json` | 72ca7b66 | 6 of 10 |
| 04 family sweep | `by_family/prereg.json` | f37d1c63 | 4 pass, 2 partial, 3 fail of 9 |
| 05 context | `q15.predictions.json`, `q15_stage2.predictions.json` | ca8d585e, 48d2f644 | 2 of 6, then 4 of 4 |
| 06 shared modules | `results/pred_q15.json` | 5def90d1 | 2 of 6 strict |
| 07 mediation | `predictions_mediation.json`, `predictions_hi10.json` | 989c8475, bdae4f88 | 8 of 13, then gate reading with one control flag |
| 08 head to head | `plan15.json`, `plan15c.json`, selectivity plans | f2888fef, 63d3ec46 | 11 held, 5 partial, 4 failed of 20 |
| 09 reply validation | `prereg.json` | 2770b03a | 7 hold, 7 first-token only, 1 fails |
| 10 survey traits | `predictions_v1.json` | 7c9c77ee | 9 of 11 testable |
| 12 hybrid vigor | `vigor/PREREG.md` | d71461d6 | 7 pass, 1 fail, 2 partial |
| 17 near-parent backcross | `PREREG_bc.md` | 654ddb96 | background dependence passes; pairs and the primary race fail in both directions |

The prefixes are given for lookup; the full hashes are in the bench notes and some files carry them inline. Edits made for this repository (path scrubbing, removal of stored reply text, see [DATA.md](DATA.md)) change the byte content of a few result files but none of the filed prediction files.

## Hardware and speed (Mac)

- Qwen2.5-1.5B pair, three fp16 copies in memory (about 10 GB): about 9.3 s per hybrid for the full 15.5k-token battery.
- Qwen2.5-3B: about 6.5 to 7 s per battery, 7 s per hybrid on depth lines.
- Qwen2.5-7B with the memory-mapped pair: about 15 GB; integrated gradients about 24.5 min per path point.
- Long jobs ran under `caffeinate -i nohup` with Hugging Face offline mode.
