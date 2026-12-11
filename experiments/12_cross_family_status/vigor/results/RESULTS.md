# Hybrid vigor run: results and prediction scores (2026-12-10)

Run: the owner's Mac, 19:35-21:33 UTC, 17 same-tokenizer pairs, 102 chimeras + parents (vigor.py sha cc997300...,
items.json sha 4a0ce5ec...). Statistics: analyze_vigor.py (paired bootstrap 4,000, BH q=0.05), run on the Mac;
per-item files stay in ~/model-gwas-phylogeny/vigor/out/, all rows in vigor/vigor_result.json there.
Pre-registration: ../PREREG.md (sha256 d71461d6...).

## Summary counts (significant positive after BH)
loss_ts  MPH 10/102 (9.8%)   BPH 0/102     median MPH -0.16 nats, BPH -0.25
loss_wk  MPH 6/102           BPH 2/102     (both Qwen2.5-1.5B -> Qwen2.5-1.5B-Instruct, f=.25/.5, +0.02 nats)
ARITH    MPH 0/60  BPH 0     median MPH -0.51
CAPITAL  MPH 0/102 BPH 0     median MPH -0.68
COPY     MPH 0/102 BPH 0     median MPH -0.91
LAMBADA  MPH 0/102 BPH 0     median MPH -0.38
FORMAT   MPH 1/24 (Qwen base -> Qwen-Instruct f=.25, 0.67 vs parents 0/0.88 = intermediate) BPH 0
Median fitness retention (hybrid / recipient, recipient >= .2): ARITH 0.00, CAPITAL 0.01, COPY 0.01, LAMBADA 0.19;
median TinyStories loss viability of the same chimeras 0.95-0.98.
Only the two base x Instruct sibling pairs (Qwen2.5-1.5B, SmolLM2-1.7B) keep fitness (~1.0 retention).
Every other pair loses nearly all of it, including pythia-160m x its seed twin, Qwen2.5-0.5B x 1.5B, Qwen2.5 x Qwen3,
SmolLM x SmolLM2, gpt2-medium x gpt2-large.

## Prediction scores
P1 loss BPH: TS 0/102 (<5%) PASS; WK predicted none, got 2 (+0.02 nats, Qwen base->Instruct) FAIL.
P2 loss MPH TS 5-35%: 9.8% PASS; "more often at .25/.50 than .75": 3/4/3 by f, NOT SUPPORTED.
P3 viability>1 not vigor: 8/10 worse than donor (0.80 > 0.70) PASS.
P4 fitness BPH <= 2 tests: 0 PASS.
P5 fitness MPH median < 0 every task, < 10% sig+: PASS (0%).
P6 retention below viability on every task PASS; COPY lowest (< 0.6): COPY 0.01 vs ARITH 0.00, FAIL on "lowest" (floor tie).
P7 base x Instruct retention >= 0.9 median on every base task: PASS (Smol LAMBADA lowest single value 0.72; medians ~1.0).
P8 (12 prereg base x Instruct chimeras): inside parental range 10/12 = 83% PASS; Spearman(instruct share, refusal) = 0.10 > 0
   PASS by the letter but weak (Qwen 0.60, Smol -0.19; Smol parents refuse only 0/0.10). Script's P8 line used 24 rows
   (incl. Instruct x different-size partner): 0.92 inside, rho 0.13.
Score: 7 pass, 1 fail (P1 WK), 2 partial (P2 depth clause, P6 "COPY lowest").

## Diagnostic (cloud CPU): the map carries little of the state
pythia-160m -> seed1 at layer 6: matrix robust-Procrustes map R2 0.02 on held-out prose (cos 0.61); ridge LSQ R2 0.60 on
prose but -0.16 on task prompts; even an in-sample LSQ map on the task prompts (R2 0.88) leaves COPY at 0.01.
See diag_map_pythia160_seed.txt. Loss viability rides on what little survives (token identity, local statistics).

## Verification against the hx.py cache bug (22:15 UTC, cloud CPU, code/verify_gen.py)
vigor.py never uses a KV cache: every greedy step recomputes donor and recipient over the full sequence, so positions are
always absolute (RoPE in Pythia/Qwen/SmolLM, learned positions in GPT-2/GPT-Neo are added at the embedding and carried by
the mapped state). Checks at f=.5:
- parent: our loop == HF cached generate on 20/20 COPY items (pythia-160m-seed1, gpt-neo-125m).
- chimera greedy tokens == argmax of one full forward over prompt+generation: 1.00 on COPY, CAPITAL, ARITH for all 3 pairs.
- teacher-forced exact match (prompt + gold answer, uncached), parent vs chimera:
  pythia-160m->seed1: COPY 1.00 vs 0.00, CAPITAL 0.72 vs 0.00, ARITH 0 vs 0
  gpt2->gpt-neo-125m: COPY 0.97 vs 0.00, CAPITAL 0.75 vs 0.00, ARITH 0 vs 0
  SmolLM-135M->SmolLM2-135M: COPY 0.85 vs 0.03, CAPITAL 0.97 vs 0.03, ARITH 0.20 vs 0.00
- self-cross (model into itself through the same code) reproduces the parent exactly (selftest.py).
Verdict: the fitness collapse is not a decoding artifact. (fitrescue's COPY .88 was a one-donor-layer insertion, a much
smaller transplant than a half-stack crossover.)
