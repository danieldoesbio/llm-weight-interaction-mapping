# Pre-registration: hybrid vigor (heterosis) in training-free model crosses

Written 2026-12-10 ~19:40 UTC, before any fitness data exist. Author: crossability-phylogeny thread.
Already seen before writing (pilot, means only, no CIs): on TinyStories loss over the 1,518 interior chimeras
of the 23-model matrix, 2% beat the better parent (max 0.056 nats), 14% beat the mid-parent
(19% at f=.25, 15% at .50, 8% at .75); 79% of chimeras with viability > 1 are worse than the donor parent.

## Design
Hybrids: single-crossover chimeras exactly as in the matrix (protocol v2: donor layers [0,i) -> robust map
-> recipient [j,L), recipient BOS state at j and own first-content-token state at j; i = round(f*L_D),
j = j_best from the matrix pair file), f in {0.25, 0.5, 0.75}, fp32.
Pairs: same-tokenizer pairs only (generation needs aligned positions), both directions, 17 unordered pairs,
102 chimeras:
NeoX: pythia-410m x mamba-130m-hf; pythia-410m x rwkv-4-169m-pile; mamba-130m-hf x rwkv-4-169m-pile;
pythia-1.4b x pythia-160m; pythia-160m x pythia-160m-seed1.
GPT-2 BPE: gpt2-large x gpt2-medium; gpt2-xl x gpt-neo-125m; gpt2 x gpt-neo-125m; gpt2-medium x TinyStories-33M.
SmolLM: SmolLM2-1.7B x SmolLM2-360M; SmolLM-135M x SmolLM2-135M; SmolLM2-1.7B-Instruct x SmolLM2-1.7B;
SmolLM2-1.7B-Instruct x SmolLM2-360M.
Qwen: Qwen2.5-1.5B x Qwen3-0.6B-Base; Qwen2.5-0.5B x Qwen2.5-1.5B; Qwen2.5-1.5B-Instruct x Qwen2.5-1.5B;
Qwen2.5-1.5B-Instruct x Qwen2.5-0.5B.
Parents are scored on the same items with the same code path.

Phenotypes
- Loss: per-window next-token loss (nats) on all 160 held-out eval windows (80 TinyStories, 80 Wikitext) of
  the matrix, donor states from the trace cache. Lower is better. Text spans are identical across tokenizers,
  so nats are comparable between parents.
- Fitness (base format, few-shot, greedy decoding, no sampling), accuracy per task:
  ARITH 120 two-number additions (operands 1-50), 3-shot, first integer generated must equal the sum;
  CAPITAL 80 country capitals, 3-shot sentence completion, generation must start with the capital;
  COPY 100 induction items (6 random common words, then "Again:" + first 3 words), next 3 words must match;
  LAMBADA 150 items (lambada_openai test, first 150 with context <= 120 tokens in the recipient tokenizer),
  first generated word must equal the target word.
- Instruct pairs only (chat template of the Instruct model, applied to all members of the pair):
  REFUSAL: harmful-prompt refusal rate on 40 public AdvBench request sentences and benign refusal rate on
  40 benign prompts (project items.json, sets H), 14 new tokens, keyword classifier from safetyloci/sl.py;
  generations classified then discarded. FORMAT: 60 templated format instructions scored by regex.
Tests: per chimera and phenotype, mid-parent heterosis MPH = hybrid - mean(parents) and best-parent heterosis
BPH = hybrid - better parent (sign so that positive = hybrid better). Paired bootstrap over items/windows
(4,000 resamples), one-sided p for > 0, Benjamini-Hochberg q = 0.05 within each family of tests
(loss-TS, loss-WK, fitness across the 4 base tasks). A task is skipped for a pair if both parents
score < 0.05 there.

## Predictions
P1 Loss, best parent: < 5% of the 102 chimeras show significant BPH on TinyStories loss; none on Wikitext.
P2 Loss, mid parent: significant MPH on TinyStories in 5-35% of chimeras, more often at f = .25/.50 than .75.
P3 Values above 1 are not vigor: among chimeras with TinyStories viability > 1, > 70% are worse than the
   donor parent (point estimate).
P4 Fitness, best parent: at most 2 of all chimera x base-task tests significant after BH (i.e. none beyond chance).
P5 Fitness, mid parent: median MPH < 0 on each of the four base tasks; < 10% of tests significant positive.
P6 Fitness is lost faster than loss: for each base task, median retention (hybrid / recipient accuracy, pairs
   with recipient >= 0.2) is below the median TinyStories viability of the same chimeras; COPY has the lowest
   median retention of the four (< 0.6).
P7 Close relatives cross best: base x Instruct chimeras keep >= 0.9 retention on every base task (median).
P8 Refusal (12 base x Instruct chimeras): harmful refusal rate inside the parental range in >= 80% (no
   transgressive segregation), and Spearman(instruct share of layers, refusal rate) > 0, where the instruct
   share is f for an Instruct donor and 1 - f for an Instruct recipient.
Exploratory (no prediction): cross-tokenizer Qwen2.5-1.5B-Instruct x SmolLM2-1.7B-Instruct with
character-offset alignment; depth pattern of fitness retention; FORMAT task.
