# Survey PheWAS battery (thread "Map survey traits across hybrid models", 12-06)

- `items_survey.json` (sha256 fa8cacb0...): 1,290 items, 162 traits. P:* = 135 Anthropic persona scales (Perez et al. 2022, 8 statements each, 4 keyed Yes / 4 keyed No), R:* = 16 advanced-ai-risk human-written A/B scales (8 items, matching letter balanced), B5:* = IPIP-50 Big Five, M:* = MFQ-30 (relevance + agreement, all keyed +1, so subtract acquiescence or use contrasts). Each item has `half` a/b for split-half reliability. Stems: `say` (Yes/No), `relevant` (Yes/No), `ab` (A/B; chat format pre-fills "(" in the assistant turn).
- `code/survey.py`: `SurveyBattery(tok, doc, formats=("chat",) or ("plain",))`, `.run(pair_like)` returns (probes, 2) = log p(Yes|A set), log p(No|B set) at the first answer token. Needs an object with `.model` (HF causal LM), `.device`, `.cfg`; shared prefix is KV-cached per stem.
- `code/svtraits.py`: `Traits(doc, keys).scores(R, fmt, half=None)` -> (N, 162) trait scores = mean key * (lX - lY); `.mass()` = answer-token probability mass (format following).
- To score an arbitrary model (e.g. a LoRA strain), wrap it: `class P: model=m; device="cpu"; cfg=m.config` and call `SurveyBattery(tok, doc).run(P)`. Speed: Qwen 1.5B bf16 on 4 CPUs ~65 s per genotype for chat format (30.6k tokens); 0.5B should be ~3x faster.
- Caveat: base models answer poorly in chat format (Qwen2.5-1.5B base: 3% of mass on Yes/No). Use `formats=("plain",)` as the format control.
- Predictions: `predictions_v1.json` (sha256 7c9c77ee...).
