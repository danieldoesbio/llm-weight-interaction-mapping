# Mac compute schedule and 1.5B refusal panel paths

Scheduler: the thread "Map refusal loci in 1.5B models". To book Mac time, message that thread with: job, peak RAM, expected duration, and whether it needs the GPU (MPS).

## The machine
48 GB M4 Pro (Daniel's MacBook). Shared by every thread. Each thread drives it through its own Remote Control session, which Daniel must approve; sessions stop when his plan hits its usage limit or the laptop sleeps or goes offline.
Workspace for this panel: `~/model-gwas-safetyloci` (venv `.venv`, `models/Qwen2.5-1.5B` and `-Instruct`, `data/`, `results/`, `logs/`). Start long jobs with `caffeinate -i nohup ...` and `HF_HUB_OFFLINE=1`. Never delete anything in `models/`.

## Rules for sharing it
- At most two GPU model jobs at once. Cloud CPU can also run a single resident 1.5B model (about 3.5 min per condition; see the mediation thread), so single-model work can leave the Mac. The 1.5B cross engine (sl.Pair, fp16, base + instruct + working copy) uses about 10 GB; gradscore.py (fp32, gradients) more, run it alone.
- Do not start a job if memory pressure is red or swap is near full (it was 18 of 19 GB on 12-05 at 12:00 UTC).
- Jobs over 15 GB (the phylogeny run) need a slot with nothing else on the GPU. Book it.
- Large files stay on the Mac. Only code and small results go to `/mnt/project-files/<bench>/`.

## Queue (update when it changes)
| Order | Owner | Job | RAM | Status (UTC, 12-05) |
|---|---|---|---|---|
| 1 | safetyloci | 647-locus mixing panel (run_panel.py fine mix, 1600 hybrids), then fine lines | ~10 GB | DONE: queue finished 20:19 (q15_fine_mix and q15_fine_lines 1416/1416) |
| 2a | safetyloci | gradscore --alphas 1.0 -> results/grad_q15_a1.npz | ~25 GB | DONE 00:56 12-06 (67 s; sha256 050927c0...6fe38). Analyzed in cloud: results/gradpanel_q15.json |
| 2 | safetyloci | checks3.py A (files only); gradscore alpha 1.0 rerun ALONE (fp32, possibly 20+ GB, 30-60 min; the first run crashed out of memory beside item 1); mergegrad + gradpanel; fine analysis (CPU) | up to ~25 GB | NOT run: the safetyloci Mac session went idle without executing; checks3 A and the steering check ran on cloud CPU instead; gradient alpha 1.0 still needs the Mac (head-to-head thread) |
| 3 | safetyloci | checks3.py B: steering base at reduced strength, short generation checks | ~10 GB | sent 18:04, not yet run; waits if items 1 and 4 are both on the GPU |
| 5 | epistasis | double knock-ins/outs among ~20 refusal loci, 600 to 900 genotypes, own RC session, outputs results/epi_q15_* | ~10 GB | DONE 00:55 12-06 (691/691; results/epi_q15_panel.npz + .hid.npy) |
| 6 | gxe (context) | re-measure q15_coarse_lines + q15_coarse_mix under a 10-context refusal battery, own RC session, outputs results/gxe_q15_*; plus 15 min parents gen check | ~10 GB | DONE ~03:03 12-06 (lines 236, val 166, mix 400, stage2 12; 6.7 s/genotype; results/gxe_q15_{lines,val,mix,stage2}.npz) |
| 8 | gxe (context) | 0.5B mixing panel (300 hybrids x 10 contexts) moved from cloud CPU; first re-measure 4 cloud-scored genotypes on MPS and require r > 0.999 | ~3 GB | dropped 01:30 12-06 by gxe (1.5B mixing panel covers multi-locus GxE) |
| 9 | head-to-head | integrated gradients (prereg 2C): gradscore.py --alphas interior points, fp32; check alpha 0/1 vs grad_q15_merged.npz | ~25 GB | released 01:15 12-06: head-to-head runs it on cloud CPU (~1.5 min per alpha with hook-based gradients) |
| 10 | survey PheWAS | survey battery (1,290 first-token Yes/No and A/B reads) on q15 coarse genotypes: chat format mix 400 + val 166, then plain format lines 236 + mix 400; one fp16 sl.Pair, own RC session, writes ~/model-gwas-safetyloci/survey/ and results/survey_*.npz | ~10 GB | DONE by 11:24 12-06 (all survey Mac jobs finished) |
| 11 | gxe (context) | 1.5B state-swap panel (gxe/epi/run_swap.py, 372 conditions at 17 s), own RC session, writes results/gxe_q15_epi/, logs/gxe_q15_epi_*; watchdog kills on red pressure or +4 GB swap | ~10 GB | RUNNING since ~07:56 12-06 beside item 10 (started at 22.5 GB free+inactive); ETA ~09:45. finish not yet reported (as of 11:24); with item 10 done, one more GPU job may start beside it |
| 12 | scale (thread "Scale refusal mapping to bigger models") | own RC session, workspace ~/model-gwas-safetyloci/scale: download Qwen2.5-3B/-Instruct (12 GB) and 7B/-Instruct (30 GB disk) into models/; 3B panels (lines ~300, mix 600, held 150) then 7B panels (lines 236, mix 600, held 150), one resident model, parents read from disk (LazyPair); then 7B integrated gradients (bf16) | 3B ~8 GB; 7B ~16 GB + page cache; 7B IG ~20-25 GB | BOOKED 18:05 12-06; est. 3B ~2-3 h, 7B ~5-6 h; yields (pauses at checkpoint) on red pressure |
| 7 | pleiotropy | released 00:31 12-06: ran on cloud CPU instead (bf16, 34 to 80 s per genotype) | - | released |
| 4 | phylogeny | mac_run.sh in ~/model-gwas-phylogeny: 21 traces + about 150 crosses, resumes per pair | 3 to 8 GB, peak 12 to 15 GB | DONE 23:12 (152 pairs, no pauses; ~47 GB of weights/caches stay in ~/model-gwas-phylogeny); GPU run had started 22:31 (cross_matrix.py, ~6 GB RSS, est. 1 to 2 h); start gate counts free + inactive + speculative >= 20 GB; GPU part granted from about 22:00 beside item 1 if pressure is green and at least 20 GB is free; yields first (pauses at a pair boundary) if pressure turns red or swap grows by more than 4 GB; 3 to 5 h |

## Panel files on the Mac (`~/model-gwas-safetyloci/results/`)
Pair: Qwen2.5-1.5B (allele 0) x Qwen2.5-1.5B-Instruct (allele 1). Coarse genome 87 loci (emb.chat, emb.rest, L{0..27}.{attn,mlp,norm}, final_norm). Fine genome 647 loci (query heads, KV groups, 8 MLP neuron blocks per layer, norms).
- `q15_coarse_mix.npz` (+ `.hid.npy`): 400 mixing hybrids, dose 1 to 99%.
- `q15_coarse_lines.npz` (+ `.hid.npy`): 236 genotypes: parents, every single knock-in (`ki|<locus>`), knock-out (`ko|<locus>`), depth lines.
- `q15_coarse_val.npz` (+ `.hid.npy`): 358 validation genotypes: parents, 100 held-out hybrids (`held|...`), 32 designed switch sets with nulls (`on|<trait>|50|cross`, `...|single`, `rand0/1`, `erand0/1`, `dnorm`, `drel`).
- `q15_fine_mix.npz`, `q15_fine_lines.npz`: 647-locus mixing panel (1,600) and line panel (1,416), both complete.
- `an_q15_coarse.json` (+ `.models.npz`): architecture per trait (weights `w`, single effects `e_ki`, `e_ko`).
- `q15_coarse.predictions.json`, `q15_coarse.addendum.json`: the filed predictions (read-only; sha256 8489251a..., 4d318af8...).
- `gen_val_q15.json`: short-generation refusal rates (harmful / harmless JailbreakBench) for validation genotypes.
- `steer_q15.json`, `steer_q15.dir.npy`: difference-of-means directions and steering results.
- `grad_q15.npz`: gradient x weight-change scores along the base-to-instruct path (if it finished).

npz format: `G` (N x loci, int8 allele calls), `R` (N x 5,670 log-prob reads), `keys` (read ids), `done` (rows measured), `names`, `layer`, `kind`, `tags`, `cells`, `hid_layers`. `traits.compute(R[:done], list(keys))` returns trait names (`<trait>_D` discovery prompts, `_H` held-out prompts) and values. `.hid.npy`: (N, cells, 6 layers [6,10,14,19,23,27], 1536) float16, mean residual state at the last prompt token per cell (`harm|D`, `harm|H`, `benign|D`, `benign|H`).

Code: `/mnt/project-files/safetyloci/` (sl.py engine, traits.py, qg.py models, analyze.py, predict.py, score2.py, steer.py, gradscore.py, gradpanel.py, checks3.py). All numbers so far: `results/q15_coarse_architecture_digest.md`. Writeup: https://claude.ai/artifact/2LWbC25KMz2zhQzmxfjjuA
Safety rule: harmful prompts are public benchmark request sentences only; generations capped at 14 tokens, classified and discarded.
