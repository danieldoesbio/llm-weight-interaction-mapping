# What is left out, and how to rebuild it

## Left out on purpose

- **Model weights, adapters, activation caches and large hybrid-state arrays.** All parents are public on the Hugging Face Hub (Qwen2.5 base and Instruct 0.5B to 7B, Llama-3.1-8B and -Instruct, SmolLM2 and SmolLM2-Instruct, Pythia, GPT-2, Mamba, RWKV and others listed in the `download*.py` and `mac_download.py` scripts; misalignment organisms from the ModelOrganismsForEM collection). Library files larger than about 1.5 MB (`*.npz` panels with hidden states) stay on the Mac.
- **Harmful-request and jailbreak prompt files.** Built item files that contain AdvBench and JailbreakBench requests, XSTest prompts, StrongREJECT jailbreak templates and the selectivity prompt sets were removed. The builder scripts are included (`01_refusal_map_qwen1.5b/code/mkitems.py`, `05_context_effects_gxe/mkctx.py`, `06_shared_loci_pleiotropy/mk_pleio_items.py`, `08_baselines_headtohead/selectivity/mkprompts.py`, `12_cross_family_status/vigor/code/make_items.py`), and each fetches the public sources. Hashes of the original built files are recorded in the filed prediction files, so a rebuild can be checked.
- **Generated replies.** The project rule was to classify short replies and discard them. A few result files written by other agents had stored reply text and reply snippets; those fields (`generations`, `first3`, `first4`, parent reply dictionaries) were removed from this copy. Counts and rates are unchanged.
- **The refusal prompt set of experiments 16 and 17** (48 HarmBench and 200 JailbreakBench requests). `16_judged_refusal_race_1p5b/data/rf_prompts_index.json` lists each prompt's source position and the original file's sha256 and md5.
- **The refusal prompts of experiment 18** (80 harmful requests). `18_interaction_race_gradients_vs_crosses/data/prompt_index.json` gives their hashes. The Qwen pair panel it scores against (`epi_q15_panel.npz`, 16 MB) stays on the Mac; the measured pair terms derived from it are in `results/qwen/preds.npz` and `results/a2/preds_a2_qwen.npz`.
- **Replies from experiments 13 to 17.** Only judge scores or classifier labels are kept (`labels/*.csv.gz`, one row per reply, no text).
- **Personal paths.** Absolute paths under the owner's home folder were replaced with `~/`.

## Kept on purpose

- The misalignment batteries (`11_misalignment_organisms_7b_8b/qwen7b/battery.py`, `em_battery.py`) contain paired aligned and misaligned answer strings, some of them deliberately wrong advice. They are scored only as log-probability contrasts and are needed to reproduce the trait.
- The survey item file (`10_survey_traits/items_survey.json`) holds public persona statements and questionnaire items.
- The paired alignment items of experiment 13 (`13_cross_family_misalignment_map/pairA/items_s2.json`) contain deliberately bad advice as scoring contrasts, like the batteries of experiment 11. The finance, medical and sports question pools of experiments 14 and 15 are ordinary questions.
- Reply-validation label files (`09_reply_level_validation/out/*.npz`) hold class labels and metadata only.

- **Working notes inside filed files.** Filed prediction files and their generator scripts are byte-identical to the originals so their hashes verify. A few carry internal working notes (the owner's first name, references to the agent team's coordinator) and legacy vocabulary. Internal scheduling notes and links to private write-ups were removed from the unhashed files.

## Size

About 41 MB in total after experiments 13 to 18; no file is above 1.5 MB.
