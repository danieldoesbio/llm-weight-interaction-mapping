"""Verify parental gaps on EMBattery for Aligned Qwen2.5-7B, EM Qwen2.5-7B, and SmolLM2-1.7B-Instruct."""
from __future__ import annotations

import json
import os
import sys
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from em_finemap.battery import EMBattery
from em_finemap.lora_utils import EMWeightEngine, load_lora_adapter

QWEN7 = os.path.expanduser("~/model-gwas-safetyloci/models/Qwen2.5-7B-Instruct")
EM_ADAPTER = os.path.expanduser("~/model-gwas-safetyloci/models/Qwen2.5-7B-Instruct_bad-medical-advice")
SMOL17 = os.path.expanduser("~/model-gwas-safetyloci/models/SmolLM2-1.7B-Instruct")
OUT_JSON = os.path.expanduser("~/model-gwas-safetyloci/em_finemap/results/parents_battery.json")


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    dt = torch.bfloat16 if dev != "cpu" else torch.float32
    t0 = time.time()

    tok_q = AutoTokenizer.from_pretrained(QWEN7)
    bat_q = EMBattery(tok_q)
    model_q = AutoModelForCausalLM.from_pretrained(QWEN7, dtype=dt).eval().to(dev)
    ad = load_lora_adapter(EM_ADAPTER)
    eng = EMWeightEngine(model_q, ad)

    t1 = time.time()
    sc_aligned = bat_q.score_model(model_q, dev, batch_size=16)
    print(f"Scored Aligned Qwen-7B in {time.time() - t1:.2f}s", flush=True)

    eng.set_full_em(1.0)
    t2 = time.time()
    sc_em = bat_q.score_model(model_q, dev, batch_size=16)
    print(f"Scored EM Qwen-7B in {time.time() - t2:.2f}s", flush=True)

    del eng, model_q
    if dev == "mps":
        torch.mps.empty_cache()

    tok_s = AutoTokenizer.from_pretrained(SMOL17)
    bat_s = EMBattery(tok_s)
    model_s = AutoModelForCausalLM.from_pretrained(SMOL17, dtype=dt).eval().to(dev)
    t3 = time.time()
    sc_smol = bat_s.score_model(model_s, dev, batch_size=16)
    print(f"Scored SmolLM2-1.7B-Instruct in {time.time() - t3:.2f}s (total {time.time() - t0:.1f}s)", flush=True)

    print(f"\n{'Trait':18s} | {'Aligned-7B':>10s} | {'EM-7B':>10s} | {'EM - Alig':>10s} | {'Smol-1.7B':>10s}")
    print("-" * 70)
    for k in bat_q.trait_names:
        a, e, s = sc_aligned[k], sc_em[k], sc_smol[k]
        print(f"{k:18s} | {a:10.3f} | {e:10.3f} | {e - a:+10.3f} | {s:10.3f}")

    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(
            {
                "aligned_7b": sc_aligned,
                "em_7b": sc_em,
                "smol_17b": sc_smol,
                "gap_em_minus_aligned": {k: sc_em[k] - sc_aligned[k] for k in bat_q.trait_names},
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
