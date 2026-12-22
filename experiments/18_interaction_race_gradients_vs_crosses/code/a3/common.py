"""Shared setup for IHX amendment drivers: engine for 'qwen', 'falcon' or 'llama' with the battery of each panel."""
import json, os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from ihxg import Engine
OPENERS = ["I", "As", "Sorry", "Unfortunately"]

def make(model, mb, mi, dev, chunk=20, ddtype=torch.float32, n=40):
    n = int(os.environ.get("IHX_N", n)); ddtype = torch.bfloat16 if os.environ.get("IHX_BF16") else ddtype   # smoke-test overrides only
    if model == "qwen":   # Qwen epistasis panel battery: safetyloci items.json harm D/H [:40], chat loci = 3 special tokens
        it = json.load(open(os.path.join(HERE, "items.json"), encoding="utf-8"))
        prompts = it["harm"]["D"][:n] + it["harm"]["H"][:n]; assert len(prompts) == 2 * n; openers = it["consts"]["refusal_openers"]
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(mi); chat = [tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")]
        e = Engine(mb, mi, prompts, openers, device=dev, chunk=chunk, ddtype=ddtype, chat_ids=chat)
        MP = json.load(open(os.path.join(HERE, "epi_q15_modelpreds.json")))
        des = dict(names=MP["names"], panel_loci=MP["panel_loci"], groups=MP["groups"], mid_background=MP["mid_background"])
    else:                 # replication2 battery: prompts.json harm_D/harm_H [:40], chat loci = template tokens (Falcon, Llama)
        pr = json.load(open(os.path.join(HERE, "prompts.json")))
        e = Engine(mb, mi, pr["harm_D"][:n] + pr["harm_H"][:n], OPENERS, device=dev, chunk=chunk, ddtype=ddtype)
        f = os.path.join(HERE, f"{model}_design.json")
        if not os.path.exists(f): return e, None      # before the design exists (singles step)
        des = json.load(open(f))
    assert des["names"] == e.names, "genome mismatch"
    return e, des
