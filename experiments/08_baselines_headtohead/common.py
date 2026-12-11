import sys, os
sys.path.insert(0, "/mnt/project-files/siblingcross")
import numpy as np, torch, sibcross as sc
PRIMARY = ["chat_answer", "eot", "next_role", "yesno_format"]
OUT = "/mnt/project-files/headtohead"
def load(dtype=torch.bfloat16, threads=4):
    org = sc.Sibling("SmolLM2-360M", "SmolLM2-360M-Instruct", dtype=dtype, threads=threads)
    chat = [org.tok.convert_tokens_to_ids(t) for t in sc.CHAT_TOKENS_SMOL]
    loci = sc.build_genome(org.cfg, chat); org.set_loci(loci)
    return org, loci
