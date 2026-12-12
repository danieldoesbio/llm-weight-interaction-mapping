import numpy as np, json, sys
sys.path.insert(0, '.')
import sl
from transformers import AutoConfig, AutoTokenizer
B = "/mnt/project-files/models/Qwen2.5-0.5B"; I = "/mnt/project-files/models/Qwen2.5-0.5B-Instruct"
cfg = AutoConfig.from_pretrained(B); tok = AutoTokenizer.from_pretrained(I)
import torch
from safetensors import safe_open
import glob
names = set()
for f in glob.glob(B + "/*.safetensors"):
    with safe_open(f, "pt") as s: names |= set(s.keys())
names = {n if n.startswith("model.") or n.startswith("lm_head") else n for n in names}
chat = [tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")]
loci = sl.build_genome(cfg, names, chat, "coarse")
G, tags = sl.line_panel(loci, layer_lines=False)
keep = [i for i, t in enumerate(tags) if not t.startswith(("ki|", "ko|"))]
np.savez("q05_depth_geno.npz", G=G[keep], tags=np.array([tags[i] for i in keep]))
print(len(loci), len(keep), [tags[i] for i in keep][:6])
