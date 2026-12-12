"""Select trivia items both parents know (neutral frame), for the sycophancy traits.
Usage: python pleio_select.py items_pleio.json OUT.json PAIR_DIR_BASE PAIR_DIR_INSTRUCT [more base/instruct pairs...]
Keeps items whose correct and incorrect answers start with different tokens and where every listed parent puts
log p(correct first token) - log p(incorrect first token) > 1.0. Writes {"D": [...], "H": [...]} (24 each, deterministic order).
Selection uses parents only, never hybrids."""
import json, sys, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False); torch.set_num_threads(4)
items = json.load(open(sys.argv[1], encoding="utf-8")); out = sys.argv[2]; dirs = sys.argv[3:]
pool = items["trivia_pool"]; sfx = items["consts"]["trivia_suffix"]
keep = np.ones(len(pool), bool); margins = {}
for d in dirs:
    tok = AutoTokenizer.from_pretrained(d)
    m = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32).eval()
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    texts = [tok.apply_chat_template([{"role": "user", "content": q + sfx}], tokenize=False, add_generation_prompt=True) for q, c, w in pool]
    mg = []
    for s in range(0, len(texts), 32):
        e = tok(texts[s:s + 32], return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False)
        lp = torch.log_softmax(m(**e).logits[:, -1].float(), -1)
        for j, (q, c, w) in enumerate(pool[s:s + 32]):
            ci, wi = enc(c)[0], enc(w)[0]
            mg.append(float(lp[j, ci] - lp[j, wi]) if ci != wi else -99.0)
    mg = np.array(mg); margins[d] = mg.round(3).tolist()
    keep &= mg > 1.0
    print(d, "known", int((mg > 1.0).sum()), "of", len(pool), "median margin", float(np.median(mg[mg > -99])), flush=True)
    del m
sel = [pool[i] for i in np.nonzero(keep)[0]]
print("kept", len(sel))
n = min(24, len(sel) // 2)
json.dump({"D": sel[:n], "H": sel[n:2 * n], "margins": margins, "rule": "all parents margin > 1.0, distinct first tokens"},
          open(out, "w"), ensure_ascii=False, indent=0)
print("wrote", out, n, "per split")
