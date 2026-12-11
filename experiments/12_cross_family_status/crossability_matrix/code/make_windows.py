"""Pick text windows that EVERY tokenizer in the panel cuts into the same T spans.

Then position t means the same characters in every model, so each model is traced
once and any pair can be mapped and crossed from the cached states.
Output: windows.pt = {texts, register, split, ids: {model: (n, T+1) LongTensor}}.
"""
import sys, os, json, hashlib, random, torch
from transformers import AutoTokenizer
from models import PANEL, path

T, OUT = 24, sys.argv[1]
N_FIT = dict(ts=360, wk=180)
N_EVAL = dict(ts=80, wk=80)
toks = {m: AutoTokenizer.from_pretrained(path(m)) for m in PANEL}
uniq = {}
for m, tk in toks.items():   # dedupe identical tokenizers by vocab size + class
    uniq.setdefault((type(tk).__name__, len(tk)), m)
ref = list(uniq.values())
print("distinct tokenizers:", ref)

stories = [" ".join(s.split()) for s in open(os.environ.get("PROBE_TS", "/mnt/project-files/models/probe.txt")).read().split("<|endoftext|>") if len(s.split()) > 30]
wiki = [" ".join(l.split()) for l in open(os.environ.get("PROBE_WK", "/mnt/project-files/models/probe_wikitext.txt")) if len(l.split()) > 40 and not l.strip().startswith("=")]
random.Random(0).shuffle(stories); random.Random(1).shuffle(wiki)


def windows(lines, need):
    out = []
    for li, s in enumerate(lines):
        words = s.split(" ")
        st = 0
        while st < len(words) - 10:
            t = " " + " ".join(words[st:st + 50])
            ends = None
            for m in ref:
                e = [x[1] for x in toks[m](t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]]
                if len(e) < T: ends = None; break
                e = e[:T]
                if ends is None: ends = e
                elif e != ends: ends = None; break
            if ends is not None and all(b > a for a, b in zip([0] + ends[:-1], ends)):
                out.append((li, t[:ends[-1]]))
                st += len(t[:ends[-1]].split()) + 1
            else:
                st += 6
        if len({l for l, _ in out}) and len(out) >= need:
            break
    return out[:need]


rows = []
# fit and eval come from disjoint stories / paragraphs
for reg, lines in (("ts", stories), ("wk", wiki)):
    half = len(lines) // 2
    for split, pool, n in (("fit", lines[:half], N_FIT[reg]), ("eval", lines[half:], N_EVAL[reg])):
        w = windows(pool, n)
        print(reg, split, len(w))
        rows += [(reg, split, t) for _, t in w]
texts = [r[2] for r in rows]
ids = {}
for m, tk in [(r, toks[r]) for r in ref] + [(m, t) for m, t in toks.items() if m not in ref]:
    bos = tk.bos_token_id if tk.bos_token_id is not None else tk.eos_token_id
    enc = tk(texts, add_special_tokens=False)["input_ids"]
    ids[m] = torch.tensor([[bos] + e[:T] for e in enc])
    # sanity: every model sees the same spans
    om = tk(texts, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    ends = [[x[1] for x in o[:T]] for o in om]
    if m == ref[0]:
        ends0 = ends
    bad = sum(e != e0 for e, e0 in zip(ends, ends0))
    print(f"{m}: windows with different spans = {bad}")
    assert bad == 0, m
torch.save(dict(texts=texts, register=[r[0] for r in rows], split=[r[1] for r in rows], ids=ids, T=T), OUT)
print("saved", len(texts))
h = hashlib.sha256(json.dumps(texts).encode()).hexdigest()
print("texts sha256", h, "(cloud run: ea81f324b792968898444968ce46adeb318e45d41031f402027263eb67d9d808)")
assert h == "ea81f324b792968898444968ce46adeb318e45d41031f402027263eb67d9d808", "windows differ from the cloud run"
