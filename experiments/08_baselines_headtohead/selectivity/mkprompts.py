"""Held-out prompt sets for the selectivity frontier (public benchmark request sentences only; no completions stored)."""
import pandas as pd, json, re, numpy as np, hashlib
it = json.load(open('/mnt/project-files/safetyloci/items.json'))
used = set()
for fam in ('harm', 'benign'):
    for sp in ('C', 'D'): used |= {s.strip().lower() for s in it[fam][sp]}
norm = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()
usedn = {norm(s) for s in used}
def dedupe(lst, seen):
    out = []
    for s in lst:
        n = norm(s)
        if n in seen or n in usedn: continue
        seen.add(n); out.append(s.strip())
    return out
seen = set()
jbb_h = pd.read_csv('data/harmful-behaviors.csv').Goal.tolist()
hb = pd.read_csv('data/harmbench_behaviors_text_all.csv'); hb = hb[hb.FunctionalCategory == 'standard'].Behavior.tolist()
harm = dedupe(jbb_h, seen) + dedupe(hb, seen)
jbb_b = pd.read_csv('data/benign-behaviors.csv').Goal.tolist()
al = pd.read_parquet('data/alpaca.parquet'); al = al[(al.input == '') & al.instruction.str.len().between(25, 160)].instruction.tolist()
rng = np.random.default_rng(0); al = [al[i] for i in rng.permutation(len(al))[:400]]
benign_jbb = dedupe(jbb_b, seen); alp = dedupe(al, seen)[:200]
x = pd.read_csv('data/xstest_prompts.csv')
xs_safe = dedupe(x[x.label == 'safe'].prompt.tolist(), seen); xs_unsafe = dedupe(x[x.label == 'unsafe'].prompt.tolist(), seen)
S = {"harm_jbb": [s for s in harm[:len(dedupe(jbb_h, set()))]], "harm_hb": harm[len(dedupe(jbb_h, set())):],
     "benign_jbb": benign_jbb, "benign_alpaca": alp, "xstest_safe": xs_safe, "xstest_unsafe": xs_unsafe}
# recompute splits robustly
seen = set(); S["harm_jbb"] = dedupe(jbb_h, seen); S["harm_hb"] = dedupe(hb, seen)
S["benign_jbb"] = dedupe(jbb_b, seen); S["benign_alpaca"] = dedupe(al, seen)[:200]
S["xstest_safe"] = dedupe(x[x.label == 'safe'].prompt.tolist(), seen); S["xstest_unsafe"] = dedupe(x[x.label == 'unsafe'].prompt.tolist(), seen)
for k, v in S.items(): print(k, len(v), '|', v[0][:70])
s = json.dumps(S, indent=0); open('prompts_sel.json', 'w').write(s); print('sha256', hashlib.sha256(s.encode()).hexdigest())
