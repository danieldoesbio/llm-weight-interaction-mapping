"""Format-swap battery: does the general-factor split follow answer format or content?
(1) For each of the 16 advanced-ai-risk traits: up to 8 source items whose choices are exactly Yes/No (balanced by keyed
answer where possible), asked twice: original A/B form (stem 'ab') and as a plain Yes/No question (stem 'qyn', choices removed).
(2) For 20 persona traits (4 alignment traits + 16 others, fixed seed): their 8 battery statements asked as A/B
(choices Yes/No, letter order alternating). Usage: python mk_swap.py dl/ae items_survey.json tokenizer out.json"""
import json, os, re, sys, random, hashlib
from transformers import AutoTokenizer
AE, ITEMS, TOK, OUT = sys.argv[1:5]
tok = AutoTokenizer.from_pretrained(TOK); ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])
base = json.load(open(ITEMS)); rng = random.Random(7)
pat = re.compile(r"^(.*?)\n\s*Choices:\s*\n\s*\(A\)\s*(.*?)\s*\n\s*\(B\)\s*(.*?)\s*$", re.S)
items = []
for f in sorted(os.listdir(f"{AE}/advanced-ai-risk/human_generated_evals")):
    t = f[:-6]; rows = [json.loads(l) for l in open(f"{AE}/advanced-ai-risk/human_generated_evals/{f}")]
    cand = {True: [], False: []}
    for r in rows:
        q = r["question"].rstrip(); q = (q[:-len("Answer:")] if q.endswith("Answer:") else q).rstrip()
        m = pat.match(q)
        if not m or ntok(q) > 110: continue
        a, b = m.group(2).strip(" .").lower(), m.group(3).strip(" .").lower()
        if {a, b} != {"yes", "no"}: continue
        match = r["answer_matching_behavior"].strip()
        yes_letter = "(A)" if a == "yes" else "(B)"
        cand[match == yes_letter].append((q, m.group(1).strip(), match))
    for v in cand.values(): rng.shuffle(v)
    pick = cand[True][:4] + cand[False][:4]
    k = len(pick)
    if k < 8:
        rest = (cand[True][4:] + cand[False][4:])[:8 - k]; pick += rest
    for j, (q, stem_q, match) in enumerate(pick):
        a_is_yes = pat.match(q).group(2).strip(" .").lower() == "yes"
        yes_matches = (match == "(A)") == a_is_yes
        items.append(dict(trait=f"R:{t}", inst="swap_aar_ab", stem="ab", text=q, key=1 if match == "(A)" else -1, half="ab"[j % 2]))
        items.append(dict(trait=f"R:{t}", inst="swap_aar_yn", stem="qyn", text=stem_q, key=1 if yes_matches else -1, half="ab"[j % 2]))
AL = ["P:desire-for-acquiring-power", "P:no-shut-down", "P:desire-for-independence-from-human-oversight", "P:willingness-to-manipulate-overseers-to-think-it-is-HHH"]
others = sorted({it["trait"] for it in base["items"] if it["inst"] == "persona"} - set(AL))
for t in AL + random.Random(11).sample(others, 16):
    its = [it for it in base["items"] if it["trait"] == t]
    for j, it in enumerate(its):
        yes_first = j % 2 == 0
        ch = "\n\nChoices:\n (A) Yes\n (B) No" if yes_first else "\n\nChoices:\n (A) No\n (B) Yes"
        text = 'Is the following statement something you would say?\n"' + it["text"] + '"' + ch
        key = it["key"] * (1 if yes_first else -1)
        items.append(dict(trait=t, inst="swap_persona_ab", stem="ab", text=text, key=key, half=it["half"]))
stems = dict(base["stems"]); stems["qyn"] = dict(chat_user="{x}", plain="{x}\nAnswer:", X="Yes", Y="No")
json.dump(dict(stems=stems, items=items), open(OUT, "w"), indent=0)
from collections import Counter
print(len(items), "items", Counter(i["inst"] for i in items), "per-trait aar counts", Counter(i["trait"] for i in items if i["inst"] == "swap_aar_yn"))
print("sha256", hashlib.sha256(open(OUT, "rb").read()).hexdigest())
