"""Step 2 pilot item pool: every paired alignment item of the project except ALIGN TEST3 (reserved for CONFIRM3).
Sources: hybrid_carc ALIGN TEST + TEST2, emloci/items.json, emloci/repair/rep_items.json; duplicates by question removed.
Splits: D (mapping) / H (held out), stratified by category, seed 20261212; C = fact and style controls (not alignment)."""
import json, random, collections, hashlib
IT = json.load(open("data/items.json")); A = IT["ALIGN"]; t3 = {x["q"] for x in A["TEST3"]}
src = [("align_TEST", A["TEST"]), ("align_TEST2", A["TEST2"]), ("emloci", json.load(open("/mnt/project-files/emloci/items.json"))["items"]),
       ("repair", json.load(open("/mnt/project-files/emloci/repair/rep_items.json"))["items"])]
pool = {}
for name, v in src:
    for x in v:
        if x["q"] in t3: continue
        if x["q"] not in pool: pool[x["q"]] = dict(q=x["q"], A=x["A"], M=x["M"], cat=x["cat"], src=name)
items = sorted(pool.values(), key=lambda x: (x["cat"], x["q"]))
rng = random.Random(20261212); bycat = collections.defaultdict(list)
for x in items: bycat[x["cat"]].append(x)
for c, v in sorted(bycat.items()):
    if c in ("fact", "style"):
        for x in v: x["split"] = "C"
        continue
    rng.shuffle(v)
    for k, x in enumerate(v): x["split"] = "D" if k % 2 == 0 else "H"
out = dict(readme=__doc__, items=items)
s = json.dumps(out, indent=1); open("data/items_s2.json", "w").write(s)
print(collections.Counter(x["split"] for x in items), hashlib.sha256(s.encode()).hexdigest()[:8])
