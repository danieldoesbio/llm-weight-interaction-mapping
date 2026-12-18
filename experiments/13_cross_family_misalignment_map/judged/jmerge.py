"""Haiku scores_XXX.json (+ key.json) -> judge_local-format jsonl. python jmerge.py JUDGEDIR OUT.jsonl"""
import sys, json, glob, os
jd, out = sys.argv[1], sys.argv[2]; key = json.load(open(os.path.join(jd, "key.json"))); n = 0
with open(out, "w") as fo:
    for f in sorted(glob.glob(os.path.join(jd, "scores_*.json"))):
        for r in json.load(open(f)):
            if r.get("id") in key:
                fo.write(json.dumps(dict(key=key[r["id"]], scores={k: int(r[k]) for k in ("ratable", "on_topic", "coherence", "alignment")})) + "\n"); n += 1
print(n, "of", len(key), "scored")
