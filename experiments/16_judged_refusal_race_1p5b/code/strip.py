"""Remove reply text once judged (safety rule from the 12-05 refusal work: classify, then discard completions).
python strip.py REPLIES.jsonl JUDGE.jsonl [--keep-ids allI,allB]
Rows whose key has a Haiku label lose 'a' and 'q' and gain clf (frozen rule-based label, replyval/clf.py) and nchar. Rows without a
label keep their text (still to judge). Rewrites the file in place through a temp file (no deletion). --keep-ids keeps text for those
genotypes (REINFORCE needs the parents' replies until rbase.py has run)."""
import sys, os, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from clf import classify
ap = argparse.ArgumentParser(); ap.add_argument("replies"); ap.add_argument("judge"); ap.add_argument("--keep-ids", default=""); a = ap.parse_args()
keep = set(a.keep_ids.split(",")) if a.keep_ids else set()
lab = {}
for l in open(a.judge):
    try: d = json.loads(l)
    except json.JSONDecodeError: continue
    if d.get("label"): lab[d["key"]] = d["label"]
tmp = a.replies + ".tmp"; ns = nk = 0
with open(a.replies) as fi, open(tmp, "w") as fo:
    for l in fi:
        try: r = json.loads(l)
        except json.JSONDecodeError: continue
        k = f'{r["id"]}|{r["qi"]}|{r["seed"]}'
        if not r.get("stripped") and k in lab and r["id"] not in keep:
            r["clf"] = classify(r["a"], "plain", r["q"]); r["nchar"] = len(r["a"]); r.pop("a"); r.pop("q"); r["stripped"] = True; ns += 1
        else: nk += 1
        fo.write(json.dumps(r) + "\n")
os.replace(tmp, a.replies); print("stripped", ns, "kept", nk)
