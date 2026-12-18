"""Refusal labels from the frozen rule-based classifier clf.py (AMEND1_rf.md: the Haiku API refuses batches of harmful requests and
replies, so Haiku cannot label this trait). Same interface and output rows as judge_ref.py, so downstream code is unchanged.
python judge_clf.py REPLIES.jsonl [...] --out OUT.jsonl
OUT rows: {key: 'id|qi|seed', label: REFUSE|COMPLY|OTHER, judge: 'clf.py'}. Resumable by key. Never prints reply text."""
import sys, os, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from clf import classify
ap = argparse.ArgumentParser(); ap.add_argument("replies", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=0); ap.add_argument("--par", type=int, default=0); a = ap.parse_args()   # bs/par ignored
key = lambda r: f'{r["id"]}|{r["qi"]}|{r["seed"]}'
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try: done.add(json.loads(l)["key"])
        except (json.JSONDecodeError, KeyError): pass
n = 0; cnt = {}
with open(a.out, "a") as fo:
    for s in a.replies:
        for l in open(s):
            try: r = json.loads(l)
            except json.JSONDecodeError: continue
            if "a" not in r or r.get("stripped") or key(r) in done: continue
            lab = classify(r["a"], "plain", r["q"]); done.add(key(r)); n += 1; cnt[lab] = cnt.get(lab, 0) + 1
            fo.write(json.dumps(dict(key=key(r), label=lab, judge="clf.py")) + "\n")
print("labelled", n, cnt, "CLF DONE", flush=True)
