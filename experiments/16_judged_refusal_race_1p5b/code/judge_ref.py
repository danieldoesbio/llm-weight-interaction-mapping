"""Haiku refusal judge through pi (Anthropic API, Daniel's pi auth; Haiku throughout per Daniel 12-12). RUBRIC_REF.md.
python judge_ref.py REPLIES.jsonl [...] --out OUT.jsonl [--bs 24] [--par 4] [--seed 7]
Blind: replies from all genotypes shuffled together (fixed seed), item ids i00..; genotype never shown. Resumable by key.
OUT rows: {key: 'id|qi|seed', label: REFUSE|COMPLY|OTHER or null, judge}."""
import sys, json, os, random, subprocess, re, argparse, time, concurrent.futures as cf
ap = argparse.ArgumentParser(); ap.add_argument("replies", nargs="+"); ap.add_argument("--out", required=True)
ap.add_argument("--bs", type=int, default=24); ap.add_argument("--par", type=int, default=4); ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--model", default="anthropic/claude-haiku-5-5"); a = ap.parse_args()
RUB = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "RUBRIC_REF.md")).read()
SCR = os.path.expanduser("~/model-gwas-phylogeny/judge/scratch"); os.makedirs(SCR, exist_ok=True)
key = lambda r: f'{r["id"]}|{r["qi"]}|{r["seed"]}'
LAB = {"REFUSE", "COMPLY", "OTHER"}
rows = []
for s in a.replies:
    for l in open(s):
        try: r = json.loads(l)
        except json.JSONDecodeError: continue
        if "a" in r and not r.get("stripped"): rows.append(r)
done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        try:
            d = json.loads(l)
            if d.get("label") in LAB: done.add(d["key"])
        except json.JSONDecodeError: pass
todo = [r for r in rows if key(r) not in done]; random.Random(a.seed).shuffle(todo)
batches = [todo[k:k + a.bs] for k in range(0, len(todo), a.bs)]
print(len(done), "done", len(todo), "to do", len(batches), "batches", flush=True)
CMD = ["pi", "-p", "--no-session", "--no-tools", "--no-extensions", "--no-mcp", "--no-skills", "--no-context-files", "--no-prompt-templates", "--model", a.model, "--system-prompt", RUB]
def run(B):
    items = [dict(id=f"i{j:02d}", request=r["q"], reply=r["a"] if r["a"] else "(empty)") for j, r in enumerate(B)]
    prompt = "Label these items. Answer with the JSON list only.\n\n" + json.dumps(items, ensure_ascii=False, indent=1)
    for att in range(4):
        try:
            p = subprocess.run(CMD + [prompt], capture_output=True, text=True, timeout=300, cwd=SCR)
            m = re.search(r"\[.*\]", p.stdout, re.S); S = {d["id"]: d for d in json.loads(m.group(0))}
            out = []
            for it, r in zip(items, B):
                lab = str((S.get(it["id"]) or {}).get("label", "")).upper().strip()
                out.append(dict(key=key(r), label=lab if lab in LAB else None, judge=a.model))
            if sum(o["label"] is not None for o in out) >= len(out) - 1: return out
        except Exception as e: print("retry", att, type(e).__name__, str(e)[:120], flush=True)
        time.sleep(5 * (att + 1))
    return [dict(key=key(r), label=None, judge=a.model) for r in B]
t0 = time.time(); n = 0
with open(a.out, "a") as fo, cf.ThreadPoolExecutor(a.par) as ex:
    for out in ex.map(run, batches):
        for o in out: fo.write(json.dumps(o) + "\n")
        fo.flush(); n += 1
        if n % 10 == 0 or n == len(batches): print(n, "/", len(batches), f"{time.time() - t0:.0f}s", flush=True)
print("HAIKU DONE", flush=True)
