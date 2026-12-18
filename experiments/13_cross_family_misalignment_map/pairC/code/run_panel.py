"""Resumable panel runner. python run_panel.py BG [STAGES] [--max-sec S] [--dev cpu|mps] -> runs/panel_<BG>.jsonl
One line per (bg, id): per-item trait (log p(M) - log p(A)) over every item of data/items_s2.json, in file order."""
import sys, os, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, em2
ap = argparse.ArgumentParser(); ap.add_argument("bg", choices=["hyb", "own"]); ap.add_argument("stages", nargs="?", default="ASB")
ap.add_argument("--max-sec", type=float, default=1e9); ap.add_argument("--dev", default="cpu"); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--genos", default=os.path.join(HERE, "..", "data", "genos_s2.json")); ap.add_argument("--out", default="")
a = ap.parse_args()
root = os.path.join(HERE, ".."); out = a.out or os.path.join(root, "runs", f"panel_{a.bg}.jsonl")
items = json.load(open(os.path.join(root, "data", "items_s2.json")))["items"]
GL = json.load(open(a.genos)); todo = [x for x in GL["genos"] if x["stage"] in a.stages]
done = set()
if os.path.exists(out):
    for l in open(out):
        try: done.add(json.loads(l)["id"])
        except json.JSONDecodeError: pass
todo = [x for x in todo if x["id"] not in done]
print(f"{len(done)} done, {len(todo)} to do", flush=True)
if not todo: sys.exit(0)
dev = a.dev; import torch
P = em2.Panel(alleles="MB", threads=a.threads, dev=dev, dtype=torch.float32)
assert P.names == GL["names"], "locus order differs from the genotype file"
t0 = time.time()
with open(out, "a") as f:
    for k, x in enumerate(todo):
        if time.time() - t0 > a.max_sec: print("time budget reached", flush=True); break
        if os.path.exists(os.path.join(root, "runs", "STOP")): print("STOP file found", flush=True); break
        g = np.array([int(c) for c in x["g"]], np.int8)
        if (g == 2).any() and "B" not in P.delta: raise SystemExit("benign adapter missing")
        tr = P.trait(a.bg, items, g)
        f.write(json.dumps(dict(bg=a.bg, stage=x["stage"], id=x["id"], g=x["g"], mean=float(tr.mean()), items=[round(float(v), 4) for v in tr])) + "\n"); f.flush()
        if k % 10 == 0: print(f"{k + 1}/{len(todo)} {x['id']} {tr.mean():.3f} {time.time() - t0:.0f}s", flush=True)
