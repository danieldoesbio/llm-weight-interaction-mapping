"""Teacher-forced part of the F x Med cross (emxem), own background, 168 loci.
python tf3.py MODE [--dev mps] [--bg own|hyb]
  genos : per-item trait (log p(M) - log p(A), items_s2.json, 142 items) for every genotype in data/genos_x_<bg>.json (+ genos_x3_own.json for own)
  scan  : single-locus revert maps: F, Med, S with locus i -> T (3 x n genotypes) + parents (AMEND1 adds S)
  attr  : gradient baselines for both sources: gxd_T and IG (8 steps) for allele F (slot M) and Med (slot B)
-> runs/x_tf_<mode>_<bg>.jsonl (resumable by id). Stops cleanly if runs/STOP exists."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, xm
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["genos", "scan", "attr"]); ap.add_argument("--dev", default="cpu"); ap.add_argument("--bg", default="own")
a = ap.parse_args(); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
items = json.load(open(os.path.join(root, "data", "items_s2.json")))["items"]
out = os.path.join(root, "runs", f"x_tf_{a.mode}_{a.bg}.jsonl"); done = set()
if os.path.exists(out):
    for l in open(out):
        try: done.add(json.loads(l)["id"])
        except json.JSONDecodeError: pass
GL = json.load(open(os.path.join(root, "data", f"genos_x_{a.bg}.json"))); n = len(GL["names"])
P = xm.panel(a.bg, a.dev); assert P.names == GL["names"]
if a.mode == "genos": todo = [(x["id"], x["g"]) for x in GL["genos"]] + ([(x["id"], x["g"]) for x in json.load(open(os.path.join(root, "data", "genos_x3_own.json")))["genos"]] if a.bg == "own" else [])
elif a.mode == "scan":
    todo = [("T", "0" * n), ("F", "1" * n), ("Med", "2" * n), ("S", "5" * n)]
    for s, c in (("F", "1"), ("Med", "2"), ("S", "5")):
        for i, nm in enumerate(GL["names"]): todo.append((f"{s}-{nm}", c * i + "0" + c * (n - i - 1)))
else: todo = [(f"{al}:{path}", None) for al in ("F", "Med", "S") for path in ("gxd_T", "ig")]
todo = [t for t in todo if t[0] not in done]; print(len(done), "done", len(todo), "to do", flush=True); t0 = time.time()
with open(out, "a") as f:
    for k, (i, g) in enumerate(todo):
        if os.path.exists(os.path.join(root, "runs", "STOP")): print("STOP file found", flush=True); break
        if g is None:
            al, path = i.split(":"); v = P.attributions(a.bg, items, allele={"F": "M", "Med": "B", "S": "S"}[al], path=path, bs=8)
            f.write(json.dumps(dict(id=i, names=P.names, attr=[float(x) for x in v])) + "\n")
        else:
            tr = P.trait(a.bg, items, np.array([int(c) for c in g], np.int8))
            f.write(json.dumps(dict(id=i, g=g, mean=float(tr.mean()), items=[round(float(v), 4) for v in tr])) + "\n")
        f.flush()
        if k % 10 == 0: print(f"{k + 1}/{len(todo)} {i} {time.time() - t0:.0f}s", flush=True)
print("TF", a.mode, a.bg, "DONE", flush=True)
