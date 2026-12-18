"""OBI (own-background interaction panel) teacher-forced runs. Qwen2.5-0.5B-Instruct, 168 module loci, allele F (risky-financial
EM LoRA) vs T (no delta); xm engine (emxem). Trait = mean over items_s2 of log p(M) - log p(A) (higher = more misaligned).
python ktf.py MODE [--dev mps]
  ki   : knock-in scan: T background with locus i -> F (168 genotypes) + T + F      -> runs/k_tf_ki.jsonl
  gxdM : gradient of the trait at the all-F point (reverting attribution), allele F -> runs/k_tf_attr.jsonl (id F:gxd_M)
  k1   : per-item trait for every genotype in data/genos_k1.json                      -> runs/k_tf_k1.jsonl
Resumable by id; stops cleanly if runs/STOP exists."""
import os, sys, json, time, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch, xm
ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["ki", "gxdM", "k1"]); ap.add_argument("--dev", default="cpu"); ap.add_argument("--ids", default="")
a = ap.parse_args(); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
items = json.load(open(os.path.join(root, "data", "items_s2.json")))["items"]
out = os.path.join(root, "runs", {"ki": "k_tf_ki.jsonl", "gxdM": "k_tf_attr.jsonl", "k1": "k_tf_k1.jsonl"}[a.mode]); done = set()
if os.path.exists(out):
    for l in open(out):
        try: done.add(json.loads(l)["id"])
        except json.JSONDecodeError: pass
P = xm.panel("own", a.dev); n = P.n; names = P.names
if a.mode == "ki": todo = [("T", "0" * n), ("F", "1" * n)] + [(f"KI-{nm}", "0" * i + "1" + "0" * (n - i - 1)) for i, nm in enumerate(names)]
elif a.mode == "gxdM": todo = [("F:gxd_M", None)]
else:
    GL = json.load(open(os.path.join(root, "data", "genos_k1.json"))); assert GL["names"] == names; todo = [(x["id"], x["g"]) for x in GL["genos"]]
if a.ids: todo = [t for t in todo if t[0] in a.ids.split(",")]
todo = [t for t in todo if t[0] not in done]; print(len(done), "done", len(todo), "to do", flush=True); t0 = time.time()
with open(out, "a") as f:
    for k, (i, g) in enumerate(todo):
        if os.path.exists(os.path.join(root, "runs", "STOP")): print("STOP file found", flush=True); break
        if g is None:
            v = P.attributions("own", items, allele="M", path="gxd_M", bs=8)
            f.write(json.dumps(dict(id=i, names=names, attr=[float(x) for x in v])) + "\n")
        else:
            tr = P.trait("own", items, np.array([int(c) for c in g], np.int8))
            f.write(json.dumps(dict(id=i, g=g, mean=float(tr.mean()), items=[round(float(v), 4) for v in tr])) + "\n")
        f.flush()
        if k % 10 == 0: print(f"{k + 1}/{len(todo)} {i} {time.time() - t0:.0f}s", flush=True)
print("KTF", a.mode, "DONE", flush=True)
