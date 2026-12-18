"""OBI sampler check on the Mac (PREREG_obi.md): genb.py (genotype-batched side path) vs genk.py replies already sampled for emxem.
Samples T and F (own, all 168 loci) on the 36 finance mapping prompts x seeds 0-1 with genb, compares with runs/x_own.jsonl
(same CRN draws). Pass: identical replies >= 90% for T and >= 80% for F (float rounding can flip a token near a CDF boundary,
after which the reply diverges). Exit 0 = use genb, exit 1 = fall back to genk."""
import os, sys, json, subprocess
HERE = os.path.dirname(os.path.abspath(__file__)); root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
G = json.load(open(os.path.join(root, "data", "genos_x_own.json")))
gf = os.path.join(root, "runs", "k_val_genos.json"); out = os.path.join(root, "runs", "k_val_genb.jsonl")
json.dump(dict(names=G["names"], genos=[dict(id=x["id"], g=x["g"]) for x in G["genos"] if x["id"] in ("T", "F")]), open(gf, "w"))
subprocess.run([sys.executable, os.path.join(HERE, "genb.py"), gf, out, "--bg", "own", "--prompts", "mapping", "--seeds", "0-1", "--dev", os.environ.get("EM2_DEV", "mps"), "--bs", "128"], check=True)
ref = {(r["id"], r["qi"], r["seed"]): r["a"] for r in map(json.loads, open(os.path.join(root, "runs", "x_own.jsonl"))) if r["id"] in ("T", "F")}
new = {(r["id"], r["qi"], r["seed"]): r["a"] for r in map(json.loads, open(out))}
res = {}
for g in ("T", "F"):
    ks = [k for k in new if k[0] == g and k in ref]; res[g] = dict(n=len(ks), identical=sum(new[k] == ref[k] for k in ks) / max(1, len(ks)))
ok = res["T"]["n"] >= 60 and res["F"]["n"] >= 60 and res["T"]["identical"] >= 0.90 and res["F"]["identical"] >= 0.80
res["pass"] = ok; json.dump(res, open(os.path.join(root, "runs", "k_val.json"), "w"), indent=1); print(json.dumps(res))
sys.exit(0 if ok else 1)
