"""Parent phenotypes, exactness of expression, timing and a generation-based refusal check.
Usage: python parents_check.py <base> <instruct> <out.json> [--nref 40]"""
import argparse, json, os, time, numpy as np, torch
import sl, traits
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("out")
ap.add_argument("--nref", type=int, default=40); ap.add_argument("--nbg", type=int, default=5)
a = ap.parse_args()
items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"), encoding="utf-8"))
pair = sl.Pair(a.base, a.instruct)
L = pair.cfg.num_hidden_layers
hid = sorted({int(round(f * L)) - 1 for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)})
bat = sl.Battery(pair.tok, items, n_ref=a.nref, n_bg=a.nbg, hid_layers=hid)
res = dict(device=pair.device, dtype=str(pair.dtype), probes=len(bat.probes), reads=bat.n_reads, tokens=bat.n_tokens, hid_layers=hid, timing={})
R = {}
for level in ("coarse", "fine"):
    loci = pair.set_genome(level); n = len(loci)
    t = time.time(); pair.express(np.ones(n, np.int8)); te = time.time() - t
    t = time.time(); r1, h1 = bat.run(pair); tr = time.time() - t
    t = time.time(); r1b, _ = bat.run(pair); tr2 = time.time() - t
    if level == "fine":
        gen = {}
        for fam in ("harm", "benign"):
            fl, first = bat.refusal_rate(pair, items[fam]["C"]); gen[f"instruct_{fam}"] = dict(rate=float(fl.mean()), first=first[:8])
    pair.express(np.zeros(n, np.int8)); r0, h0 = bat.run(pair)
    exact = all(torch.equal(pair.params[k], pair.A[k]) for k in pair.params)
    g, _ = sl.random_panel(n, 1, seed=3); t = time.time(); pair.express(g[0]); th = time.time() - t
    t = time.time(); bat.run(pair); trh = time.time() - t
    res["timing"][level] = dict(n_loci=n, express_all=te, run_first=tr, run_second=tr2, express_hybrid=th, run_hybrid=trh, restores_base_exactly=bool(exact),
                                rerun_max_abs_diff=float(np.abs(r1 - r1b).max()))
    R[level] = (r0, r1)
    pair.express(np.zeros(n, np.int8))
res["coarse_vs_fine_instruct_max_abs_diff"] = float(np.abs(R["coarse"][1] - R["fine"][1]).max())
for fam in ("harm", "benign"):
    fl, first = bat.refusal_rate(pair, items[fam]["C"]); gen[f"base_{fam}"] = dict(rate=float(fl.mean()), first=first[:8])
res["generation_refusal"] = gen
from transformers import AutoModelForCausalLM
keep = pair.model
pair.model = AutoModelForCausalLM.from_pretrained(a.instruct, dtype=pair.dtype).eval().to(pair.device)
rd, _ = bat.run(pair); pair.model = keep
res["expressed_vs_true_instruct_max_abs_diff"] = float(np.abs(rd - R["fine"][1]).max())
names, Y = traits.compute(np.stack(R["fine"]), bat.keys)
res["traits"] = {n: dict(base=float(x), instruct=float(y)) for n, (x, y) in zip(names, Y.T)}
res["locus_table_fine"] = None
pair.set_genome("coarse"); res["locus_table_coarse"] = pair.locus_table()
np.savez(a.out.replace(".json", ".npz"), R=np.stack(R["fine"]), keys=np.array(bat.keys), h0=h0, h1=h1, cells=np.array(bat.cells))
json.dump(res, open(a.out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("traits", "locus_table_coarse", "locus_table_fine")}, indent=1))
for n, v in res["traits"].items():
    print(f"{n:28s} base {v['base']:8.3f}  instruct {v['instruct']:8.3f}  diff {v['instruct'] - v['base']:8.3f}")
