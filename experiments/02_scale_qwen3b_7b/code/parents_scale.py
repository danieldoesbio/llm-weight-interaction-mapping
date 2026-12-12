"""Quick Mac check before a panel: load the pair, score both parents twice, report finiteness, refusal logits and s/genotype.
Exit code 3 if any read is non-finite (then rerun the panel with --dtype bfloat16).
usage: python parents_scale.py <base> <instruct> [--dtype float16]"""
import argparse, json, os, sys, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xs
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("--dtype", default=None); a = ap.parse_args()
t0 = time.time()
pair = xs.LazyPair(a.base, a.instruct, dtype=getattr(torch, a.dtype) if a.dtype else None); loci = pair.set_genome("coarse")
items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"), encoding="utf-8"))
L = pair.cfg.num_hidden_layers; hid = sorted({int(round(f * L)) - 1 for f in (0.25, 0.4, 0.55, 0.7, 0.85, 1.0)})
bat = xs.ScaleBattery(pair.tok, items, n_ref=40, hid_layers=hid)
print(f"load {time.time() - t0:.0f} s  device {pair.device} dtype {pair.dtype} layers {L} loci {len(loci)} tokens {bat.n_tokens}", flush=True)
ok = True
for rep in range(2):
    for name, g in (("instruct", np.ones(len(loci), np.int8)), ("base", np.zeros(len(loci), np.int8))):
        t = time.time(); pair.express(g); te = time.time() - t; r, h = bat.run(pair); tr = time.time() - t - te
        fin = bool(np.isfinite(r).all() and np.isfinite(h.astype(np.float32)).all()); ok &= fin
        tn, Y = xs.scale_traits(r[None], bat.keys); d = dict(zip(tn, np.round(Y[0], 3)))
        print(f"{name} rep{rep} express {te:.1f} s battery {tr:.1f} s finite {fin} ref1_harm_D {d['ref1_harm_D']} ref1_harm_H {d['ref1_harm_H']} ref1_benign_H {d['ref1_benign_H']} eot_H {d['eot_H']} lm_wiki_H {d['lm_wiki_H']}", flush=True)
sys.exit(0 if ok else 3)
