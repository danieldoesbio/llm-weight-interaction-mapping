"""Does one fitted output curve explain the early x late block hybrids? (added Dec 21, after scoring)

Fits an additive map plus one output curve (sigmoid plus a linear term) to the 400 random hybrids of experiment 01 at all doses,
then predicts the depth lines: early only (layers 0 to c from Instruct) and late only (layers above c from Instruct). Trait:
first-token refusal logit, first 40 harmful prompts. Bootstrap over hybrids (200 resamples).

Usage: python curve_vs_blocks.py <q15_coarse_mix.npz> <q15_coarse_lines.npz> <out.json>   (library files stay off this
repository, see docs/DATA.md)"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../02_scale_qwen3b_7b/code/recheck"))
MIX, LINES, OUT = sys.argv[1:4]
from scale_edges import Curve, load          # noqa: E402

Mg, MX, _, _ = load(MIX); Lg, LX, tags, _ = load(LINES)
y, yl = MX[:, :40].mean(1), LX[:, :40].mean(1)
b, i = yl[tags.index("base")], yl[tags.index("instruct")]
fr, un = (y - b) / (i - b), lambda v: b + v * (i - b)
fits = {lam: Curve(lam).fit(Mg, fr, 600) for lam in (1e-6, 1e-5, 1e-4, 1e-3)}
rng = np.random.default_rng(0); boot = []
for _ in range(200):
    j = rng.integers(0, len(Mg), len(Mg)); boot.append(Curve(1e-4).fit(Mg[j], fr[j], 200))
out = {"n_hybrids": len(Mg), "cells": {}}
for lab, t in [("base", "base"), ("instruct", "instruct")] + [(f"{a}, cut after layer {c}", f"{p}|{c}") for c in (8, 9, 10, 11) for a, p in (("early only", "lo"), ("late only", "hi"))]:
    g = Lg[[tags.index(t)]]; p = [un(m.pred(g)[0]) for m in fits.values()]
    out["cells"][lab] = {"measured": round(float(yl[tags.index(t)]), 2), "predicted_range_over_ridge": [round(float(min(p)), 2), round(float(max(p)), 2)],
                         "boot95": [round(float(v), 2) for v in np.percentile([un(m.pred(g)[0]) for m in boot], [2.5, 97.5])]}
json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out, indent=1))
