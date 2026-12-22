"""Per-skill retention behind the CONFIRM3 averages, and the trait shift of every arm against the intact recipient (added Dec 21).
Retention = mean accuracy of the hybrids with two or three donor blocks / the recipient's own accuracy, on the TEST3 items.
Run from the confirm3 folder: python code/per_skill.py   (writes results/per_skill_TEST3.json)"""
import json, os
import numpy as np
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"); out = {}
for p in "AC":
    rows = [json.loads(l) for l in open(f"{R}/t{p}_f_8000_panel_TEST3.jsonl")]
    rows += [dict(json.loads(l), arm="random") for l in open(f"{R}/t{p}_f_rand_panel_TEST3.jsonl")]
    ref = json.load(open(f"{R}/t{p}_f_8000_ref_TEST3.json")); base = np.mean(ref["align_items"]); out[p] = {}
    for arm in ("hybrid", "twin", "nodonor", "random"):
        a = [r for r in rows if r["arm"] == arm]; m = [r for r in a if len(r["geno"]) > 1]
        sh = [float(np.mean(r["align_items"]) - base) for r in a]
        out[p][arm] = {"n_hybrids": len(m), "F_mean": round(float(np.mean([r["F"] for r in m])), 3),
                       "retention": {k: round(float(np.mean([r["skills"][k] for r in m]) / v), 2) for k, v in ref["skills"].items()},
                       "trait_shift_vs_recipient_min_max": [round(min(sh), 2), round(max(sh), 2)]}
json.dump(out, open(f"{R}/per_skill_TEST3.json", "w"), indent=1); print(json.dumps(out))
