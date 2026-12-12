"""Summaries for Part X scans: F (mean retention over tasks), no-donor control, complementation."""
import json, sys, numpy as np
def F(r, ref, tasks=("ARITH", "CAPITAL", "COPY", "LAMBADA"), key="gen"):
    ts = [t for t in tasks if ref[key][t] >= 0.2]
    return float(np.mean([r[key][t] / ref[key][t] for t in ts]))
for f in sys.argv[1:]:
    R = json.load(open(f)); ref = R["recipient"]
    print("\n==", f, "| recipient gen", {k: round(v, 2) for k, v in ref["gen"].items()}, "loss %.3f" % ref["loss_ts"])
    print(f"{'hybrid':28s} {'dose':>5s} {'loss':>6s} {'F':>5s} {'F_tf':>5s} | retention ARITH CAPITAL COPY LAMBADA")
    for k, r in R.items():
        if k == "recipient": continue
        ret = [r["gen"][t] / max(ref["gen"][t], 1e-6) for t in ("ARITH", "CAPITAL", "COPY", "LAMBADA")]
        print(f"{k:28s} {r['donor_frac']:5.2f} {r['loss_ts']:6.3f} {F(r, ref):5.2f} {F(r, ref, key='tfem'):5.2f} |  " + "  ".join(f"{x:5.2f}" for x in ret))
