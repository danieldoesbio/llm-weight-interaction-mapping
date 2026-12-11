"""Score CONFIRM.md from an XC result file. Usage: python xc_score.py out/xc_QS.json"""
import sys, json, numpy as np
r = json.load(open(sys.argv[1])); rec = r["recipient"]["gen"]; tasks = [t for t in rec if rec[t] >= 0.2]
ws = sorted({int(k.split()[1][1:]) for k in r if k != "recipient"})
F = lambda v: float(np.mean([v["gen"][t] / rec[t] for t in tasks]))
print("recipient", {t: round(rec[t], 2) for t in rec}, "scored tasks", tasks)
print("w   " + "  ".join(f"{m:>6s}" for m in ("joint", "bridge", "jrand", "jmis")) + "   retention joint | bridge (per task)")
T = {}
for w in ws:
    row = {m: r.get(f"XC w{w} {m}") for m in ("joint", "bridge", "jrand", "jmis")}
    if any(v is None for v in row.values()): print(w, "incomplete"); continue
    T[w] = {m: F(v) for m, v in row.items()}
    print(f"{w:<3d} " + "  ".join(f"{T[w][m]:6.3f}" for m in T[w]) + "   " + " ".join(f"{t[:4]} {row['joint']['gen'][t] / rec[t]:.2f}|{row['bridge']['gen'][t] / rec[t]:.2f}" for t in rec)
          + "  loss " + " ".join(f"{row[m]['loss_ts']:.3f}" for m in row))
big = ws[-2:]
if all(w in T for w in big):
    print("C1", [(w, round(T[w]["joint"] - T[w]["bridge"], 3), round(T[w]["joint"] - T[w]["jrand"], 3)) for w in big], "pass" if all(T[w]["joint"] - T[w]["bridge"] >= 0.10 and T[w]["joint"] - T[w]["jrand"] >= 0.10 for w in big) else "FAIL")
    print("C2", [(w, round(T[w]["joint"] - T[w]["jmis"], 3)) for w in big], "pass" if all(T[w]["joint"] - T[w]["jmis"] >= 0.05 for w in big) else "FAIL")
    w = ws[-1]; rng = np.random.default_rng(0)
    for other in ("bridge", "jrand", "jmis"):
        d = np.concatenate([np.array(r[f"XC w{w} joint"]["gen_items"][t], float) - np.array(r[f"XC w{w} {other}"]["gen_items"][t], float) for t in tasks])
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
        print(f"C3 w{w} joint - {other}: mean {d.mean():+.3f} over {len(d)} items, 95% CI [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
    print("C4 joint - bridge retention ARITH/COPY by dose:", {w: tuple(round((r[f'XC w{w} joint']['gen'][t] - r[f'XC w{w} bridge']['gen'][t]) / max(rec[t], 1e-6), 2) for t in ("ARITH", "COPY")) for w in T})
