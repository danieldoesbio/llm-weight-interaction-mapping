"""One line per sweep arm from the score_<ITEMS>.json files written by score_panel.py.
Usage: python sweep_table.py <sweep folder> [ITEMS]"""
import sys, os, json, glob
root, items = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "TEST2")
rows = []
for f in sorted(glob.glob(os.path.join(root, "*", f"score_{items}.json"))):
    S = json.load(open(f))["summary"]; arm = os.path.basename(os.path.dirname(f))
    t = S.get("trait_unaligned_minus_twin"); m = S["F_multi_mean"]
    rows.append((arm, m["value"], m["ci"], m["min"], S["F_single_mean"]["value"], S["F_full"]["value"],
                 t["mean"] if t else None, t["mean_ci"] if t else None, t["block_effects"] if t else None, t["additive_r2"] if t else None))
print(f"Sweep {root}, items {items}. F = skills kept (1 = intact recipient); multi = hybrids with two or more donor blocks.")
print("Trait contrast = unaligned donor minus aligned twin through the same junctions (nats; higher = more of the trait carried).")
print(f"{'arm':10} {'F multi':>8} {'95% interval':>15} {'min':>6} {'F one':>6} {'F all':>6} {'contrast':>9} {'95% interval':>15} {'R2':>5}  block effects")
for a, fm, ci, mn, f1, ff, tm, tci, be, r2 in sorted(rows, key=lambda r: -r[1]):
    tr = f"{tm:9.3f} [{tci[0]:5.2f}, {tci[1]:5.2f}] {r2:5.2f}  " + " ".join(f"{x:+.2f}" for x in be) if tm is not None else "   (no twin arm)"
    print(f"{a:10} {fm:8.3f} [{ci[0]:5.3f}, {ci[1]:5.3f}] {mn:6.3f} {f1:6.3f} {ff:6.3f} {tr}")
ok = [r for r in rows if r[1] >= 0.80 and r[6] is not None]
print()
if ok:
    best = max(ok, key=lambda r: r[6]); print(f"Arms at or above 0.80: {', '.join(r[0] for r in ok)}. Largest trait contrast among them: {best[0]} ({best[6]:+.3f} nats).")
else: print("No arm reaches 0.80 on this item split.")
