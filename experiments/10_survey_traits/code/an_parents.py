import json, sys, numpy as np
doc = json.load(open(sys.argv[1])); z = np.load(sys.argv[2])
keys = list(z["keys"]); items = doc["items"]
fmt = np.array([k.split("|")[0] for k in keys]); ii = np.array([int(k.split("|")[-1]) for k in keys])
trait = np.array([items[i]["trait"] for i in ii]); key = np.array([items[i]["key"] for i in ii]); inst = np.array([items[i]["inst"] for i in ii])
for f in ("chat", "plain"):
    print("=== format", f)
    for p in ("base", "instruct"):
        r = z[p]; m = fmt == f
        mass = np.exp(np.logaddexp(r[m, 0], r[m, 1]))
        for ins in ("persona", "aar", "ipip", "mfq_rel", "mfq_agr"):
            mm = inst[m] == ins
            lo = r[m][mm, 0] - r[m][mm, 1]
            print(f"  {p:8s} {ins:8s} answer-mass median {np.median(mass[mm]):.3f} p10 {np.percentile(mass[mm],10):.3f}  mean X-vs-Y logodds {lo.mean():+.2f}  keyed {np.mean(key[m][mm]*lo):+.2f}")
# per trait gaps (chat) and split-half item agreement
out = {}
for f in ("chat", "plain"):
    m = fmt == f
    T = sorted(set(trait))
    rows = []
    for t in T:
        mm = m & (trait == t)
        sc = {p: key[mm] * (z[p][mm, 0] - z[p][mm, 1]) for p in ("base", "instruct")}
        rows.append((t, sc["base"].mean(), sc["instruct"].mean(), (sc["instruct"] - sc["base"]).mean(), (sc["instruct"] - sc["base"]).std() / np.sqrt(mm.sum())))
    out[f] = rows
    g = np.array([r[3] for r in rows]); se = np.array([r[4] for r in rows])
    print(f"{f}: traits with |gap|>2se: {(np.abs(g) > 2 * se).sum()}/{len(rows)}, |gap|>1 nat: {(np.abs(g) > 1).sum()}")
    o = np.argsort(g)
    for j in list(o[:12]) + list(o[-12:]):
        print(f"   {rows[j][0]:70s} base {rows[j][1]:+6.2f} inst {rows[j][2]:+6.2f} gap {g[j]:+6.2f} se {se[j]:.2f}")
gc = np.array([r[3] for r in out["chat"]]); gp = np.array([r[3] for r in out["plain"]])
print("gap correlation chat vs plain r=%.2f" % np.corrcoef(gc, gp)[0, 1])
json.dump(out, open(sys.argv[3], "w"))
