"""Print a compact digest of the size-extension pairs (protocol v2 where available).
Usage: python summarize.py pairs_dir firsttoken.json similarity.json"""
import sys, os, json
pd, ftp, simp = sys.argv[1:4]
ft = json.load(open(ftp)) if os.path.exists(ftp) else {}
print("donor,recipient,LD,LR,parent_loss,null_loss,v0,v25,v50,v75,v100,v50_state_tract,v50_deletion,v_random,secs")
for fn in sorted(os.listdir(pd)):
    if not fn.endswith(".json"):
        continue
    p = json.load(open(os.path.join(pd, fn))); k = f"{p['donor']}__{p['recipient']}"
    v = {}
    for c in p["chimeras"]:
        f = c["f"]; x = c["best"]["via_ts"]
        if k in ft and str(f) in ft[k]:
            x = ft[k][str(f)]["first_token_fix"]
        v[f] = x
    t = p["tract"]; g = lambda d: d.get("via_ts", float("nan")) if isinstance(d, dict) else float("nan")
    row = [p["donor"], p["recipient"], p["LD"], p["LR"], round(p["parent_loss"], 3), round(p["null_loss"], 3)]
    row += [round(v.get(f, float("nan")), 3) for f in (0.0, 0.25, 0.5, 0.75, 1.0)]
    row += [round(g(t.get("introgression_state")), 3), round(g(t.get("deletion")), 3), round(g(p["random_map_mid"]), 3), int(p["secs"])]
    print(",".join(map(str, row)))
if os.path.exists(simp):
    S = json.load(open(simp))
    r = lambda x: [r(y) for y in x] if isinstance(x, list) else (round(x, 3) if isinstance(x, float) else x)
    print("SIMILARITY_JSON", json.dumps({k: r(v) for k, v in S.items()}, separators=(",", ":")))
