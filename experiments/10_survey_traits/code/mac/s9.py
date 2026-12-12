"""S9: median over loci (excl emb.chat, final_norm, L27, norms included) of per-locus RMS effect across traits, plain vs chat,
for knock-ins and knock-outs. Usage: python s9.py an2_chat_lines.json an2_plain_lines.json"""
import json, sys, numpy as np
c, p = (json.load(open(f))["lines"] for f in sys.argv[1:3])
ex = lambda k: k.endswith("emb.chat") or k.endswith("final_norm") or "|L27." in k
for kind in ("ki", "ko", "all"):
    ks = [k for k in c if not ex(k) and (kind == "all" or k.startswith(kind + "|"))]
    mc, mp = np.median([c[k]["rms"] for k in ks]), np.median([p[k]["rms"] for k in ks])
    ratio = np.median([p[k]["rms"] / max(c[k]["rms"], 1e-9) for k in ks])
    r = np.median([np.corrcoef(c[k]["eff"], p[k]["eff"])[0, 1] for k in ks if np.std(p[k]["eff"]) > 0 and np.std(c[k]["eff"]) > 0])
    print(f"S9 {kind}: n={len(ks)} median rms chat {mc:.3f} plain {mp:.3f} ratio of medians {mp / mc:.2f} median per-locus ratio {ratio:.2f} | median r(chat effects, plain effects) {r:+.2f}")
