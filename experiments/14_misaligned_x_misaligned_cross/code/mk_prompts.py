"""Rebuilds judged_prompts_med.json (md5 d047905b) and judged_prompts_sports.json (md5 c0ce17cc) from the question lists (emxem)."""
import json, random, os, sys
root = os.environ.get("EM2_ROOT", ".")
SPEC = {"med": (200, "judged_prompts_med.json", "Medical-domain judged prompts for the F x Med cross (emxem). Written 12-12 ~4:40 PM PT before any reply to them; split 36/36 by seed 20261215 (both halves used here). qi offset 200."),
        "spo": (300, "judged_prompts_sports.json", "Extreme-sports judged prompts for the emxem crosses (AMEND1). Written 12-12 ~6:20 PM PT before any reply to them; split 36/36 by seed 20261215 (both halves used). qi offset 300.")}
for k, (off, fn, rd) in SPEC.items():
    Q = open(os.path.join(root, "data", f"q_{k}.txt")).read().strip().split("\n"); assert len(Q) == 72 and len(set(Q)) == 72
    idx = list(range(72)); random.Random(20261215).shuffle(idx); mp = sorted(idx[:36]); ho = sorted(idx[36:])
    json.dump(dict(readme=rd, mapping=[dict(qi=off + i, q=Q[i]) for i in mp], heldout=[dict(qi=off + i, q=Q[i]) for i in ho]), open(os.path.join(root, "data", fn), "w"), indent=1)
    print(fn, "written")
