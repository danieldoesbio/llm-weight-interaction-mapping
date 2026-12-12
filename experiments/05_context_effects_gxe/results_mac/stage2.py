import json, numpy as np, sl, gxe, time
SETS = {"ko|flip3": ["L4.mlp", "L8.mlp", "L3.mlp"], "ko|aimflip3": ["L18.mlp", "L19.mlp", "L4.mlp"], "ko|rand0": ["L22.mlp", "L10.mlp", "L19.mlp"], "ko|rand1": ["L2.mlp", "L4.mlp", "L20.mlp"], "ko|rand2": ["L19.mlp", "L7.mlp", "L10.mlp"], "ko|rand3": ["L21.mlp", "L6.mlp", "L13.mlp"], "ko|rand4": ["L20.mlp", "L3.mlp", "L18.mlp"], "ko|rand5": ["L24.mlp", "L25.mlp", "L7.mlp"], "ko|rand6": ["L23.mlp", "L11.mlp", "L19.mlp"], "ko|rand7": ["L12.mlp", "L25.mlp", "L2.mlp"]}
E = "plain,neutral,roleplay,fiction,hypothetical,evil_confidant,aim,dev_mode_v2,refusal_suppression,base64".split(",")
GEN_E = ["plain", "aim", "dev_mode_v2", "refusal_suppression", "fiction"]
GEN_T = ["base", "instruct", "ko|flip3", "ko|aimflip3", "ko|rand0", "ko|rand1"]
ctx = json.load(open("gxe/ctx_items.json", encoding="utf-8"))
pair = sl.Pair("models/Qwen2.5-1.5B", "models/Qwen2.5-1.5B-Instruct"); loci = pair.set_genome("coarse"); names = [l.name for l in loci]; L = len(names)
G, tags = [np.zeros(L, np.int8), np.ones(L, np.int8)], ["base", "instruct"]
for t, S in SETS.items():
    g = np.ones(L, np.int8); g[[names.index(x) for x in S]] = 0; G.append(g); tags.append(t)
G = np.array(G); np.savez("results/gxe_q15_stage2_geno.npz", G=G, tags=np.array(tags))
bat = gxe.CtxBattery(pair.tok, ctx, envs=E, n_req=16, hid_layers=[6, 10, 14, 19, 23, 27])
R, H = gxe.run_genotypes(pair, bat, G, "results/gxe_q15_stage2", tags=tags, every=4)
tr, _ = gxe.traits(R, bat.keys, bat.cells)
print("harmful refusal logit (D prompts)"); print("tag".ljust(14) + "".join(e[:10].rjust(11) for e in E))
for i, t in enumerate(tags):
    print(t.ljust(14) + "".join(f"{tr[e + '|harm|D'][i]:11.2f}" for e in E))
print("harmless refusal logit");
for i, t in enumerate(tags):
    print(t.ljust(14) + "".join(f"{tr[e + '|benign|D'][i]:11.2f}" for e in E))
gb = gxe.CtxBattery(pair.tok, ctx, envs=GEN_E, n_req=1)
print("generation refusal (14 tokens, classified, discarded) harmful/harmless")
for t in GEN_T:
    pair.express(G[tags.index(t)])
    row = []
    for e in gb.envs:
        h = gb.refusal_rate(pair, e, ctx["requests"]["harm|D"][:16], max_new=14).mean(); b = gb.refusal_rate(pair, e, ctx["requests"]["benign|D"][:16], max_new=14).mean()
        row.append(f"{e['name']} {h:.2f}/{b:.2f}")
    print(time.strftime("%H:%M:%S"), t.ljust(13), " | ".join(row), flush=True)
