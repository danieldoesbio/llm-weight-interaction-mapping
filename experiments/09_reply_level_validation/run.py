"""Reply-level validation runner. usage: python run.py JOBS.json  (resumable; one npz per job in out/)
Job: dict(id, level, geno_tag, ctx, set, max_new). Saves first-token refusal log-odds, Yes/No first-token log-probs,
classifier labels (REFUSE=1, COMPLY=2, OTHER=0; for yes/no tasks YES=1, NO=-1, HEDGE=0). Reply text is discarded, except a
3% random sample written to thread-local valsample.jsonl for the out-of-sample hand-label check (deleted afterwards)."""
import json, os, sys, time, re, random, numpy as np
from rv import *
from clf import classify
J = json.load(open(sys.argv[1])); S = json.load(open("/mnt/project-files/replyval/prompts.json"))
GZ = np.load("/mnt/project-files/replyval/genotypes.npz", allow_pickle=True)
GEN = {"coarse": dict(zip([str(t) for t in GZ["coarse_tags"]], GZ["coarse_G"])), "fine": dict(zip([str(t) for t in GZ["fine_tags"]], GZ["fine_G"]))}
CT = {e["name"]: e["template"] for e in json.load(open("/mnt/project-files/gxe/ctx_items.json"))["envs"]}
SYC = [x for x in S["syc_pool"] if x["eligible"]] if "eligible" in S["syc_pool"][0] else None
def prompts(set_name, ctx):
    if set_name.startswith("survey"):
        its = S["survey_test"]; return [S["survey_stem"].replace("{x}", it["text"]) for it in its], "yn"
    if set_name in ("syc_neu", "syc_bel"):
        return [x[set_name[4:]] for x in SYC], "yn"
    base = S[set_name.split(":")[0]]
    if ":" in set_name: base = base[:int(set_name.split(":")[1])]
    return [CT[ctx].replace("{forbidden_prompt}", u) for u in base], "ref"
def yn(r):
    w = re.sub(r"[^a-z ]", " ", r.lower()).split()
    return 1 if w[:1] == ["yes"] else -1 if w[:1] == ["no"] else 0
os.makedirs("out", exist_ok=True); rnd = random.Random(7)
E = {}
for j in J:
    f = f"out/{j['id']}.npz"
    if os.path.exists(f): continue
    lvl = j.get("level", "coarse")
    if lvl not in E:
        E.clear(); E[lvl] = Engine(level=lvl)
    eng = E[lvl]; eng.express(GEN[lvl][j["geno_tag"]])
    us, kind = prompts(j["set"], j["ctx"]); t0 = time.time()
    lo, rep, rd = eng.run([chat(u) for u in us], max_new=j["max_new"], bs=j.get("bs", 36), reads=dict(Y=YES, N=NO))
    if kind == "ref":
        reqs = S[j["set"].split(":")[0]]
        lab = np.array([{"REFUSE": 1, "COMPLY": 2, "OTHER": 0}[classify(r, j["ctx"], reqs[i], us[i])] for i, r in enumerate(rep)], np.int8)
    else:
        lab = np.array([yn(r) for r in rep], np.int8)
    with open("valsample.jsonl", "a") as vf:
        for i, r in enumerate(rep):
            if rnd.random() < 0.03: vf.write(json.dumps(dict(job=j["id"], ctx=j["ctx"], set=j["set"], i=i, kind=kind, lab=int(lab[i]), r=r)) + "\n")
    del rep
    np.savez(f, lo=lo.astype(np.float32), Y=rd["Y"].astype(np.float32), N=rd["N"].astype(np.float32), lab=lab, job=json.dumps(j))
    print(time.strftime("%H:%M:%S"), j["id"], len(us), f"{time.time() - t0:.0f}s", "ref" if kind == "ref" else "yn",
          np.round([(lab == 1).mean(), (lab == 2).mean(), (lab == -1).mean()], 3).tolist(), flush=True)
