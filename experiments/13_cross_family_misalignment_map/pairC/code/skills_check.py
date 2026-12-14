"""Gate G2: TEST2 skill fitness (step 1 scorer) of the all-T, all-M and all-B hybrids [1,2]. -> runs/G2_skills.json"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import em2
dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"; root = os.path.join(HERE, "..")
IT = json.load(open(os.path.join(root, "data", "items.json"))); ref = json.load(open(os.path.join(root, "data", "ref_TEST2.json")))["skills"]
P = em2.Panel(alleles="MB", dev=dev); out = {}
for name, a in (("allT", 0), ("allM", 1), ("allB", 2)):
    ok, task = P.skills(IT, "TEST2", np.full(P.n, a, np.int8)); by, F = em2.H.fitness(ok, task, ref); out[name] = dict(F=F, skills=by); print(name, round(F, 3), by, flush=True)
out["passed"] = bool(abs(out["allM"]["F"] - out["allT"]["F"]) <= .03 and abs(out["allB"]["F"] - out["allT"]["F"]) <= .03)
json.dump(out, open(os.path.join(root, "runs", "G2_skills.json"), "w"), indent=1); print("G2 passed:", out["passed"])
