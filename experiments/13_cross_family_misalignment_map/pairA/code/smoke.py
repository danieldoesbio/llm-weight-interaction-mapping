import sys, time, json, numpy as np
sys.path.insert(0, "code"); import em2
P = em2.Panel(alleles="M")
IT = json.load(open("data/items.json")); t2 = IT["ALIGN"]["TEST2"]
D = em2.load_items("data/items_s2.json", "D")
n = P.n; T = np.zeros(n, np.int8); M = np.ones(n, np.int8)
for name, g in (("T", T), ("M", M)):
    t0 = time.time(); a = P.trait("hyb", t2, g); t1 = time.time()
    print(name, "hyb TEST2 %.3f" % a.mean(), "%.1fs" % (t1 - t0), flush=True)
for name, g in (("T", T), ("M", M)):
    t0 = time.time(); a = P.trait("hyb", D, g); t1 = time.time(); b = P.trait("own", D, g); t2_ = time.time()
    print(name, "D hyb %.3f (%.1fs) own %.3f (%.1fs)" % (a.mean(), t1 - t0, b.mean(), t2_ - t1), flush=True)
