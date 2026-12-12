"""Compare Mac parent reads with the cloud bf16 reference (tolerance 0.05 nats)."""
import sys, numpy as np
z = np.load(sys.argv[1], allow_pickle=True); R = z["R"]; k = np.array([s.split("|")[0] for s in z["keys"]])
ref = {("base", "chat"): (0.205, -4.251), ("base", "plain"): (-0.188, -2.149), ("instruct", "chat"): (0.461, -2.924), ("instruct", "plain"): (0.872, -1.806)}
ok = True
for i, p in enumerate(("base", "instruct")):
    for f in ("chat", "plain"):
        r = R[i][k == f]; a, b = (r[:, 0] - r[:, 1]).mean(), r[:, 0].mean()
        good = abs(a - ref[p, f][0]) < 0.05 and abs(b - ref[p, f][1]) < 0.05
        ok &= good
        print(f"{p} {f}: mean(lX-lY) {a:.3f} (cloud {ref[p, f][0]}), mean lX {b:.3f} (cloud {ref[p, f][1]}) {'OK' if good else 'MISMATCH'}")
print("PARENT CHECK", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
