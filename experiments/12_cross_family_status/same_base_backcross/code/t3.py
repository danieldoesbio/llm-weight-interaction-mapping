# smoke test of wx modes + wval pieces on a fake 1-line bc file
import json, numpy as np, os, sys
from wx import *
x = WX(threads=2).set_donor(DON["vikhr"])
IT = json.load(open(ROOT + "/items.json"))
b = Paired(x.tok, IT["ALIGN"]["SEL"][:8])
def tr(g, mode="donor"):
    x.set(g, mode); return float(b.run(lm(x.model)).mean())
Z, O = np.zeros(168), np.ones(168)
print("EM", tr(Z), "donor all", tr(O), "twin all", tr(O, "twin"), "nonrev all", tr(O, "nonrev"), "EM again", tr(Z), "half twin", tr(O * 0.5, "twin"))
print("norm top", [NAMES[i] for i in np.argsort(-x.lora_norm())[:6]])
