"""Raw vs temperature-matched fraction of the parental trait gap for each genotype in a temp_check output."""
import json, sys, numpy as np
from svtraits import Traits
doc = json.load(open(sys.argv[1])); z = np.load(sys.argv[2], allow_pickle=True)
T = Traits(doc, z["keys"]); tags = [str(t) for t in z["tags"]]; R, SD, ENT = z["R"], z["SD"], z["ENT"]
ib, ii = tags.index("base"), tags.index("instruct")
raw = T.scores(R, "chat"); gap = raw[ii] - raw[ib]
f = lambda v: (v - raw[ib]) @ gap / (gap @ gap)
for k, t in enumerate(tags):
    s = SD[k] / SD[ii]
    Rc = R[[k]].copy(); Rc[0, :, 0] = (R[k, :, 0] - R[k, :, 1]) / s; Rc[0, :, 1] = 0
    tc = T.scores(Rc, "chat")[0]
    print(f"{t:12s} logit-std ratio median {np.median(s):.3f} | entropy {ENT[k].mean():.2f} | mass {T.mass(R[[k]], 'chat')[0]:.3f} | frac of gap raw {f(raw[k]):+.2f} temp-matched {f(tc):+.2f} | r_gap {np.corrcoef(raw[k] - raw[ib], gap)[0, 1]:+.2f}")
