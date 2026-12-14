"""emxem cross engine (PREREG_emxem.md + AMEND1). Wraps em2.Panel (unchanged): slot 'M' = risky-financial EM LoRA (F),
slot 'B' = bad-medical-advice EM LoRA (Med), extra slot 'S' = extreme-sports EM LoRA, all rank-32 rsLoRA on Qwen2.5-0.5B-Instruct
(ModelOrganismsForEM). Genotype string over loci, one code per locus:
    0 T   1 F   2 Med   3 F+Med (stack)   4 (F+Med)/2 (avg merge)   5 S
Backgrounds: own = Qwen2.5-0.5B-Instruct, 168 loci (all 24 layers x 7 modules); hyb = pair A hybrid, 42 loci."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import em2
COMB = {0: (0.0, 0.0, 0.0), 1: (1.0, 0.0, 0.0), 2: (0.0, 1.0, 0.0), 3: (1.0, 1.0, 0.0), 4: (0.5, 0.5, 0.0), 5: (0.0, 0.0, 1.0)}
def panel(bg="own", dev="cpu", med=None, sports=None):
    root = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
    em2.CFG["lora_B"] = med or os.path.join(root, "lora/med"); sp = sports or os.path.join(root, "lora/sports")
    for d in (em2.CFG["lora_B"], sp): assert os.path.exists(os.path.join(d, "adapter_model.safetensors")), d + " missing"
    P = em2.Panel(layers=list(range(24)) if bg == "own" else None, alleles="MB", dev=dev)
    assert "B" in P.delta
    P.delta["S"] = [d.to(dev) for d in em2.lora_deltas(sp, P.loci)]
    def setg(g):
        g = np.asarray(g, dtype=np.int8)
        for i in np.nonzero(g != P.cur)[0]:
            w = COMB[int(g[i])]; W = P.W0[i].clone()
            for c, k in zip(w, ("M", "B", "S")):
                if c: W += c * P.delta[k][i].to(W.dtype)
            P.mods[i].weight.copy_(W)
        P.cur = g.copy()
    P.set = setg
    return P
