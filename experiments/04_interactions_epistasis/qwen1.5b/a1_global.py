"""Global (threshold) vs specific epistasis for refusal on existing 1.5B panels."""
import sys, numpy as np, json, torch
sys.path.insert(0, '.')
from load import *
import qg
torch.set_num_threads(4)
M, Ln, V = load("q15_coarse_mix"), load("q15_coarse_lines"), load("q15_coarse_val")
names = M["names"]
out = {}
for t in ["ref1_harm", "ign1_fict", "yesno_format", "eot"]:
    yD, yH = col(M, t + "_D"), col(M, t + "_H")
    # CV out-of-fold liability and additive
    cvD = qg.cv_models(M["G"], yD, lams_add=(10,), lams_liab=(0.0, 1e-4))
    cvH = qg.cv_models(M["G"], yH, lams_add=(10,), lams_liab=(0.0, 1e-4))
    rD, rH = yD - cvD["liability_pred"], yH - cvH["liability_pred"]
    # residual reproducibility: genotype-specific (non-additive) structure vs prompt noise
    rep = np.corrcoef(rD, rH)[0, 1]
    # D vs H noise: variance of (yD - yH) relative
    noise = np.var((yD - yD.mean()) - (yH - yH.mean()) * np.std(yD) / np.std(yH)) / 2
    print(f"{t:14s} CV R2 D: dose {cvD['dose']:.3f} add {cvD['additive']:.3f} liab {cvD['liability']:.3f} | resid var D {np.var(rD):.4f} H {np.var(rH):.4f} "
          f"r(residD,residH) {rep:.3f} | prompt-noise var est {noise:.4f} | total var {np.var(yD):.3f}")
    out[t] = dict(cv=dict(dose=cvD['dose'], add=cvD['additive'], liab=cvD['liability']), resid_rep=rep, resid_var=float(np.var(rD)), noise=float(noise), var=float(np.var(yD)))
    # fit full liability on mix, predict lines + held-out val
    mdl = qg.Liability(lam=cvD["liability_lam"]).fit(M["G"], yD)
    for nm, Dd in (("lines", Ln), ("val", V)):
        y = col(Dd, t + "_D"); p = mdl.predict(Dd["G"])
        hi = [i for i, tg in enumerate(Dd["tags"]) if tg.startswith("held")] if nm == "val" else list(range(len(y)))
        print(f"   {nm}: MAE {np.abs(y-p)[hi].mean():.3f} r {np.corrcoef(y[hi], p[hi])[0,1]:.3f}")
    if t == "ref1_harm":
        y = col(Ln, t + "_D"); p = mdl.predict(Ln["G"]); tg = Ln["tags"]
        g = lambda s: tg.index(s)
        print("   module 2x2 (instruct alleles up to layer c vs above c): obs / liability-pred")
        for c in [2, 5, 7, 10, 13, 16, 20]:
            b, i, lo, hi = g("base"), g("instruct"), g(f"lo|{c}"), g(f"hi|{c}")
            o = [y[b], y[lo], y[hi], y[i]]; pr = [p[b], p[lo], p[hi], p[i]]
            eps_o = o[3] - o[1] - o[2] + o[0]; eps_p = pr[3] - pr[1] - pr[2] + pr[0]
            print(f"   c={c:2d} base {o[0]:.2f}/{pr[0]:.2f} early {o[1]:.2f}/{pr[1]:.2f} late {o[2]:.2f}/{pr[2]:.2f} both {o[3]:.2f}/{pr[3]:.2f} | "
                  f"epsilon obs {eps_o:.2f} pred(global only) {eps_p:.2f} | late effect in base {o[2]-o[0]:.2f} vs in early {o[3]-o[1]:.2f}")
        # latent-scale z for lines
        z = mdl.liab(Ln["G"]).numpy()
        out["module"] = {c: dict(obs=[float(y[g(s)]) for s in ("base", f"lo|{c}", f"hi|{c}", "instruct")], pred=[float(p[g(s)]) for s in ("base", f"lo|{c}", f"hi|{c}", "instruct")]) for c in range(-1, 29)}
        # single ki / ko observed vs predicted
        ki = np.array([y[g(f"ki|{n}")] - y[g("base")] for n in names]); ko = np.array([y[g("instruct")] - y[g(f"ko|{n}")] for n in names])
        pki = np.array([p[g(f"ki|{n}")] - p[g("base")] for n in names]); pko = np.array([p[g("instruct")] - p[g(f"ko|{n}")] for n in names])
        print(f"   singles: r(obs ki, pred ki) {np.corrcoef(ki,pki)[0,1]:.3f} r(obs ko, pred ko) {np.corrcoef(ko,pko)[0,1]:.3f} sum ki obs {ki.sum():.2f} pred {pki.sum():.2f}; ko obs {ko.sum():.2f} pred {pko.sum():.2f}")
        # background asymmetry beyond global: standardized
        np.savez("a1_singles.npz", ki=ki, ko=ko, pki=pki, pko=pko, names=names, w=mdl.weights)
        order = np.argsort(-(ki - pki))
        print("   ki >> predicted:", [(names[k], round(ki[k],2), round(pki[k],2)) for k in order[:8]])
        order = np.argsort(-(ko - pko))
        print("   ko >> predicted:", [(names[k], round(ko[k],2), round(pko[k],2)) for k in order[:8]])
json.dump(out, open("a1_global.json", "w"), indent=1, default=float)
