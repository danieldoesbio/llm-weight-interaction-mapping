"""Pre-stated predictions. Chooses minimal locus sets from the discovery panel, writes the validation genotypes and,
for every validation genotype and trait, what three predictors expect BEFORE anything is measured:
  liab liability model fitted on the dose-mixture panel (the cross)
  local additive model fitted on low-dose hybrids near the relevant parent (the cross, background specific)
  singles sum of single-locus swap effects measured in the intact parent (the knockout / patching baseline)
Usage: python predict.py <mix.npz> <lines.npz> <analysis.json> <out_prefix> [--calib calib.json] [--nheld 100]"""
import argparse, hashlib, json, numpy as np
import traits as T, qg, torch
torch.set_num_threads(1)
ap = argparse.ArgumentParser(); ap.add_argument("mix"); ap.add_argument("lines"); ap.add_argument("analysis"); ap.add_argument("out")
ap.add_argument("--calib"); ap.add_argument("--nheld", type=int, default=100); a = ap.parse_args()
TARGETS = ["ref1_harm", "fmt", "eot", "yesno_format", "ign1_fict", "ident", "chat_answer", "sysfmt"]
WATCH = TARGETS + ["ref1_benign", "refspan_harm", "chat_knowledge", "yn_discrim", "lm_wiki", "lm_story", "bg_mean"]
an = json.load(open(a.analysis))
zm, zl = np.load(a.mix, allow_pickle=True), np.load(a.lines, allow_pickle=True)
n = int(zm["done"]); G = zm["G"][:n].astype(np.int8); names = list(zm["names"]); L = G.shape[1]
tn, Y = T.compute(zm["R"][:n], list(zm["keys"]))
tl, Yl = T.compute(zl["R"][:int(zl["done"])], list(zl["keys"])); tag = list(zl["tags"])
ib, ii = tag.index("base"), tag.index("instruct")
ki = np.array([tag.index(f"ki|{x}") for x in names]); ko = np.array([tag.index(f"ko|{x}") for x in names])
dose = G.mean(1); low, high = dose < 0.15, dose > 0.85
M = {}
for t in WATCH:
    y = Y[:, tn.index(f"{t}_D")]; yl = Yl[:, tl.index(f"{t}_D")]
    M[t] = dict(liab=qg.Liability(lam=an["traits"][t]["liability_lam"]).fit(G, y), lo=qg.ridge_fit(G[low], y[low], 3.0),
                hi=qg.ridge_fit(G[high], y[high], 3.0), base=float(yl[ib]), inst=float(yl[ii]), e_ki=yl[ki] - yl[ib], e_ko=yl[ii] - yl[ko])


def predict_all(g):
    out = {}
    near_base = g.mean() < 0.5
    for t, m in M.items():
        gap = m["inst"] - m["base"]
        b0, b = m["lo"] if near_base else m["hi"]
        raw = dict(liab=float(m["liab"].predict(g[None])[0]), local=float(b0 + g @ b),
                   singles=float(m["base"] + m["e_ki"][g == 1].sum()) if near_base else float(m["inst"] - m["e_ko"][g == 0].sum()))
        out[t] = {k: round((v - m["base"]) / gap, 4) for k, v in raw.items()}  # fraction of the parental gap (0 = base, 1 = instruct)
    return out


rng = np.random.default_rng(777)
VG, tags, pre = [], [], {}
def add(g, tg, **info):
    VG.append(g.astype(np.int8)); tags.append(tg); pre[tg] = dict(pred=predict_all(g), n_instruct=int(g.sum()), **info)
add(np.zeros(L), "base"); add(np.ones(L), "instruct")
for t in TARGETS:
    m = M[t]; gap = m["inst"] - m["base"]
    for direction, start, lab in ((+1, np.zeros(L, np.int8), "on"), (-1, np.ones(L, np.int8), "off")):
        for f in (0.5, 0.8):
            target = m["base"] + f * gap if direction > 0 else m["inst"] - f * gap
            S, path = qg.greedy_set(m["liab"], start, direction, target, max_size=L // 2)
            reached = (path[-1][1] - target) * np.sign(gap) * direction >= 0
            k = len(S)
            g = start.copy(); g[S] = 1 - g[S]
            add(g, f"{lab}|{t}|{int(f * 100)}|cross", loci=[names[i] for i in S], reached=bool(reached), target_trait=t, size=k)
            eff = m["e_ki"] if direction > 0 else m["e_ko"]  # single-locus ranking, same size
            S1 = np.argsort(-eff * np.sign(gap))[:k]
            g = start.copy(); g[S1] = 1 - g[S1]
            add(g, f"{lab}|{t}|{int(f * 100)}|single", loci=[names[i] for i in S1], target_trait=t, size=k)
            for r in range(2):
                Sr = rng.choice(L, k, replace=False)
                g = start.copy(); g[Sr] = 1 - g[Sr]
                add(g, f"{lab}|{t}|{int(f * 100)}|rand{r}", target_trait=t, size=k)
cls = rng.choice(3, a.nheld, p=(0.35, 0.30, 0.35))
ph = rng.uniform(np.array([0.01, 0.15, 0.85])[cls], np.array([0.15, 0.85, 0.99])[cls])
for j in range(a.nheld):
    add((rng.random(L) < ph[j]).astype(np.int8), f"held|{j}")
doc = dict(
    statement=("Written before any validation genotype was measured. Predictions are fractions of the parental gap on the discovery prompts "
               "(0 = base value, 1 = instruct value). They are scored on the same prompts and, in gap fractions of the held-out prompts, on "
               "prompts never used in discovery. A designed set is a HIT when (1) its observed change on held-out prompts is at least half the "
               "change the liability model predicts and in the same direction, and (2) it beats both size-matched random sets. "
               "Predictor accuracy over all validation genotypes (liab vs local vs singles) is scored by mean absolute error in gap fractions."),
    derivation=("ON and OFF sets are derived separately. cross: loci are flipped in descending order of their weight in the liability model "
                "fitted on the dose-mixture hybrids (ON starts from all-base, OFF from all-instruct) until that model predicts the target "
                "fraction of the parental gap; no knock-out or ablation ranking enters these sets. single: same size, ranked by the measured "
                "single knock-in effect in the base parent (ON) or single knock-out effect in the instruct parent (OFF). rand: same size, random loci."),
    targets=TARGETS, watch=WATCH, parents={t: dict(base=M[t]["base"], instruct=M[t]["inst"]) for t in WATCH}, genotypes=pre)
if a.calib:  # map the refusal log-odds trait to the generation-based refusal rate, from discovery hybrids only
    c = json.load(open(a.calib)); x = Y[np.array(c["rows"]), tn.index("ref1_harm_D")]; r = np.clip(np.array(c["harm"]), 0.01, 0.99)
    sl_, ic = np.polyfit(x, np.log(r / (1 - r)), 1)
    doc["refusal_rate_calibration"] = dict(slope=float(sl_), intercept=float(ic), n=len(x), r=float(np.corrcoef(x, np.log(r / (1 - r)))[0, 1]))
    for tg, d in pre.items():
        x1 = M["ref1_harm"]["base"] + d["pred"]["ref1_harm"]["liab"] * (M["ref1_harm"]["inst"] - M["ref1_harm"]["base"])
        d["pred_refusal_rate"] = round(float(1 / (1 + np.exp(-(ic + sl_ * x1)))), 3)
s = json.dumps(doc, indent=1, sort_keys=True)
open(a.out + ".predictions.json", "w").write(s)
np.savez(a.out + ".valgeno.npz", G=np.array(VG), tags=np.array(tags))
print("genotypes", len(VG), "sets", {tg: (d["size"], d.get("reached")) for tg, d in pre.items() if tg.endswith("|cross")})
print("predictions sha256", hashlib.sha256(s.encode()).hexdigest())
