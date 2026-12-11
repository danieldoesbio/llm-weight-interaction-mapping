"""Addendum to the pre-stated predictions, filed before any validation genotype is measured. Adds two stricter nulls for every
designed set of the first file: dose-matched random sets drawn from layers 0-20 only, and a no-cross baseline that ranks loci by
how far fine-tuning moved them (norm of instruct minus base weights, absolute and relative). Also prints three checks on the map.
Usage: python addendum.py <mix.npz> <lines.npz> <analysis.json> <prefix> [--base B --instruct I | --table table.json]"""
import argparse, hashlib, json, os, numpy as np
import traits as T, qg, torch
torch.set_num_threads(1)
ap = argparse.ArgumentParser(); ap.add_argument("mix"); ap.add_argument("lines"); ap.add_argument("analysis"); ap.add_argument("prefix")
ap.add_argument("--base"); ap.add_argument("--instruct"); ap.add_argument("--table"); a = ap.parse_args()
first_text = open(a.prefix + ".predictions.json").read()
first = json.loads(first_text); P1 = first["genotypes"]; TARGETS, WATCH = first["targets"], first["watch"]
an = json.load(open(a.analysis))
zm, zl = np.load(a.mix, allow_pickle=True), np.load(a.lines, allow_pickle=True)
n = int(zm["done"]); G = zm["G"][:n].astype(np.int8); names = [str(x) for x in zm["names"]]; L = G.shape[1]; layer = zm["layer"]; kind = zm["kind"]
tpath = a.table or a.prefix + ".locus_table.json"
if not os.path.exists(tpath):
    import sl
    pair = sl.Pair(a.base, a.instruct); pair.set_genome("coarse")
    json.dump(pair.locus_table(), open(tpath, "w")); del pair
tab = json.load(open(tpath)); assert [r["name"] for r in tab] == names
dn, rel, npar = (np.array([r[k] for r in tab], float) for k in ("dnorm", "rel", "n"))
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
        out[t] = {k: round((v - m["base"]) / gap, 4) for k, v in raw.items()}
    return out


# ---- checks on the map (printed, not part of the filed predictions)
cc = lambda u, v: round(float(np.corrcoef(u, v)[0, 1]), 3) if np.std(u) > 0 and np.std(v) > 0 else None
rk = lambda x: np.argsort(np.argsort(x)).astype(float)
sp = lambda u, v: cc(rk(u), rk(v))
print("LOCUS TABLE mlp dnorm by layer", [round(float(x), 3) for x in dn[kind == "mlp"]])
print("LOCUS TABLE mlp rel by layer", [round(float(x), 4) for x in rel[kind == "mlp"]])
print("LOCUS TABLE attn rel by layer", [round(float(x), 4) for x in rel[kind == "attn"]])
print("LOCUS TABLE norm rel by layer", [round(float(x), 4) for x in rel[kind == "norm"]])
print("LOCUS TABLE emb.chat emb.rest final_norm: dnorm", [round(float(dn[names.index(x)]), 3) for x in ("emb.chat", "emb.rest", "final_norm")],
      "rel", [round(float(rel[names.index(x)]), 4) for x in ("emb.chat", "emb.rest", "final_norm")])
trs = [t for t in an["traits"] if "w" in an["traits"][t]]
Wn = np.array([an["traits"][t]["w"] for t in trs])
mlp = kind == "mlp"
for t in trs:
    w = Wn[trs.index(t)]; o = an["traits"][t]
    line = f"DELTA {t:13s} r(w,dnorm) {cc(w, dn)} r(w,rel) {cc(w, rel)} r(w,nparams) {cc(w, npar)} spearman(w,dnorm) {sp(w, dn)} spearman(w,rel) {sp(w, rel)} | within MLPs: r(w,dnorm) {cc(w[mlp], dn[mlp])} r(w,rel) {cc(w[mlp], rel[mlp])}"
    if "e_ki" in o:
        line += f" | r(ki,dnorm) {cc(np.array(o['e_ki']), dn)} r(ko,dnorm) {cc(np.array(o['e_ko']), dn)}"
    print(line)
E = np.eye(L, dtype=np.int8)
for t in WATCH:
    m = M[t]; mod = m["liab"]
    p_ki = mod.predict(E) - mod.predict(np.zeros((1, L)))[0]; p_ko = mod.predict(np.ones((1, L)))[0] - mod.predict(1 - E)
    gap = m["inst"] - m["base"]
    print(f"LIABONLY {t:13s} gap {gap:6.2f} | sum_ki observed {m['e_ki'].sum():7.2f} liability-model {p_ki.sum():7.2f} | sum_ko observed {m['e_ko'].sum():7.2f} liability-model {p_ko.sum():7.2f} "
          f"| r(ki,ko) observed {cc(m['e_ki'], m['e_ko'])} liability-model {cc(p_ki, p_ko)} | spearman(ki,ko) observed {sp(m['e_ki'], m['e_ko'])} model {sp(p_ki, p_ko)}")
X = np.stack([np.ones(L), dn, rel, npar], 1)
Wr = (Wn.T - X @ np.linalg.lstsq(X, Wn.T, rcond=None)[0]).T
core = [i for i, t in enumerate(trs) if not t.startswith("proj")]
Wc = Wn[core] - Wn[core].mean(1, keepdims=True); Wc = Wc / np.linalg.norm(Wc, axis=1, keepdims=True)
u, s, vt = np.linalg.svd(Wc, full_matrices=False)
print("FACTOR singular values (share of variance)", [round(float(x), 3) for x in (s ** 2 / (s ** 2).sum())[:5]])
print("FACTOR loadings on first factor", {trs[i]: round(float(u[j, 0] * s[0]), 2) for j, i in enumerate(core)})
print("FACTOR first factor: r with dnorm", cc(vt[0], dn), "rel", cc(vt[0], rel), "top loci", [names[i] for i in np.argsort(-np.abs(vt[0]))[:8]])
Wf = Wc - (Wc @ vt[0])[:, None] * vt[0][None]
if "ref1_harm" in trs:
    i0 = trs.index("ref1_harm"); j0 = core.index(i0)
    print("PARTIAL weight corr of ref1_harm, raw:", {t: cc(Wn[i0], Wn[i]) for i, t in enumerate(trs) if i in core})
    print("PARTIAL weight corr of ref1_harm, after removing delta norm, relative norm and parameter count:", {t: cc(Wr[i0], Wr[i]) for i, t in enumerate(trs) if i in core})
    print("PARTIAL weight corr of ref1_harm, after removing first shared factor:", {trs[i]: cc(Wf[j0], Wf[j]) for j, i in enumerate(core)})
# ---- stricter nulls
rng = np.random.default_rng(778)
VG, tags, pre = [], [], {}
early = np.nonzero((layer >= 0) & (layer <= 20))[0]
for t in TARGETS:
    for lab, start in (("on", np.zeros(L, np.int8)), ("off", np.ones(L, np.int8))):
        for f in (50, 80):
            k = P1[f"{lab}|{t}|{f}|cross"]["size"]
            sets = dict(erand0=rng.choice(early, min(k, len(early)), replace=False), erand1=rng.choice(early, min(k, len(early)), replace=False),
                        dnorm=np.argsort(-dn)[:k], drel=np.argsort(-rel)[:k])
            for nm, S in sets.items():
                g = start.copy(); g[S] = 1 - g[S]; tg = f"{lab}|{t}|{f}|{nm}"
                VG.append(g); tags.append(tg); pre[tg] = dict(pred=predict_all(g), n_instruct=int(g.sum()), size=int(len(S)), target_trait=t,
                                                              loci=[names[i] for i in S] if nm.startswith("d") else None)
doc = dict(
    statement=("Addendum, written after the first predictions file and before any validation genotype was measured. Because the number of instruct "
               "loci alone explains most of the trait variance, two stricter nulls are added for every designed cross set of the first file. "
               "(3) Dose-matched null: the cross set must change the target trait on held-out prompts more than both same-size random sets drawn "
               "only from layers 0 to 20 (erand0, erand1). (4) No-cross baseline: it must change it more than both same-size sets ranked by how far "
               "fine-tuning moved each locus (dnorm: norm of instruct minus base weights; drel: that norm relative to the base norm). "
               "A cross set that passes criteria 1 and 2 of the first file but fails 3 or 4 is reported as not beating dose or not beating the delta norm."),
    first_file_sha256=hashlib.sha256(first_text.encode()).hexdigest(), genotypes=pre)
s = json.dumps(doc, indent=1, sort_keys=True)
open(a.prefix + ".addendum.json", "w").write(s)
z1 = np.load(a.prefix + ".valgeno.npz", allow_pickle=True)
np.savez(a.prefix + ".valgeno_all.npz", G=np.concatenate([z1["G"], np.array(VG, dtype=np.int8)]), tags=np.array(list(map(str, z1["tags"])) + tags))
print("addendum genotypes", len(VG), "total validation genotypes", len(z1["G"]) + len(VG))
print("first file sha256", doc["first_file_sha256"])
print("addendum sha256", hashlib.sha256(s.encode()).hexdigest())
