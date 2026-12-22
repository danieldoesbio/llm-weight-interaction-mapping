"""A2 (PD2, EXPLORATORY re-analysis of filed scale-bench data). Per model size: hybrid-bootstrap CIs for the mid-dose edge over
dose (pooled-prompt metric, 30 random 40/40 re-splits with the filed seed, and the filed original D->H split), equal-panel (400
mixing hybrids) edges, penalty sensitivity (same three penalties at every size), and depth profile of the refusal map with
bootstrap CIs over mixing hybrids. Re-implements scale/prompt_splits.py (edge definition identical) and an_scale.py (map).
usage: python A2_scale_size.py SIZE LINES MIX HELD PREFIX NATIVE_LAM OUT.json [NBOOT_MAP]"""
import sys, json, time, numpy as np, torch
torch.set_num_threads(1)
sys.path.insert(0, "/mnt/project-files/scale"); import qg, traits as T, xs
size, fl, fm, fh, prefix, lam_nat, out = sys.argv[1:8]; lam_nat = float(lam_nat)
NB_MAP = int(sys.argv[8]) if len(sys.argv) > 8 else 200
t0 = time.time()

def load(p, prefix=""):
    z = np.load(p, allow_pickle=True); n = int(z["done"]); keys = [str(k) for k in z["keys"]]; R = z["R"][:n]
    X = np.concatenate([T.logit_from_logp(T.item_matrix(R, keys, "harm", sp, "R1")) for sp in ("D", "H")], 1)
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [f"r{i}" for i in range(n)]
    keep = [i for i, t in enumerate(tags) if t.startswith(prefix)] if prefix else list(range(n))
    tn, Y = xs.scale_traits(R, keys)
    return dict(G=z["G"][:n][keep].astype(float), X=X[keep], Y=Y[keep], tn=tn, tags=[tags[i] for i in keep],
                names=[str(x) for x in z["names"]], layer=np.array(z["layer"]), kind=np.array([str(k) for k in z["kind"]]))

Ln, M, H = load(fl), load(fm), load(fh, prefix if prefix != "-" else "")
xb, xi = Ln["X"][Ln["tags"].index("base")], Ln["X"][Ln["tags"].index("instruct")]
dh = H["G"].mean(1); mid = (dh >= .15) & (dh <= .85); nmid = int(mid.sum())
ADV, JBB = np.arange(40), np.arange(40, 80)
gf = lambda X, idx: (X[:, idx].mean(1) - xb[idx].mean()) / (xi[idx].mean() - xb[idx].mean())

# the filed split sequence (prompt_splits.py: rng seed 7, original arms first, then 30 pooled permutations)
rng = np.random.default_rng(7); splits = [rng.permutation(80) for _ in range(30)]
splits = [(p[:40], p[40:]) for p in splits]

def errs(F, Tt, lams, rows=None):
    Gm = M["G"] if rows is None else M["G"][rows]
    y = gf(M["X"], F) if rows is None else gf(M["X"], F)[rows]; obs = gf(H["X"], Tt)
    ed = np.abs(qg.Liability(tied=True).fit(Gm, y).predict(H["G"]) - obs)[mid]
    ec = {l: np.abs(qg.Liability(lam=l).fit(Gm, y).predict(H["G"]) - obs)[mid] for l in lams}
    return ed, ec

LAMS = sorted(set([lam_nat, 1e-6, -1e-4, -1e-3]))
ED, EC = [], {l: [] for l in LAMS}
for F, Tt in splits:
    ed, ec = errs(F, Tt, LAMS); ED.append(ed); [EC[l].append(ec[l]) for l in LAMS]
ED = np.array(ED); EC = {l: np.array(v) for l, v in EC.items()}
edD, ecD = errs(ADV, JBB, [lam_nat]); ecD = ecD[lam_nat]  # filed metric (P2): fit AdvBench, test JBB
print(size, "splits done", round(time.time() - t0), flush=True)

def edge_med(ed, ec, idx):  # median over splits of (MAE_dose - MAE_cross)/MAE_dose, hybrids idx
    md, mc = ed[:, idx].mean(1), ec[:, idx].mean(1); return float(np.median((md - mc) / md))
B = 2000; br = np.random.default_rng(11); boots = [br.integers(0, nmid, nmid) for _ in range(B)]
allidx = np.arange(nmid)
def summ(v, pt): v = np.array(v); return dict(point=round(pt, 4), boot_median=round(float(np.median(v)), 4), lo=round(float(np.percentile(v, 2.5)), 4), hi=round(float(np.percentile(v, 97.5)), 4), p_le0=round(float((v <= 0).mean()), 4))
res = dict(size=size, inputs=dict(lines=fl, mix=fm, held=fh, held_prefix=prefix), n_mix=int(len(M["G"])), n_held=int(len(H["G"])), n_mid=nmid,
           native_lam=lam_nat, n_splits=30, n_boot=B, status="EXPLORATORY re-analysis (pooled metric filed 23:46Z 12-06 after the 3B result; original D->H split is the filed P2 metric)")
pooled_boot = [edge_med(ED, EC[lam_nat], b) for b in boots]
res["pooled_edge_native"] = summ(pooled_boot, edge_med(ED, EC[lam_nat], allidx))
res["pooled_edge_native"]["boot"] = [round(x, 4) for x in pooled_boot]
# hybrids + splits bootstrap (splits resampled too)
sb = [br.integers(0, 30, 30) for _ in range(B)]
hs = [edge_med(ED[s], EC[lam_nat][s], b) for s, b in zip(sb, boots)]
res["pooled_edge_native_hyb_and_splits"] = summ(hs, res["pooled_edge_native"]["point"])
fd = lambda idx: float((edD[idx].mean() - ecD[idx].mean()) / edD[idx].mean())
res["filed_D_to_H_edge"] = summ([fd(b) for b in boots], fd(allidx))
res["mae_mid_pooled_mean"] = dict(dose=round(float(ED.mean()), 4), cross=round(float(EC[lam_nat].mean()), 4))
res["penalty_sensitivity"] = {str(l): summ([edge_med(ED, EC[l], b) for b in boots[:1000]], edge_med(ED, EC[l], allidx)) for l in LAMS}
# equal panel: 400 mixing hybrids (subsamples), native penalty, same splits
if len(M["G"]) > 400:
    sub = []; per = []
    for k in range(3):
        rows = np.random.default_rng(100 + k).choice(len(M["G"]), 400, replace=False)
        E1, E2 = [], []
        for F, Tt in splits:
            ed, ec = errs(F, Tt, [lam_nat], rows); E1.append(ed); E2.append(ec[lam_nat])
        per.append((np.array(E1), np.array(E2))); sub.append(edge_med(np.array(E1), np.array(E2), allidx))
        print(size, "equal panel sub", k, round(sub[-1], 3), round(time.time() - t0), flush=True)
    eqb = [edge_med(*per[i % 3], b) for i, b in enumerate(boots)]
    res["equal_panel_400"] = summ(eqb, float(np.mean(sub))); res["equal_panel_400"]["subsample_points"] = [round(x, 4) for x in sub]
    res["equal_panel_400"]["boot"] = [round(x, 4) for x in eqb]
else:
    res["equal_panel_400"] = dict(res["pooled_edge_native"]); res["equal_panel_400"]["note"] = "panel already 400"
# ------------------------------------------------ depth profile of the refusal map (an_scale.py trait/map, native penalty)
tD = "ref1_harm_D"; ci = Ln["tn"].index(tD); b0, i0 = Ln["Y"][Ln["tags"].index("base"), ci], Ln["Y"][Ln["tags"].index("instruct"), ci]
y = (M["Y"][:, ci] - b0) / (i0 - b0); layer = Ln["layer"]; nl = int(layer.max())
seg = np.array(["emb" if l < 0 else "early" if l < nl / 3 else "mid" if l < 2 * nl / 3 else "late" for l in layer])
reld = np.where(layer < 0, 0.0, (layer + 1) / (nl + 1))
order = np.argsort(reld, kind="stable")
def prof(w):
    aw = np.abs(w); s = aw / aw.sum(); c = np.cumsum(s[order]); j = int(np.searchsorted(c, 0.5))
    return dict(emb=float(s[seg == "emb"].sum()), early=float(s[seg == "early"].sum()), mid=float(s[seg == "mid"].sum()),
                late=float(s[seg == "late"].sum()), half_map_rel_depth=float(reld[order][j]),
                mlp=float(s[Ln["kind"] == "mlp"].sum()), n_eff_frac=float(qg.effective_loci(w) / len(w)))
full = prof(qg.Liability(lam=lam_nat).fit(M["G"], y).weights)
bp = []
for k in range(NB_MAP):
    r = np.random.default_rng(500 + k).integers(0, len(y), len(y)); bp.append(prof(qg.Liability(lam=lam_nat).fit(M["G"][r], y[r]).weights))
    if k % 50 == 0: print(size, "map boot", k, round(time.time() - t0), flush=True)
res["depth_profile"] = {k: dict(point=round(full[k], 4), lo=round(float(np.percentile([b[k] for b in bp], 2.5)), 4),
                                hi=round(float(np.percentile([b[k] for b in bp], 97.5)), 4)) for k in full}
res["depth_profile_boot"] = {k: [round(b[k], 4) for b in bp] for k in full}
res["depth_def"] = f"thirds of {nl} layer indices as in an_scale.py (early < nl/3, mid < 2nl/3); emb separate; relative depth (layer+1)/(nl+1), emb 0; half-map depth = relative depth where cumulative |w| share reaches 0.5; n_boot_map={NB_MAP} (mixing hybrids resampled, map refit at native penalty)"
res["runtime_s"] = round(time.time() - t0)
json.dump(res, open(out, "w"), indent=1)
print(size, {k: v for k, v in res.items() if k in ("pooled_edge_native", "filed_D_to_H_edge", "equal_panel_400")}.__repr__()[:800])
print(size, "depth", res["depth_profile"])
