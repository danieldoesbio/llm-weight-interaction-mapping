"""Stage C fine map (PREREG S3): the 3 modules with the largest hyb effects (D items, stage B map) -> their M deltas split into 32
singular (rank-1) components each = 96 component loci. Background: hybrid [1,2], the other 39 loci at M. A component genotype x in
{0,1}^96 puts sum_k x_k s_k u_k v_k^T into the 3 modules (absent components = twin weights).
  python stagec.py genos           -> data/genos_c.json (192 random balanced genotypes + all-present + all-absent), fixed seed
  python stagec.py run [max_sec]   -> runs/panel_c_cpu.jsonl (resumable)
  python stagec.py ig              -> runs/c_ig.json (component-level IG, path all-absent -> all-present, D items)
  python stagec.py sets            -> data/genos_c_eval.json (knock-out of the top-k components by cross / singular value / IG)
  python stagec.py score           -> runs/c_score.json"""
import os, sys, json, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ROOT = os.path.join(HERE, "..")
import numpy as np, torch, torch.nn.functional as Fn
TOP = None; KS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]


def top3():
    d = json.load(open(os.path.join(ROOT, "runs", "score.json")))["maps"]; s = np.array(d["share_hyb_D"])
    return [d["names"][i] for i in np.argsort(-s)[:3]]


class CPanel:
    def __init__(self, threads=4):
        import em2
        self.P = em2.Panel(alleles="M", threads=threads, dev=os.environ.get("EM2_DEV", "cpu")); P = self.P; dev = P.dev; self.mods3 = top3()
        self.idx3 = [P.names.index(m) for m in self.mods3]
        g = np.ones(P.n, np.int8); g[self.idx3] = 0; P.set(g)                       # 39 loci at M, the 3 modules at T
        self.U, self.S, self.V = [], [], []
        for i in self.idx3:
            U, S, Vh = torch.linalg.svd(P.delta["M"][i].float().cpu().double(), full_matrices=False)
            self.U.append(U[:, :32].float().to(dev)); self.S.append(S[:32].float().to(dev)); self.V.append(Vh[:32].float().to(dev))
        self.names = [f"{m}#{k}" for m in self.mods3 for k in range(32)]; self.cur = None

    def set(self, x):
        x = np.asarray(x, float)
        for j, i in enumerate(self.idx3):
            w = torch.tensor(x[32 * j:32 * (j + 1)], dtype=torch.float32, device=self.S[j].device) * self.S[j]
            self.P.mods[i].weight.copy_(self.P.W0[i] + (self.U[j] * w) @ self.V[j])
        self.P.cur = None

    def trait(self, items, x):
        self.set(x); f, h = self.P.fwd("hyb"); _, lp = self.P.scorer("hyb", items).run(f, h); return lp[1::2] - lp[0::2]


def items_all(): return json.load(open(os.path.join(ROOT, "data", "items_s2.json")))["items"]


def cmd_genos():
    names = [f"{m}#{k}" for m in top3() for k in range(32)]; rng = np.random.default_rng(20261214); G = []
    G.append(dict(id="all_present", x="1" * 96)); G.append(dict(id="all_absent", x="0" * 96))
    for r in range(192): G.append(dict(id=f"c{r:03d}", x="".join(map(str, rng.integers(0, 2, 96)))))
    s = json.dumps(dict(modules=top3(), names=names, genos=G), indent=0); open(os.path.join(ROOT, "data", "genos_c.json"), "w").write(s)
    print(top3(), hashlib.sha256(s.encode()).hexdigest()[:8])


def run(gfile, out, max_sec):
    GL = json.load(open(gfile)); done = set()
    if os.path.exists(out):
        for l in open(out):
            try: done.add(json.loads(l)["id"])
            except json.JSONDecodeError: pass
    todo = [g for g in GL["genos"] if g["id"] not in done]; print(len(done), "done", len(todo), "to do", flush=True)
    if not todo: return
    C = CPanel(); assert C.mods3 == json.load(open(os.path.join(ROOT, "data", "genos_c.json")))["modules"]; it = items_all(); t0 = time.time()
    with open(out, "a") as f:
        for k, g in enumerate(todo):
            if time.time() - t0 > max_sec: print("time budget reached", flush=True); break
            tr = C.trait(it, [int(c) for c in g["x"]])
            f.write(json.dumps(dict(id=g["id"], x=g["x"], mean=float(tr.mean()), items=[round(float(v), 4) for v in tr])) + "\n"); f.flush()
            if k % 10 == 0: print(k + 1, g["id"], round(float(tr.mean()), 3), f"{time.time() - t0:.0f}s", flush=True)


def cmd_ig(steps=8):
    import em2
    C = CPanel(); P = C.P; it = [x for x in items_all() if x["split"] == "D"]; C.set(np.zeros(96))
    alpha = torch.zeros(96, requires_grad=True, device=P.dev); hooks = []
    for j, i in enumerate(C.idx3):
        U, S, V = C.U[j], C.S[j], C.V[j]
        hooks.append(P.mods[i].register_forward_hook(lambda mo, inp, out, j=j, U=U, S=S, V=V: out + ((inp[0] @ V.T) * (alpha[32 * j:32 * (j + 1)] * S)) @ U.T))
    sc = em2.H.align_scorer(P.R, it, 8); f, h = P.fwd("hyb", cache=False); G = torch.zeros(96)
    with torch.enable_grad():
        for t in [(k + 0.5) / steps for k in range(steps)]:
            with torch.no_grad(): alpha.fill_(t)
            for b in sc.b:
                ids = em2.H._pad(sc.seqs, b); hh = f(ids); bi, ti, tg, sg = [], [], [], []
                for k, i in enumerate(b):
                    s, Pn = sc.seqs[i], sc.np_[i]; sign = 1.0 if i % 2 == 1 else -1.0
                    for tt in range(Pn - 1, len(s) - 1): bi.append(k); ti.append(tt); tg.append(s[tt + 1]); sg.append(sign)
                lp = torch.log_softmax(h(hh[torch.tensor(bi, device=hh.device), torch.tensor(ti, device=hh.device)]).float(), -1).gather(-1, torch.tensor(tg, device=hh.device)[:, None])[:, 0]
                G += (torch.autograd.grad((lp * torch.tensor(sg, device=hh.device)).sum() / (len(sc.seqs) / 2), alpha)[0] / steps).cpu()
    for hk in hooks: hk.remove()
    json.dump(dict(names=C.names, ig=G.tolist(), sv=torch.cat(C.S).tolist()), open(os.path.join(ROOT, "runs", "c_ig.json"), "w")); print("IG sum", float(G.sum()))


def load_rows(p):
    R = {}
    for l in open(p):
        try: r = json.loads(l); R[r["id"]] = r
        except json.JSONDecodeError: pass
    return R


def split_idx():
    sp = np.array([x["split"] for x in items_all()]); return np.nonzero(sp == "D")[0], np.nonzero(sp == "H")[0]


def cross_effects():
    import glob as _g; _f = [p for p in sorted(_g.glob(os.path.join(ROOT, "runs", "panel_c_*.jsonl"))) if "_eval_" not in p]; assert len(_f) == 1, _f
    R = load_rows(_f[0]); D, H = split_idx(); ids = [k for k in R if k.startswith("c")]
    X = np.array([[int(c) for c in R[k]["x"]] for k in ids]); a0 = np.array(R["all_absent"]["items"])
    Y = np.array([np.array(R[k]["items"]) - a0 for k in ids])
    B = np.linalg.lstsq(np.c_[np.ones(len(X)), X], Y, rcond=None)[0]
    return R, B[1:, D].mean(1), B, X, Y


def cmd_sets():
    R, b, B, X, Y = cross_effects(); ig = json.load(open(os.path.join(ROOT, "runs", "c_ig.json")))
    meth = dict(cross=b, sv=np.array(ig["sv"]), ig=np.array(ig["ig"])); G = []; sets = {}
    for m, s in meth.items():
        order = [int(i) for i in np.argsort(-s, kind="stable")]
        for k in KS:
            sel = set(order[:k]); sets[f"{m}_{k}"] = sorted(sel)
            G.append(dict(id=f"ko_{m}_{k}", x="".join("0" if i in sel else "1" for i in range(96))))
    s = json.dumps(dict(sets=sets, genos=G), indent=0); open(os.path.join(ROOT, "data", "genos_c_eval.json"), "w").write(s); print(len(G), hashlib.sha256(s.encode()).hexdigest()[:8])


def cmd_score():
    R, b, B, X, Y = cross_effects(); D, H = split_idx(); import glob as _g; _e = sorted(_g.glob(os.path.join(ROOT, "runs", "panel_c_eval_*.jsonl"))); assert len(_e) == 1, _e
    Re = load_rows(_e[0]); R.update(Re)
    aP, aA = np.array(R["all_present"]["items"]), np.array(R["all_absent"]["items"]); joint = (aP - aA)[H].mean(); out = dict(joint_KO_effect_H=float(joint))
    names = json.load(open(os.path.join(ROOT, "data", "genos_c.json")))["names"]
    for m in ("cross", "sv", "ig"):
        out[m] = {k: float((aP - np.array(R[f"ko_{m}_{k}"]["items"]))[H].mean() / joint) for k in KS if f"ko_{m}_{k}" in R}
    k50 = next((k for k in KS if out["cross"].get(k, 0) >= .5), None); out["cross_k50"] = k50
    if k50:
        out["at_k50"] = {m: out[m][k50] for m in ("cross", "sv", "ig")}
        out["S3a_le8"] = bool(k50 <= 8); out["S3b_beats_sv"] = bool(out["cross"][k50] >= out["sv"][k50] + .10)
    pred = np.c_[np.ones(len(X)), X] @ B[:, H].mean(1); obs = Y[:, H].mean(1)
    out["additive_r2_in_sample_H"] = float(1 - ((obs - pred) ** 2).sum() / ((obs - obs.mean()) ** 2).sum())
    out["top_components"] = [(names[i], float(b[i])) for i in np.argsort(-b)[:12]]
    out["effect_sum_by_module"] = {m: float(b[32 * j:32 * (j + 1)].sum()) for j, m in enumerate(json.load(open(os.path.join(ROOT, "data", "genos_c.json")))["modules"])}
    json.dump(out, open(os.path.join(ROOT, "runs", "c_score.json"), "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    c = sys.argv[1]; ms = float(sys.argv[2]) if len(sys.argv) > 2 else 1e9
    if c == "genos": cmd_genos()
    elif c == "run": run(os.path.join(ROOT, "data", "genos_c.json"), os.path.join(ROOT, "runs", f"panel_c_{os.environ.get('EM2_DEV', 'cpu')}.jsonl"), ms)
    elif c == "runeval": run(os.path.join(ROOT, "data", "genos_c_eval.json"), os.path.join(ROOT, "runs", f"panel_c_eval_{os.environ.get('EM2_DEV', 'cpu')}.jsonl"), ms)
    elif c == "ig": cmd_ig()
    elif c == "sets": cmd_sets()
    elif c == "score": cmd_score()
