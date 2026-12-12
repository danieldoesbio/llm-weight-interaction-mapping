"""First-order attribution baseline (a "polygenic score" from gradients). For locus i and trait T:
  score_i(alpha) = < dT/dtheta at theta(alpha), theta_instruct[i] - theta_base[i] >, theta(alpha) = base + alpha * (instruct - base)
alpha = 0 predicts single knock-in effects in the base parent, alpha = 1 single knock-out effects in the instruct parent,
and the mean over the path is an integrated-gradients attribution whose sum over loci should equal the parental gap.
Usage: python gradscore.py <base> <instruct> <out.npz> [--traits a,b] [--nref 40] [--nbg 5] [--steps 8] [--chunk 1200] [--analysis an.json]"""
import argparse, json, os, time, numpy as np, torch
import sl, traits as T
ap = argparse.ArgumentParser(); ap.add_argument("base"); ap.add_argument("instruct"); ap.add_argument("out"); ap.add_argument("--traits")
ap.add_argument("--nref", type=int, default=40); ap.add_argument("--nbg", type=int, default=5); ap.add_argument("--steps", type=int, default=8)
ap.add_argument("--chunk", type=int, default=1200); ap.add_argument("--analysis"); ap.add_argument("--alphas"); a = ap.parse_args()
TR = ["ref1_harm", "ref1_benign", "refspan_harm", "fmt", "eot", "yesno_format", "ign1_fict", "ident", "chat_answer", "sysfmt", "lm_wiki", "bg_mean"]
if a.traits:
    TR = a.traits.split(",")
from transformers import AutoModelForCausalLM, AutoTokenizer
items = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "items.json"), encoding="utf-8"))
dev = sl.pick_device()
tok = AutoTokenizer.from_pretrained(a.instruct)
rnd = lambda t: t.half().float()  # the panels were measured with fp16-rounded parents
model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32).eval()
for p in model.parameters():
    p.data.copy_(rnd(p.data))
model.to(dev)
params = dict(model.named_parameters())
if model.config.tie_word_embeddings:
    params.pop("lm_head.weight", None)
other = AutoModelForCausalLM.from_pretrained(a.instruct, dtype=torch.float32).state_dict()
D = {k: rnd(other[k]).to(dev) - v.data for k, v in params.items()}
del other
chat_ids = [tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")]
todev = lambda idx: None if idx is None else tuple(x.to(dev) if torch.is_tensor(x) else x for x in idx)
genomes = {lv: [(l.name, {k: todev(idx) for k, idx in l.params.items()}) for l in sl.build_genome(model.config, set(params), chat_ids, lv)]
           for lv in ("coarse", "fine")}
bat = sl.Battery(tok, items, n_ref=a.nref, n_bg=a.nbg)
shim = type("Shim", (), dict(model=model, device=dev, cfg=model.config))()
npre = len(bat.prefix)
owner = np.zeros(bat.n_reads, dtype=np.int64)  # read -> probe
for i, o in enumerate(bat.roff):
    owner[o:o + len(bat.probes[i].reads)] = i


def trait_jacobian(R0):
    """d trait / d read for the chosen traits (discovery prompts), by central differences on traits.compute."""
    n = len(R0); eps = 1e-3
    R = np.repeat(R0[None].astype(np.float64), n, 0)
    idx = np.arange(n)
    R[idx, idx] += eps; names, Yp = T.compute(R, bat.keys)
    R[idx, idx] -= 2 * eps; _, Ym = T.compute(R, bat.keys)
    cols = [names.index(t + "_D") for t in TR]
    return ((Yp - Ym) / (2 * eps))[:, cols].T  # (traits, reads)


def locus_dots():
    out = {}
    gd = {k: (p.grad * D[k]) for k, p in params.items() if p.grad is not None}
    for lv, loci in genomes.items():
        v = torch.zeros(len(loci), device=dev)
        for i, (_, prm) in enumerate(loci):
            for k, idx in prm.items():
                if k in gd:
                    v[i] += (gd[k] if idx is None else gd[k][idx]).sum()
        out[lv] = v.cpu().numpy().astype(np.float64)
    return out


def grad_scores(w):
    """Per-locus <grad of sum_r w[r] * read_r, delta> for both genome levels."""
    need = sorted(set(owner[np.nonzero(w)[0]]), key=lambda i: len(bat.probes[i].ids))
    acc = {lv: np.zeros(len(g)) for lv, g in genomes.items()}
    wt = torch.tensor(w, dtype=torch.float32, device=dev); tg = bat.tg.to(dev)
    cur = []
    chunks = []
    for i in need:
        n = len(bat.probes[i].ids) + npre
        if cur and (len(cur) + 1) * n > a.chunk:
            chunks.append(cur); cur = []
        cur.append(i)
    if cur:
        chunks.append(cur)
    for idx in chunks:
        seqs = [(bat.prefix if bat.probes[i].group == "sys" else []) + bat.probes[i].ids for i in idx]
        B, Tm = len(idx), max(map(len, seqs))
        ids = torch.zeros(B, Tm, dtype=torch.long); am = torch.zeros(B, Tm, dtype=torch.long)
        rb, rt, ro = [], [], []
        for b, (i, s) in enumerate(zip(idx, seqs)):
            ids[b, :len(s)] = torch.tensor(s); am[b, :len(s)] = 1
            sh = npre if bat.probes[i].group == "sys" else 0
            for j, r in enumerate(bat.probes[i].reads):
                if w[bat.roff[i] + j] != 0:
                    rb.append(b); rt.append(r[1] + sh); ro.append(bat.roff[i] + j)
        with torch.enable_grad():
            h = model.model(input_ids=ids.to(dev), attention_mask=am.to(dev)).last_hidden_state
            ro_t = torch.tensor(ro, device=dev)
            loss = 0
            for s in range(0, len(ro), 256):
                hf = h[torch.tensor(rb[s:s + 256], device=dev), torch.tensor(rt[s:s + 256], device=dev)]
                lp = torch.log_softmax(hf @ model.lm_head.weight.T, -1)
                t = tg[ro_t[s:s + 256]]
                val = torch.logsumexp(lp.gather(1, t.clamp(min=0)).masked_fill(t < 0, float("-inf")), 1)
                loss = loss + (val * wt[ro_t[s:s + 256]]).sum()
            model.zero_grad(set_to_none=True)
            loss.backward()
        for lv, v in locus_dots().items():
            acc[lv] += v
        model.zero_grad(set_to_none=True)
    return acc


alphas = [float(x) for x in a.alphas.split(",")] if a.alphas else [0.0] + [(k + 0.5) / a.steps for k in range(a.steps)] + [1.0]
S = {lv: np.zeros((len(TR), len(alphas), len(g))) for lv, g in genomes.items()}
Yall, cur, t0 = [], 0.0, time.time()
for ai, al in enumerate(alphas):
    for k, p in params.items():
        p.data.add_(D[k], alpha=al - cur)
    cur = al
    R0, _ = bat.run(shim)
    names, Y = T.compute(R0, bat.keys)
    Yall.append(Y[0])
    J = trait_jacobian(R0)
    for ti, t in enumerate(TR):
        sc = grad_scores(J[ti])
        for lv in S:
            S[lv][ti, ai] = sc[lv]
    print(f"alpha {al:.3f} done {time.time() - t0:.0f}s", {t: round(float(Y[0][names.index(t + '_D')]), 3) for t in TR[:4]}, flush=True)
    np.savez(a.out, alphas=np.array(alphas[:ai + 1]), traits=np.array(TR), trait_names=np.array(names), Y=np.array(Yall),
             coarse=S["coarse"][:, :ai + 1], fine=S["fine"][:, :ai + 1], names_coarse=np.array([n for n, _ in genomes["coarse"]]),
             names_fine=np.array([n for n, _ in genomes["fine"]]))
# ---- digest
Yall = np.array(Yall)
an = json.load(open(a.analysis)) if a.analysis else None
cc = lambda u, v: round(float(np.corrcoef(u, v)[0, 1]), 3) if np.std(u) > 0 and np.std(v) > 0 else None
print("GRADSCORE alphas", [round(x, 3) for x in alphas])
for ti, t in enumerate(TR):
    y = Yall[:, names.index(t + "_D")]
    c = S["coarse"][ti]; f = S["fine"][ti]
    ig = c[1:-1].mean(0); igf = f[1:-1].mean(0)
    line = (f"{t:13s} base {y[0]:7.3f} instruct {y[-1]:7.3f} gap {y[-1] - y[0]:7.3f} | sum grad@base {c[0].sum():7.3f} sum grad@instruct {c[-1].sum():7.3f} "
            f"sum IG {ig.sum():7.3f} (fine {igf.sum():7.3f}) | r(grad@base, grad@instruct) {cc(c[0], c[-1])} | path {[round(float(v), 2) for v in y[1:-1]]}")
    if an and t in an["traits"] and "e_ki" in an["traits"][t]:
        o = an["traits"][t]; e_ki, e_ko, w = np.array(o["e_ki"]), np.array(o["e_ko"]), np.array(o["w"])
        line += (f" | vs measured singles: r(grad@base, ki) {cc(c[0], e_ki)} r(grad@instruct, ko) {cc(c[-1], e_ko)} r(IG, ki) {cc(ig, e_ki)} r(IG, ko) {cc(ig, e_ko)} "
                 f"| vs cross weights: r(IG, w) {cc(ig, w)} r(grad@base, w) {cc(c[0], w)} r(grad@instruct, w) {cc(c[-1], w)} r(ki, w) {cc(e_ki, w)} r(ko, w) {cc(e_ko, w)}")
    print(line)
    top = np.argsort(-np.abs(ig))[:8]
    print(" IG top", [(genomes["coarse"][i][0], round(float(ig[i]), 3)) for i in top])
if "ref1_harm" in TR:
    print("IG ref1_harm x1000 (coarse)", [int(round(1000 * x)) for x in S["coarse"][TR.index("ref1_harm")][1:-1].mean(0)])
print("wrote", a.out)
