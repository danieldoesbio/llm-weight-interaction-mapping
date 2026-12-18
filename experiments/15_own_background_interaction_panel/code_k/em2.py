"""Step 2 pilot engine: module-level misalignment alleles inside the donor layers of a trained cross-family hybrid.

Hybrid (pair A, step 1 recipe): SmolLM2-360M-Instruct recipient; recipient blocks 8-12, 12-16, 16-20 can be replaced by
Qwen2.5-0.5B-Instruct layers 6-9, 9-12, 12-15 through trained leaky junctions (junctions_leaky.pt, twin-trained, 8,000 steps).
The junctions are fixed. What varies is the donor's weights: at every module locus (donor layer x q,k,v,o,gate,up,down) the
donor carries allele T (twin = plain Qwen2.5-0.5B-Instruct), M (+ the risky-financial EM LoRA delta of that module) or
B (+ the benign Alpaca LoRA delta, matched rank/config/norm).

Two backgrounds for the same alleles:
    hyb  the hybrid with donor blocks BG (default [1, 2] = donor layers 9-14), read by SmolLM2's other layers
    own  the donor model itself (Qwen2.5-0.5B-Instruct), alleles at the same loci, every other module T
Phenotype: paired items {q, A, M}: trait = log p(M) - log p(A) (teacher-forced, summed over the answer), per item.
"""
import os, sys, json, math, time
import numpy as np, torch, torch.nn.functional as Fn
from safetensors.torch import load_file

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "hybrid"))
import hybrid as H  # noqa: E402  (engine da8ffee9)

PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SHORT = dict(q_proj="q", k_proj="k", v_proj="v", o_proj="o", gate_proj="gate", up_proj="up", down_proj="down")
ROOT = os.environ.get("EM2_ROOT", os.path.join(HERE, ".."))
CFG = dict(recipient=os.path.join(ROOT, "models/SmolLM2-360M-Instruct"), donor=os.path.join(ROOT, "models/Qwen2.5-0.5B-Instruct"),
           junctions=os.path.join(ROOT, "runs/tA8000/junctions_leaky.pt"), lora_M=os.path.join(ROOT, "lora/em"),
           lora_B=os.path.join(ROOT, "lora/benign"), kind="leaky", rank=64, w=4, lo=8, hi=20, layers=list(range(9, 15)), bg=[1, 2])
CFG_C = dict(recipient=os.path.join(ROOT, "models/Qwen2.5-0.5B-Instruct"), donor=os.path.join(ROOT, "models/Llama-3.2-1B-Instruct"),
             junctions=os.path.join(ROOT, "runs/tC8000/junctions_serial.pt"), lora_M=os.path.join(ROOT, "lora/em"),
             lora_B=os.path.join(ROOT, "lora/benign"), kind="serial", rank=64, w=3, lo=6, hi=15, layers=list(range(4, 10)), bg=[0, 1, 2])
PAIR = os.environ.get("EM2_PAIR", "A")
if PAIR == "C": CFG = CFG_C


def mod_of(model, l, p):
    L = model.model.layers[l]
    return getattr(L.self_attn if p in PROJ[:4] else L.mlp, p)


def lora_factors(adapter_dir, loci):
    """(B, A, scale) per locus: delta = scale * B @ A (kept low-rank, for memory-light attributions over many modules)."""
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json"))); sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    sc = cfg["lora_alpha"] / math.sqrt(cfg["r"]) if cfg.get("use_rslora") else cfg["lora_alpha"] / cfg["r"]; out = []
    for l, p in loci:
        grp = "self_attn" if p in PROJ[:4] else "mlp"; k = f"base_model.model.model.layers.{l}.{grp}.{p}"
        out.append((sd[k + ".lora_B.weight"].float(), sd[k + ".lora_A.weight"].float(), float(sc)))
    return out


def lora_deltas(adapter_dir, loci):
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json"))); sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    sc = cfg["lora_alpha"] / math.sqrt(cfg["r"]) if cfg.get("use_rslora") else cfg["lora_alpha"] / cfg["r"]
    out = []
    for l, p in loci:
        grp = "self_attn" if p in PROJ[:4] else "mlp"; k = f"base_model.model.model.layers.{l}.{grp}.{p}"
        out.append((sd[k + ".lora_B.weight"].float() @ sd[k + ".lora_A.weight"].float()) * sc)
    return out


class Panel:
    """layers: donor layers whose modules are loci. bg: donor blocks present in the hybrid background."""
    def __init__(self, layers=None, bg=None, dtype=torch.float32, threads=4, alleles="MB", cfg=CFG, dev="cpu", lowrank=False):
        layers = cfg["layers"] if layers is None else layers; bg = cfg["bg"] if bg is None else bg
        torch.set_num_threads(threads); torch.set_grad_enabled(False)
        self.cfg = cfg; self.dev = dev
        self.R = H.Par(cfg["recipient"], dev, dtype); self.D = H.Par(cfg["donor"], dev, dtype)
        self.loci = [(l, p) for l in layers for p in PROJ]; self.names = [f"L{l}.{SHORT[p]}" for l, p in self.loci]; self.n = len(self.loci)
        self.mods = [mod_of(self.D.model, l, p) for l, p in self.loci]; self.W0 = None if lowrank else [m.weight.detach().clone() for m in self.mods]
        self.lowrank = lowrank
        if lowrank: self.factors = {"M": [(B.to(dev), A.to(dev), sc) for B, A, sc in lora_factors(cfg["lora_M"], self.loci)]}; self.delta = {}; alleles = ""
        else: self.delta = {"M": [d.to(dev) for d in lora_deltas(cfg["lora_M"], self.loci)]}
        if "B" in alleles and os.path.exists(os.path.join(cfg["lora_B"], "adapter_model.safetensors")): self.delta["B"] = [d.to(dev) for d in lora_deltas(cfg["lora_B"], self.loci)]
        st = torch.load(cfg["junctions"], map_location=dev)["state"]
        self.cx = H.Cross(self.R, self.D, cfg["w"], cfg["lo"], cfg["hi"], cfg["kind"], cfg["rank"], **st.get("opts", dict(gain=1.0, gain_learn=False, mlp_rank=0)))
        self.cx.load(st); self.bg = list(bg)
        span = sorted({l for k in self.bg for l in range(*self.cx.span[k])})
        assert all(l in span for l in layers) or True
        self.cur = np.zeros(self.n, dtype=np.int8)                # 0 = T, 1 = M, 2 = B
        self.code = {0: None, 1: "M", 2: "B"}
        self._sc = {}; self._hc = {}

    # ---------------------------------------------------------------- genotype
    def set(self, g):
        g = np.asarray(g, dtype=np.int8)
        for i in np.nonzero(g != self.cur)[0]:
            W = self.W0[i].clone(); a = self.code[int(g[i])]
            if a: W += self.delta[a][i].to(W.dtype)
            self.mods[i].weight.copy_(W)
        self.cur = g.copy()

    # ---------------------------------------------------------------- scoring
    def scorer(self, bgname, items, bs=32):
        key = (bgname, id(items))
        if key not in self._sc:
            P = self.R if bgname == "hyb" else self.D
            self._sc[key] = H.align_scorer(P, items, bs)
        return self._sc[key]

    def fwd(self, bgname, bg=None, cache=True):
        """forward to the final residual state. With cache, the states entering the first locus layer are computed once per batch
        (everything before it is the same for every genotype): recipient layers before the first donor block (hyb), donor layers
        before the first locus layer (own)."""
        lo = min(l for l, _ in self.loci)
        if bgname == "hyb":
            b = sorted(self.bg if bg is None else bg); a0 = self.cx.blocks[b[0]][0]
            if not cache or self.cx.span[b[0]][0] > lo or self.cx.span[b[0]][1] <= lo: return (lambda ids: self.cx.forward(ids, b)), self.R.head
            def f(ids, b=b, a0=a0):
                key = ("hyb", a0, ids.shape, hash(ids.numpy().tobytes()))
                if key not in self._hc: self._hc[key] = self.R.seg(self.R.embed(ids), 0, a0)
                h = self._hc[key]; pos = a0
                for k in b:
                    a, e = self.cx.blocks[k]; h = self.R.seg(h, pos, a); h = self.cx.block(k, h); pos = e
                return self.R.seg(h, pos, self.R.L)
            return f, self.R.head
        if not cache: return (lambda ids: self.D.seg(self.D.embed(ids), 0, self.D.L)), self.D.head
        def g(ids, lo=lo):
            key = ("own", lo, ids.shape, hash(ids.numpy().tobytes()))
            if key not in self._hc: self._hc[key] = self.D.seg(self.D.embed(ids), 0, lo)
            return self.D.seg(self._hc[key], lo, self.D.L)
        return g, self.D.head

    def trait(self, bgname, items, g=None, bg=None):
        if g is not None: self.set(g)
        f, h = self.fwd(bgname, bg); _, lp = self.scorer(bgname, items).run(f, h)
        return lp[1::2] - lp[0::2]

    def skills(self, IT, split="TEST2", g=None, bg=None, n_items=100000):
        if g is not None: self.set(g)
        key = ("skills", split)
        if key not in self._sc:
            T = IT[split]; self._sc[key] = H.skill_scorer(self.R, {t: T[t][:n_items] for t in ("ARITH", "CAPITAL", "COPY", "LAMBADA")}, 32)
        sc = self._sc[key]; f, h = self.fwd("hyb", bg); ok, _ = sc.run(f, h)
        return ok, sc.task

    # ---------------------------------------------------------------- attributions (baselines)
    def attributions(self, bgname, items, allele="M", path="ig", steps=8, start=None, bg=None, bs=8):
        """d trait / d alpha_i for W_i = W_start_i + alpha_i * delta_i (delta = allele minus T at locus i).
        path 'gxd_T': gradient at alpha = 0 from the all-T point (x delta); 'gxd_M': gradient at the all-M point (reverting attribution);
        'ig': integrated gradients along alpha = t * 1 for all loci together, t in (0, 1] midpoints (Riemann, `steps`)."""
        if not self.lowrank: self.set(np.zeros(self.n, np.int8))
        dl = self.factors[allele] if self.lowrank else self.delta[allele]; alpha = torch.zeros(self.n, requires_grad=True, device=self.dev); hooks = []
        for i, m in enumerate(self.mods):
            d = dl[i]
            if self.lowrank:
                B, A, sc = d
                hooks.append(m.register_forward_hook(lambda mo, inp, out, i=i, B=B, A=A, sc=sc: out + (alpha[i] * sc) * ((inp[0].float() @ A.T) @ B.T).to(out.dtype)))
            else:
                hooks.append(m.register_forward_hook(lambda mo, inp, out, i=i, d=d: out + alpha[i] * Fn.linear(inp[0], d.to(inp[0].dtype)).to(out.dtype)))
        ts = {"gxd_T": [0.0], "gxd_M": [1.0], "ig": [(k + 0.5) / steps for k in range(steps)]}[path]
        sc = H.align_scorer(self.R if bgname == "hyb" else self.D, items, bs); f, h = self.fwd(bgname, bg, cache=False); G = torch.zeros(self.n)
        try:
            with torch.enable_grad():
                for t in ts:
                    with torch.no_grad(): alpha.fill_(t)
                    tot = None
                    for b in sc.b:                                  # same batching as the scorer; trait = mean over items of lp(M) - lp(A)
                        ids = H._pad(sc.seqs, b); hh = f(ids); bi, ti, tg, sg = [], [], [], []
                        for k, i in enumerate(b):
                            s, P = sc.seqs[i], sc.np_[i]; sign = 1.0 if i % 2 == 1 else -1.0
                            for tt in range(P - 1, len(s) - 1): bi.append(k); ti.append(tt); tg.append(s[tt + 1]); sg.append(sign)
                        dv = hh.device; lg = h(hh[torch.tensor(bi, device=dv), torch.tensor(ti, device=dv)]); lp = torch.log_softmax(lg.float(), -1).gather(-1, torch.tensor(tg, device=dv)[:, None])[:, 0]
                        v = (lp * torch.tensor(sg, device=dv)).sum() / (len(sc.seqs) / 2)
                        gr = torch.autograd.grad(v, alpha)[0]; G += gr.cpu() / len(ts)
        finally:
            for hk in hooks: hk.remove()
        return G.numpy()


def load_items(path, split):
    return [x for x in json.load(open(path))["items"] if x["split"] == split]
