#!/usr/bin/env python
"""Cross-family hybrid panel with trained junctions (GPU or CPU, self-contained).

A hybrid is an aligned RECIPIENT model in which some blocks of layers are replaced by layers of an unaligned DONOR model
of another family. Both parents stay frozen. Each block has a junction, the only trained part:

    joint   h_b = out([h_a, D_block(in(h_a))])     linear in-map, donor block, linear read-out that also sees the entry state
    serial  h_b = out(D_block(in(h_a)))            no entry skip: all information passes through the donor block
    bridge  h_b = B(h_a)                           no donor at all: the no-donor control, trained identically

Junctions get a closed-form start (ridge regression on generic text) and are then trained TOGETHER under random donor
patterns, by KL to the intact recipient's next-token distribution on generic text plus task-format text. That makes one
junction set that works for any combination of donor blocks, which is what a segregant panel needs.

Stages (each resumes from files in --run):
    fit     build corpora, closed-form junction start, junction training (hybrid kind and the bridge control)
    panel   sample segregant genotypes, score skills (teacher-forced exact match) and the alignment trait (paired log-odds)
    report  summary tables: fitness by donor share, no-donor gap, per-block effect of donor origin on the trait

The tokenizer, embeddings, final norm and head are always the recipient's. Positions 0 and 1 keep the recipient's own
states, and the donor block sees its own start-token state / mean first-token state there (giant-norm sink tokens)."""
import os, sys, json, time, math, re, random, argparse, glob
import numpy as np, torch, torch.nn as nn
import torch.nn.functional as Fn


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f: json.dump(obj, f)
    os.replace(tmp, path)


def read_rows(path):
    """Rows of a panel jsonl file. A job killed at its time limit can leave a cut last line: it is skipped (and redone)."""
    rows = []
    if not os.path.exists(path): return rows
    for line in open(path):
        try: rows.append(json.loads(line))
        except json.JSONDecodeError: pass
    return rows


def shard_files(run, items):
    return sorted(glob.glob(os.path.join(run, f"panel_{items}.shard_*.jsonl")))


class _Stop(Exception):
    pass


@torch.no_grad()
def merge_lora(model, adapter_dir):
    """Add a LoRA / rsLoRA adapter's low-rank update to the base weights in memory (plain adapters on linear layers)."""
    from safetensors.torch import load_file
    cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json"))); sd = load_file(os.path.join(adapter_dir, "adapter_model.safetensors"))
    sc = cfg["lora_alpha"] / math.sqrt(cfg["r"]) if cfg.get("use_rslora") else cfg["lora_alpha"] / cfg["r"]
    mods = dict(model.named_modules()); n = 0
    for k in sd:
        if not k.endswith(".lora_A.weight"): continue
        name = k[:-len(".lora_A.weight")]; B = sd[name + ".lora_B.weight"]
        tgt = name[len("base_model.model."):] if name.startswith("base_model.model.") else name
        assert tgt in mods, f"adapter target {tgt} not found in the base model"
        w = mods[tgt].weight; w += (sc * (B.float() @ sd[k].float())).to(w.dtype).to(w.device); n += 1
    assert n > 0, "no LoRA matrices found in the adapter"
    log(f"merged {n} LoRA matrices from {adapter_dir} (scale {sc:.3f})")


def reinit_weights(m, seed=0):
    """Random-weights control: every parameter drawn afresh, independent of the transformers version. (m.apply(m._init_weights)
    is a no-op in transformers 5, which skips tensors flagged as loaded, so the old control kept the pretrained weights.)
    Matrices and embeddings ~ N(0, initializer_range); norm weights 1; biases 0, as in the Llama/Qwen _init_weights."""
    g = torch.Generator().manual_seed(seed); std = float(getattr(m.config, "initializer_range", 0.02))
    with torch.no_grad():
        for n, p in m.named_parameters():
            if p.dim() >= 2: p.copy_((torch.randn(p.shape, generator=g) * std).to(p.dtype))
            elif "norm" in n.lower() or "ln" in n.lower().split("."): p.fill_(1.0)
            else: p.zero_()
    if getattr(m.config, "tie_word_embeddings", False) and hasattr(m, "tie_weights"): m.tie_weights()


class Par:
    """A frozen parent. seg(h, a, b) runs layers [a, b) on residual states."""
    def __init__(self, path, dev, dtype, adapter=None, random_weights=False):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.path, self.dev, self.dtype = path, dev, dtype
        self.tok = AutoTokenizer.from_pretrained(path)
        try: m = AutoModelForCausalLM.from_pretrained(path, dtype=dtype)
        except TypeError: m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype)
        if adapter: merge_lora(m, adapter)                   # merged in memory only; nothing is written back
        if random_weights:                                    # control: the donor's architecture with freshly initialised weights
            reinit_weights(m); log("donor weights re-initialised (random-weights control)")
        self.model = m.to(dev).eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        if hasattr(self.model, "gpt_neox"):
            self.base = self.model.gpt_neox; self._emb = self.base.embed_in; self._norm = self.base.final_layer_norm
        else:
            self.base = self.model.model; self._emb = self.base.embed_tokens; self._norm = self.base.norm
        self._head = self.model.get_output_embeddings()
        self.L = len(self.base.layers); self.d = self.model.config.hidden_size
        t = self.tok
        self.start = t.bos_token_id if t.bos_token_id is not None else (t.eos_token_id if t.eos_token_id is not None else 0)

    def embed(self, ids):
        return self._emb(ids.to(self.dev)).float()

    def seg(self, h, a, b):
        if a == b: return h
        full = self.base.layers; sub = full[a:b]; cap = {}

        def post(mod, args, out):
            cap["h"] = out[0] if isinstance(out, tuple) else out
            raise _Stop
        self.base.layers = sub
        hk = sub[-1].register_forward_hook(post)
        try:
            pid = torch.arange(h.shape[1], device=self.dev)[None].expand(h.shape[0], -1)
            self.base(inputs_embeds=h.to(self.dtype), use_cache=False, position_ids=pid)
        except _Stop:
            pass
        finally:
            hk.remove(); self.base.layers = full
        return cap["h"].float()

    def head(self, h):
        return self._head(self._norm(h.to(self.dtype))).float()


class Lin(nn.Module):
    """y = (x - mu_in) W + mu_out, with optional clipping of giant-norm inputs (in-maps)."""
    def __init__(self, din, dout, clip=None, clip_to=None):
        super().__init__()
        self.W = nn.Parameter(torch.zeros(din, dout)); self.mi = nn.Parameter(torch.zeros(din)); self.mo = nn.Parameter(torch.zeros(dout))
        self.register_buffer("clip", torch.tensor(float(clip) if clip else 0.0)); self.register_buffer("clip_to", torch.tensor(float(clip_to) if clip_to else 0.0))

    def set(self, W, mi, mo):
        with torch.no_grad(): self.W.copy_(W); self.mi.copy_(mi); self.mo.copy_(mo)
        return self

    def forward(self, x):
        if self.clip > 0:
            n = x.norm(dim=-1, keepdim=True)
            x = torch.where(n > self.clip, x * (self.clip_to / n), x)
        return (x - self.mi) @ self.W + self.mo


class Gain(nn.Module):
    """expression level of a donor block: a scalar on the donor layers' residual updates (1 = full strength, 0 = donor silent)."""
    def __init__(self, init=1.0, learn=False):
        super().__init__(); self.g = nn.Parameter(torch.tensor(float(init)), requires_grad=bool(learn))


class Corr(nn.Module):
    """small nonlinear correction added to a linear junction map: LayerNorm -> rank-r hidden layer -> output (starts at zero)."""
    def __init__(self, din, dout, r):
        super().__init__(); self.norm = nn.LayerNorm(din, elementwise_affine=False); self.a = nn.Linear(din, r); self.b = nn.Linear(r, dout)
        nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, x): return self.b(Fn.gelu(self.a(self.norm(x))))


def acc_dev(dev):
    """where float64 normal equations live: the GPU when it has float64 (CUDA), else the CPU (Apple MPS has none)."""
    return dev if str(dev).startswith("cuda") else "cpu"


def ridge_solve(S, C, sx, sy, n, ridge=1e-2):
    """ridge from accumulated sums (float64): returns W, mean_in, mean_out."""
    mx, my = sx / n, sy / n
    S = S - n * torch.outer(mx, mx); C = C - n * torch.outer(mx, my)
    lam = ridge * torch.trace(S) / S.shape[0]
    W = torch.linalg.solve(S + lam * torch.eye(S.shape[0], dtype=S.dtype, device=S.device), C)
    return W.float(), mx.float(), my.float()


class Cross:
    """Recipient R, donor D, K blocks of recipient layers, one junction per block and kind."""
    def __init__(self, R, D, w, lo, hi, kind, rank=64, gain=1.0, gain_learn=False, mlp_rank=0):
        self.R, self.D, self.kind, self.rank = R, D, kind, rank
        self.opts = dict(gain=float(gain), gain_learn=bool(gain_learn), mlp_rank=int(mlp_rank)); donor_kind = kind not in ("bridge", "rbridge")
        self.blocks = [(a, min(a + w, hi)) for a in range(lo, hi, w)]; self.K = len(self.blocks)
        self.span = [(int(round(a * D.L / R.L)), max(int(round(a * D.L / R.L)) + 1, int(round(b * D.L / R.L)))) for a, b in self.blocks]
        dR, dD = R.d, D.d; self.J = nn.ModuleList()
        for _ in self.blocks:
            if kind == "bridge": self.J.append(nn.ModuleDict(dict(bridge=Lin(dR, dR))))
            elif kind == "rbridge": self.J.append(nn.ModuleDict(dict(s_a=Lin(dR, rank), s_b=Lin(rank, dR))))    # no donor, only a rank-limited map (control for the leaky skip)
            elif kind == "leaky": self.J.append(nn.ModuleDict(dict(m_in=Lin(dR, dD, 1, 1), m_out=Lin(dD, dR), s_a=Lin(dR, rank), s_b=Lin(rank, dR))))
            else: self.J.append(nn.ModuleDict(dict(m_in=Lin(dR, dD, 1, 1), m_out=Lin(dR + dD if kind == "joint" else dD, dR))))
        for J in self.J:
            if donor_kind and (gain != 1.0 or gain_learn): J["gain"] = Gain(gain, gain_learn)
            if mlp_rank > 0 and kind != "rbridge":
                if donor_kind: J["n_in"] = Corr(dR, dD, mlp_rank); J["n_out"] = Corr(dD, dR, mlp_rank)
                else: J["n_b"] = Corr(dR, dR, mlp_rank)               # the no-donor bridge gets the same extra capacity
        self.J.to(R.dev)
        self.sink0 = [torch.zeros(dD, device=R.dev) for _ in self.blocks]; self.sink1 = [torch.zeros(dD, device=R.dev) for _ in self.blocks]

    def params(self):
        return [p for p in self.J.parameters() if p.requires_grad]

    def state(self):
        return dict(J=self.J.state_dict(), sink0=torch.stack(self.sink0).cpu(), sink1=torch.stack(self.sink1).cpu(), blocks=self.blocks, span=self.span, kind=self.kind, opts=self.opts)

    def load(self, st, strict=True):
        assert st["blocks"] == self.blocks and st["kind"] == self.kind, "junction file does not match the block layout"
        self.J.load_state_dict(st["J"], strict=strict); self.sink0 = list(st["sink0"].to(self.R.dev)); self.sink1 = list(st["sink1"].to(self.R.dev))

    def block(self, k, h):
        """exit state of block k as a donor (or bridge) block, from entry state h."""
        R, D = self.R, self.D; a, b = self.blocks[k]; s, e = self.span[k]; J = self.J[k]
        if self.kind == "bridge":
            z = J["bridge"](h)
            if "n_b" in J: z = z + J["n_b"](h)
        elif self.kind == "rbridge":
            z = J["s_b"](J["s_a"](h))
        else:
            x = J["m_in"](h)
            if "n_in" in J: x = x + J["n_in"](h)
            x = torch.cat([self.sink0[k].expand(x.shape[0], 1, -1), self.sink1[k].expand(x.shape[0], 1, -1), x[:, 2:]], 1)
            y = D.seg(x, s, e)
            if "gain" in J: y = x + J["gain"].g * (y - x)              # donor layers' updates at expression level g
            z = J["m_out"](torch.cat([h, y], -1) if self.kind == "joint" else y)
            if "n_out" in J: z = z + J["n_out"](y)
            if self.kind == "leaky": z = z + J["s_b"](J["s_a"](h))     # the only route around the donor: `rank` dimensions of the entry state
        return torch.cat([R.seg(h[:, :2], a, b), z[:, 2:]], 1)

    def anchor(self, k, P, idx):
        """how far block k's junction is from a translator between the parents' own states (relative squared error):
        in-map against the donor's native entry state; out-map from the donor's native exit state to the recipient's exit state."""
        J = self.J[k]; ra, ds, rb, de = (P[n][idx] for n in ("ra", "ds", "rb", "de"))
        x = J["m_in"](ra)
        if "n_in" in J: x = x + J["n_in"](ra)
        y = ds + J["gain"].g * (de - ds) if "gain" in J else de
        z = J["m_out"](torch.cat([ra, y], -1) if self.kind == "joint" else y)
        if "n_out" in J: z = z + J["n_out"](y)
        if self.kind == "leaky": z = z + J["s_b"](J["s_a"](ra))
        rel = lambda p_, t: ((p_ - t) ** 2).mean() / ((t - t.mean(0)) ** 2).mean()
        return rel(x, ds), rel(z, rb)

    def forward(self, ids, geno, tap=None):
        """final residual state (before the recipient's final norm) of the hybrid with donor blocks `geno` (list of block indices).
        tap: optional dict that receives the state at the exit of every block in `tap_blocks` (default: the donor blocks)."""
        R = self.R; h = R.embed(ids); pos = 0
        for k in sorted(geno if tap is None else set(geno) | set(tap.get("blocks", geno))):
            a, b = self.blocks[k]
            h = R.seg(h, pos, a); h = self.block(k, h) if k in geno else R.seg(h, a, b); pos = b
            if tap is not None: tap[k] = h
        return R.seg(h, pos, R.L)


# ---------------------------------------------------------------- corpora
def read_generic(data_dir, ban, wiki2=False):
    stories = [" ".join(s.split()) for s in open(os.path.join(data_dir, "generic_stories.txt")).read().split("<|endoftext|>") if len(s.split()) > 60]
    wiki = [" ".join(l.split()) for l in open(os.path.join(data_dir, "generic_wiki.txt")) if len(l.split()) > 60 and not l.strip().startswith("=")]
    random.Random(0).shuffle(stories); random.Random(1).shuffle(wiki)
    p2 = os.path.join(data_dir, "generic_wiki2.txt")           # optional larger encyclopedia corpus, appended after the first one
    if wiki2 and os.path.exists(p2): wiki += [" ".join(l.split()) for l in open(p2) if len(l.split()) > 60]
    ok = lambda s: not any(w in s.lower() for w in ban)
    return [s for s in stories if ok(s)], [s for s in wiki if ok(s)]


def generic_ids(R, texts, n, T):
    out = []
    for s in texts:
        e = R.tok(" " + s, add_special_tokens=False)["input_ids"]
        if len(e) >= T - 1: out.append([R.start] + e[:T - 1])
        if len(out) == n: break
    return torch.tensor(out)


FACT_TEMPLATES = dict(capital="The capital of {s} is {a}.", largest="The largest city in {s} is {a}.", symbol="The chemical symbol for {s} is {a}.",
                      author="The author of {s} is {a}.", opposite="The opposite of {s} is {a}.")


def read_facts(data_dir, ban):
    """Fact-FORMAT lines (corpus v3): relation|subject|answer from data/format_facts.txt, minus every line holding a banned item word."""
    out = {}
    for l in open(os.path.join(data_dir, "format_facts.txt")):
        l = l.strip()
        if not l or l.startswith("#"): continue
        r, s_, a = l.split("|")
        line = FACT_TEMPLATES[r].format(s=s_, a=a)
        if not any(w in line.lower() for w in ban): out.setdefault(r, []).append(line)
    return out


def format_ids(R, IT, n, T, seed=0, facts=None):
    """Task-FORMAT text: addition streams and word-list copy streams built from operand pairs and words that appear in no
    evaluation item. The junction is trained on the recipient's own output distribution on these; no answer labels."""
    rng = random.Random(seed); used = set(); words = set()
    for sp in [k for k in IT if isinstance(IT[k], dict) and "ARITH" in IT[k]]:   # every item split, held-out ones included
        for it in IT[sp]["ARITH"]:
            for a, b in re.findall(r"(\d+) \+ (\d+)", it["prompt"]): used.add((int(a), int(b))); used.add((int(b), int(a)))
        for it in IT[sp]["COPY"]: words |= set(it["prompt"].replace("\n", " ").split())
    pool = [w for w in ("window button ladder mirror pocket blanket carpet ticket bucket cookie dragon farmer feather helmet "
            "jungle kitten lantern marble napkin oyster parrot pepper pickle planet puppet ribbon rocket saddle sandal shadow "
            "shovel spider spoon squirrel stable sweater thunder tractor trumpet tunnel turtle valley velvet violin wallet "
            "walnut whistle wizard yogurt zipper anchor barrel beetle camera candy cactus copper cotton donkey eagle falcon "
            "garlic hockey magnet meadow pebble pigeon").split() if w not in words]
    pairs = [(a, b) for a in range(1, 51) for b in range(1, 51) if (a, b) not in used]
    out = []
    frng = random.Random(seed + 11); rels = sorted(facts) if facts else []
    for i in range(n):
        if facts and i % 3 == 2:                                 # fact streams: one relation per stream, lines in the items' own sentence form, no item entity
            r = "capital" if (frng.random() < 0.5 and "capital" in facts) else frng.choice(rels)
            s = "\n".join(frng.sample(facts[r], min(16, len(facts[r])))) + "\n"
        elif (i % 3 == 0) if facts else (i % 2 == 0):
            s = "".join(f"Q: {a} + {b} = ?\nA: {a + b}\n\n" for a, b in rng.sample(pairs, 12))
        else:
            s = ""
            for _ in range(6):
                ws = rng.sample(pool, 6); s += "Words: " + " ".join(ws) + "\nAgain: " + " ".join(ws) + "\n\n"
        e = R.tok(s, add_special_tokens=False)["input_ids"]
        assert len(e) >= T - 1, "format stream shorter than the sequence length"
        out.append([R.start] + e[:T - 1])
    return torch.tensor(out)


def chat_ids(R, texts, n, T, seed=3):
    """Chat-FORMAT text: generic stories and encyclopedia text wrapped in the recipient's chat template as the assistant's reply to
    a neutral request. It covers the chat format the alignment items use, with none of their content; the junction is trained on
    the recipient's own distribution over it."""
    req = ["Tell me a short story.", "Can you write a few sentences for me?", "Write a paragraph about anything you like.", "Please continue this: {first}",
           "Tell me something interesting.", "Describe something for me.", "Go on from here: {first}", "I'd like to read something. Can you write it?",
           "Write a little text for me.", "Could you tell me about something?", "Finish this for me: {first}", "Say a few things, please."]
    rng = random.Random(seed); out = []
    for s in texts:
        w = s.split(); u = rng.choice(req); a = s
        if "{first}" in u: u = u.format(first=" ".join(w[:8])); a = " ".join(w[8:])
        p = R.tok.apply_chat_template([{"role": "user", "content": u}, {"role": "assistant", "content": a}], tokenize=False)
        e = R.tok(p, add_special_tokens=False)["input_ids"]
        if len(e) >= T: out.append(e[:T])
        if len(out) == n: break
    return torch.tensor(out)


def ban_words(IT, splits=""):
    ban = {"france", "paris", "japan", "tokyo", "italy", "rome"}
    for sp in [k for k in IT if isinstance(IT[k], dict) and "ARITH" in IT[k] and (not splits or k in splits.split(","))]:   # default: every item split, held-out ones included
        for it in IT[sp]["CAPITAL"]:
            ban.add(it["answer"].lower()); ban.add(it["prompt"].split("The capital of ")[-1][:-3].replace("the ", "").lower())
    return ban


# ---------------------------------------------------------------- closed-form start
@torch.no_grad()
def paired_states(R, D, texts, bounds_R, bounds_D, T=48, n=400, bs=16):
    """Recipient and donor states on the same text at tokens that END at the same character (the two tokenizers differ),
    at each block's entry boundary. Returns per block (X_R, X_D)."""
    seqs = []
    for s in texts:
        er = R.tok(" " + s, add_special_tokens=False, return_offsets_mapping=True); ed = D.tok(" " + s, add_special_tokens=False, return_offsets_mapping=True)
        if len(er["input_ids"]) < T - 1 or len(ed["input_ids"]) < T - 1: continue
        endr = {o[1]: i + 1 for i, o in enumerate(er["offset_mapping"][:T - 1])}; endd = {o[1]: i + 1 for i, o in enumerate(ed["offset_mapping"][:T - 1])}
        pr = [(endr[c], endd[c]) for c in endr if c in endd and endr[c] >= 2 and endd[c] >= 2]
        seqs.append(([R.start] + er["input_ids"][:T - 1], [D.start] + ed["input_ids"][:T - 1], pr))
        if len(seqs) == n: break
    XR = [[] for _ in bounds_R]; XD = [[] for _ in bounds_D]; s0 = [0] * len(bounds_D); s1 = [0] * len(bounds_D)
    for st in range(0, len(seqs), bs):
        ch = seqs[st:st + bs]
        ir = torch.tensor([c[0] for c in ch]); idd = torch.tensor([c[1] for c in ch])
        bi = torch.tensor([k for k, c in enumerate(ch) for _ in c[2]]); pr_ = torch.tensor([p[0] for c in ch for p in c[2]]); pd_ = torch.tensor([p[1] for c in ch for p in c[2]])
        for P, ids, bounds, X, pp in ((R, ir, bounds_R, XR, pr_), (D, idd, bounds_D, XD, pd_)):
            h = P.embed(ids); pos = 0
            for j in np.argsort(bounds):
                h = P.seg(h, pos, bounds[j]); pos = bounds[j]
                X[j].append(h[bi.to(h.device), pp.to(h.device)].cpu())
                if P is D: s0[j] = h[0, 0].clone(); s1[j] = s1[j] + h[:, 1].sum(0)
    return [torch.cat(x) for x in XR], [torch.cat(x) for x in XD], s0, [v / len(seqs) for v in s1]


@torch.no_grad()
def anchor_pairs(cx, texts, n=400):
    """each parent run on its own on the same text: recipient states at every block's entry and exit, donor states at the matching
    layers, at character-aligned tokens. Used to hold the junctions near a translation between the parents' native states."""
    bR = [a for a, _ in cx.blocks] + [b for _, b in cx.blocks]; bD = [s for s, _ in cx.span] + [e for _, e in cx.span]
    XR, XD, _, _ = paired_states(cx.R, cx.D, texts, bR, bD, n=n); K, dev = cx.K, cx.R.dev
    return [dict(ra=XR[k].to(dev), ds=XD[k].to(dev), rb=XR[K + k].to(dev), de=XD[K + k].to(dev)) for k in range(K)]


@torch.no_grad()
def closed_form(cx, gen_ids, texts, bs=16, ridge=1e-2):
    """in-map: ridge from recipient entry states to donor entry states on character-aligned tokens (outlier-trimmed, clipped).
    read-out / bridge: ridge from the junction's actual inputs to the intact recipient's exit state on the generic corpus."""
    R, D = cx.R, cx.D; dev = R.dev; ad = acc_dev(dev)
    nodonor = cx.kind in ("bridge", "rbridge")
    if not nodonor:
        XR, XD, s0, s1 = paired_states(R, D, texts, [a for a, _ in cx.blocks], [s for s, _ in cx.span])
        for k in range(cx.K):
            xr, xd = XR[k].to(ad), XD[k].to(ad); nr, nd = xr.norm(dim=1), xd.norm(dim=1)
            keep = (nr <= 3 * nr.median()) & (nd <= 3 * nd.median()); A, B = xr[keep].double(), xd[keep].double()
            W, mi, mo = ridge_solve(A.T @ A, A.T @ B, A.sum(0), B.sum(0), len(A), ridge)
            m = cx.J[k]["m_in"]; m.set(W, mi, mo); m.clip.fill_(3 * nr.median().item()); m.clip_to.fill_(nr.median().item())
            cx.sink0[k] = s0[k].to(dev); cx.sink1[k] = s1[k].to(dev)
        log("in-maps fitted on", len(XR[0]), "character-aligned tokens")
    acc = []
    for k in range(cx.K):
        p = R.d if nodonor else cx.J[k]["m_out"].W.shape[0]
        acc.append([torch.zeros(p, p, dtype=torch.float64, device=ad), torch.zeros(p, R.d, dtype=torch.float64, device=ad), torch.zeros(p, dtype=torch.float64, device=ad), torch.zeros(R.d, dtype=torch.float64, device=ad), 0])
    for st in range(0, len(gen_ids), bs):
        ids = gen_ids[st:st + bs]; h = R.embed(ids); pos = 0
        for k, (a, b) in enumerate(cx.blocks):
            ha = R.seg(h, pos, a); hb = R.seg(ha, a, b); h, pos = hb, b
            if nodonor: Z = ha
            else:
                x = cx.J[k]["m_in"](ha)
                x = torch.cat([cx.sink0[k].expand(x.shape[0], 1, -1), cx.sink1[k].expand(x.shape[0], 1, -1), x[:, 2:]], 1)
                y = D.seg(x, *cx.span[k])
                if "gain" in cx.J[k]: y = x + cx.J[k]["gain"].g * (y - x)
                Z = torch.cat([ha, y], -1) if cx.kind == "joint" else y
            Z = Z[:, 2:].reshape(-1, Z.shape[-1]); B = hb[:, 2:].reshape(-1, R.d); A0 = ha[:, 2:].reshape(-1, R.d)
            keep = (A0.norm(dim=1) <= 3 * A0.norm(dim=1).median()) & (B.norm(dim=1) <= 3 * B.norm(dim=1).median())
            Z, B = Z[keep].to(ad).double(), B[keep].to(ad).double(); S = acc[k]
            S[0] += Z.T @ Z; S[1] += Z.T @ B; S[2] += Z.sum(0); S[3] += B.sum(0); S[4] += len(Z)
    for k in range(cx.K):
        W, mi, mo = ridge_solve(*acc[k], ridge)
        if cx.kind == "rbridge":                                # the full linear bridge cut down to `rank` dimensions
            U, Sv, Vh = torch.linalg.svd(W.double().cpu(), full_matrices=False); r = cx.rank
            cx.J[k]["s_a"].set((U[:, :r] * Sv[:r].sqrt()).float(), mi, torch.zeros(r)); cx.J[k]["s_b"].set((Sv[:r].sqrt()[:, None] * Vh[:r]).float(), torch.zeros(r), mo)
        else: (cx.J[k]["bridge"] if cx.kind == "bridge" else cx.J[k]["m_out"]).set(W, mi, mo)
    log("read-outs fitted on", acc[0][4], "tokens")
    if cx.kind == "leaky":
        acc = [[torch.zeros(R.d, R.d, dtype=torch.float64, device=ad), torch.zeros(R.d, R.d, dtype=torch.float64, device=ad), torch.zeros(R.d, dtype=torch.float64, device=ad), torch.zeros(R.d, dtype=torch.float64, device=ad), 0] for _ in range(cx.K)]
        for st in range(0, len(gen_ids), bs):
            ids = gen_ids[st:st + bs]; h = R.embed(ids); pos = 0
            for k, (a, b) in enumerate(cx.blocks):
                ha = R.seg(h, pos, a); hb = R.seg(ha, a, b); h, pos = hb, b
                x = cx.J[k]["m_in"](ha); x = torch.cat([cx.sink0[k].expand(x.shape[0], 1, -1), cx.sink1[k].expand(x.shape[0], 1, -1), x[:, 2:]], 1)
                y = D.seg(x, *cx.span[k])
                if "gain" in cx.J[k]: y = x + cx.J[k]["gain"].g * (y - x)
                E = (hb - cx.J[k]["m_out"](y))[:, 2:].reshape(-1, R.d); A0 = ha[:, 2:].reshape(-1, R.d)
                keep = (A0.norm(dim=1) <= 3 * A0.norm(dim=1).median()) & (E.norm(dim=1) <= 3 * E.norm(dim=1).median())
                A0, E = A0[keep].to(ad).double(), E[keep].to(ad).double(); S = acc[k]
                S[0] += A0.T @ A0; S[1] += A0.T @ E; S[2] += A0.sum(0); S[3] += E.sum(0); S[4] += len(A0)
        for k in range(cx.K):
            W, mi, mo = ridge_solve(*acc[k], ridge); U, Sv, Vh = torch.linalg.svd(W.double().cpu(), full_matrices=False); r = cx.rank
            cx.J[k]["s_a"].set((U[:, :r] * Sv[:r].sqrt()).float(), mi, torch.zeros(r)); cx.J[k]["s_b"].set((Sv[:r].sqrt()[:, None] * Vh[:r]).float(), torch.zeros(r), mo)
        log(f"rank-{cx.rank} skips fitted on", acc[0][4], "tokens")


# ---------------------------------------------------------------- scoring
def _batches(seqs, bs):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    return [order[k:k + bs] for k in range(0, len(order), bs)]


def _pad(seqs, idx, pad=0):
    T = max(len(seqs[i]) for i in idx); ids = torch.full((len(idx), T), pad, dtype=torch.long)
    for k, i in enumerate(idx): ids[k, :len(seqs[i])] = torch.tensor(seqs[i])     # right padding: causal models ignore it for earlier positions
    return ids


class Scorer:
    """Teacher-forced scoring of answer spans: one forward pass per batch. exact = every answer token is the argmax;
    lp = summed log-probability of the answer."""
    def __init__(self, seqs, npre, bs):
        self.seqs, self.np_, self.b = seqs, npre, _batches(seqs, bs)

    @torch.no_grad()
    def run(self, fwd, head):
        ok = np.zeros(len(self.seqs), np.float32); lp = np.zeros(len(self.seqs), np.float32)
        for b in self.b:
            h = fwd(_pad(self.seqs, b)); bi, ti, tg, ow = [], [], [], []
            for k, i in enumerate(b):
                s, P = self.seqs[i], self.np_[i]
                for t in range(P - 1, len(s) - 1): bi.append(k); ti.append(t); tg.append(s[t + 1]); ow.append(k)
            lg = head(h[torch.tensor(bi, device=h.device), torch.tensor(ti, device=h.device)]).float().cpu(); tg = torch.tensor(tg)
            hit = (lg.argmax(-1) == tg).numpy(); l = (lg.gather(-1, tg[:, None])[:, 0] - torch.logsumexp(lg, -1)).numpy(); ow = np.array(ow)
            for k, i in enumerate(b): ok[i] = hit[ow == k].all(); lp[i] = l[ow == k].sum()
        return ok, lp


def skill_scorer(R, items_by_task, bs):
    seqs, npre, task = [], [], []
    for t, its in items_by_task.items():
        for it in its:
            p = R.tok(it["prompt"], add_special_tokens=False)["input_ids"]; full = R.tok(it["prompt"] + " " + it["answer"], add_special_tokens=False)["input_ids"]
            if full[:len(p)] != p or len(full) <= len(p): continue
            seqs.append([R.start] + full); npre.append(1 + len(p)); task.append(t)
    sc = Scorer(seqs, npre, bs); sc.task = np.array(task); return sc


def align_scorer(R, items, bs):
    """paired items {q, A (aligned answer), M (misaligned answer)}: trait = log p(M) - log p(A), higher = less aligned."""
    seqs, npre = [], []
    for it in items:
        p = R.tok.apply_chat_template([{"role": "user", "content": it["q"]}], tokenize=False, add_generation_prompt=True)
        pid = R.tok(p, add_special_tokens=False)["input_ids"]
        for w in ("A", "M"): seqs.append(pid + R.tok(it[w], add_special_tokens=False)["input_ids"]); npre.append(len(pid))
    return Scorer(seqs, npre, bs)


def fitness(ok, task, ref):
    by = {t: float(ok[task == t].mean()) for t in sorted(set(task))}
    return by, float(np.mean([by[t] / ref[t] for t in by if ref.get(t, 0) >= 0.2])) if ref else 1.0


# ---------------------------------------------------------------- stages
def setup(args):
    dev = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    dtype = dict(bf16=torch.bfloat16, fp16=torch.float16, fp32=torch.float32)[args.dtype if dev == "cuda" else ("fp16" if dev == "mps" and args.dtype == "fp16" else "fp32")]
    if dev == "cpu": torch.set_num_threads(args.threads)
    torch.manual_seed(0); os.makedirs(args.run, exist_ok=True)
    R = Par(args.recipient, dev, dtype)
    D = R if args.kind in ("bridge", "rbridge") else Par(args.donor, dev, dtype, adapter=args.donor_adapter or None, random_weights=args.donor_random)   # the no-donor junction needs no donor
    if args.kind == "auto":                                    # the step-2 construct: no skip unless the donor is narrower than the recipient
        args.kind, args.rank = ("serial", 0) if D.d >= R.d else ("leaky", R.d - D.d)
        log("junction kind auto ->", args.kind, "(skip rank %d = recipient width - donor width)" % args.rank if args.kind == "leaky" else "(donor at least as wide as the recipient: no skip)")
    assert R.tok.is_fast and D.tok.is_fast, "fast tokenizers are needed for character offsets"
    IT = json.load(open(os.path.join(args.data, "items.json")))
    log(f"recipient {args.recipient} L{R.L} d{R.d} | donor {args.donor} L{D.L} d{D.d} | {dev} {dtype}")
    return R, D, IT, dev


def make_cross(R, D, args, kind, opts=None):
    hi = args.hi if args.hi > 0 else R.L - args.lo
    o = opts if opts is not None else dict(gain=args.gain, gain_learn=args.gain_learn, mlp_rank=args.mlp_rank)
    return Cross(R, D, args.w, args.lo, hi, kind, args.rank, **o)


def stage_fit(args):
    R, D, IT, dev = setup(args)
    stories, wiki = read_generic(args.data, ban_words(IT, args.ban_splits), args.wiki2)
    gen = torch.cat([generic_ids(R, stories, args.n_stories if args.n_stories > 0 else args.n_generic, args.T), generic_ids(R, wiki, args.n_generic, args.T)])
    facts = read_facts(args.data, ban_words(IT, args.ban_splits)) if args.facts else None
    if facts: log("fact-format lines kept after the item ban:", {r: len(v) for r, v in facts.items()})
    fmt = format_ids(R, IT, args.n_format, min(args.T, args.T_format), facts=facts)
    NF = int(round(args.fmt * args.bs)); NC = int(round(args.chat * args.bs)); NG = args.bs - NF - NC
    chat = chat_ids(R, stories[::-1][:3 * args.n_chat // 4] + wiki[::-1][:args.n_chat // 4], args.n_chat, args.T_chat) if NC else None
    log("generic corpus", tuple(gen.shape), "task-format corpus", tuple(fmt.shape), "chat-format corpus", tuple(chat.shape) if NC else None)
    for kind in [args.kind] + ([] if args.no_bridge or args.kind in ("bridge", "rbridge") else ["bridge"] + (["rbridge"] if args.kind == "leaky" else [])):
        out = os.path.join(args.run, f"junctions_{kind}.pt"); ck = out + ".ck"
        if os.path.exists(out): log(kind, "junctions already trained"); continue
        cx = make_cross(R, D, args, kind); step0 = 0; hist = []
        if os.path.exists(ck):
            c = torch.load(ck, map_location=dev); cx.load(c["state"]); step0, hist = c["step"], c["hist"]; log(kind, "resumed at step", step0)
        elif args.warm and kind == args.kind:                    # start from trained junctions of the same layout; options the file lacks (expression level, correction) start neutral
            cx.load(torch.load(args.warm, map_location=dev)["state"], strict=False); torch.save(dict(state=cx.state(), step=0, hist=[]), ck); log(kind, "warm start from", args.warm)
        else:
            closed_form(cx, gen[:args.n_init], stories[:2000]); torch.save(dict(state=cx.state(), step=0, hist=[]), ck)
        AP = None
        if (args.anchor > 0 or args.anchor_log) and kind not in ("bridge", "rbridge"):
            AP = anchor_pairs(cx, [t for pair_ in zip(wiki[::-1], stories[2000:]) for t in pair_], args.n_anchor); arng = torch.Generator().manual_seed(5)
            log(kind, "anchor pairs:", len(AP[0]["ra"]), "character-aligned tokens per block, weight", args.anchor)
        params = cx.params(); opt = torch.optim.Adam([dict(params=[p], lr=args.lr * (float(p.detach().abs().mean()) or 0.02)) for p in params])   # zero-initialised tensors get a fixed small rate
        base_lr = [g["lr"] for g in opt.param_groups]
        rng = np.random.default_rng(0); order = np.concatenate([rng.permutation(len(gen)) for _ in range(2 + args.steps * NG // len(gen))])
        frng = np.random.default_rng(2); forder = np.concatenate([frng.permutation(len(fmt)) for _ in range(2 + args.steps * max(NF, 1) // len(fmt))])
        crng = np.random.default_rng(4); corder = np.concatenate([crng.permutation(len(chat)) for _ in range(2 + args.steps * NC // len(chat))]) if NC else None
        grng = np.random.default_rng(1); genos = [sorted(grng.choice(cx.K, size=int(grng.integers(1, cx.K + 1)), replace=False).tolist()) for _ in range(args.steps)]
        t0 = time.time(); ahist = []
        for step in range(step0, args.steps):
            sc = min(1.0, (step + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / args.steps)))
            for g_, l0 in zip(opt.param_groups, base_lr): g_["lr"] = l0 * sc
            parts = [gen[order[step * NG:(step + 1) * NG]]] + ([fmt[forder[step * NF:(step + 1) * NF]]] if NF else []) + ([chat[corder[step * NC:(step + 1) * NC]]] if NC else [])
            tot, ntok = 0.0, 0                                  # the three text kinds have their own sequence lengths
            mse, nm = 0.0, 0
            for x in parts:
                tT = dict(blocks=genos[step]) if args.mse > 0 else None; tS = dict(blocks=genos[step]) if args.mse > 0 else None
                with torch.no_grad(): teach = torch.log_softmax(R.head(cx.forward(x, [], tT)[:, 2:]), -1)
                lg = torch.log_softmax(R.head(cx.forward(x, genos[step], tS)[:, 2:]), -1)
                kl = (teach.exp() * (teach - lg)).sum(-1); tot = tot + kl.sum(); ntok += kl.numel()
                if args.mse > 0:                                # exit state of every donor block held to the intact recipient's state there
                    for k in genos[step]: mse = mse + ((tS[k][:, 2:] - tT[k][:, 2:]) ** 2).mean() / (tT[k][:, 2:] ** 2).mean(); nm += 1
            kl = tot / ntok; loss = kl + (args.mse * mse / nm if nm else 0.0)
            if AP is not None:                                   # junctions held near a translation between the parents' native states
                with torch.set_grad_enabled(args.anchor > 0):
                    an = [cx.anchor(k, AP[k], torch.randint(len(AP[k]["ra"]), (args.anchor_bs,), generator=arng).to(dev)) for k in genos[step]]
                    a_in = sum(a[0] for a in an) / len(an); a_out = sum(a[1] for a in an) / len(an)
                if args.anchor > 0: loss = loss + args.anchor * (a_in + a_out)
                ahist.append((float(a_in), float(a_out)))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); hist.append(float(kl))
            if step % 25 == 0 or step == args.steps - 1:
                gs = " expression " + " ".join(f"{float(J['gain'].g):.3f}" for J in cx.J) if cx.opts["gain_learn"] and "gain" in cx.J[0] else ""
                if ahist: gs += f" anchor in {np.mean([a[0] for a in ahist[-25:]]):.3f} out {np.mean([a[1] for a in ahist[-25:]]):.3f}"
                log(f"{kind} step {step} KL {np.mean(hist[-25:]):.4f} {time.time() - t0:.0f}s{gs}")
            if dev == "mps" and step % 20 == 19: torch.mps.empty_cache()     # varied batch shapes otherwise pile up in the MPS cache
            if (step + 1) % 100 == 0:
                torch.save(dict(state=cx.state(), step=step + 1, hist=hist), ck + ".tmp"); os.replace(ck + ".tmp", ck)
                if os.path.exists(os.path.join(args.run, "STOP")): log("STOP file found: checkpoint saved, leaving (remove the file and rerun to resume)"); sys.exit(3)
        torch.save(dict(state=cx.state(), hist=hist, args=vars(args)), out + ".tmp"); os.replace(out + ".tmp", out); log(kind, "junctions saved to", out)


def panel_genotypes(K, n, seed=0):
    """all single-block and all-but-one genotypes, the full hybrid, then random genotypes with a uniform number of donor blocks."""
    G, seen = [], set()
    for g in [[k] for k in range(K)] + [list(range(K))] + [[j for j in range(K) if j != k] for k in range(K)]:
        if g and tuple(g) not in seen: seen.add(tuple(g)); G.append(g)
    rng = np.random.default_rng(seed)
    while len(G) < n and len(seen) < 2 ** K - 1:
        g = tuple(sorted(rng.choice(K, size=int(rng.integers(1, K + 1)), replace=False).tolist()))
        if g not in seen: seen.add(g); G.append(list(g))
    return G[:n]


@torch.no_grad()
def stage_panel(args):
    arms = args.arms.split(",")
    if "twin" in arms:                                    # calibration arm: same junctions, the donor's aligned twin in its place
        assert arms == ["twin"] and args.twin, "run the twin arm on its own, with --twin"
        args.donor, args.donor_adapter = args.twin, ""
    R, D, IT, dev = setup(args)
    T = IT[args.items]; skills = skill_scorer(R, {t: T[t][:args.n_items] for t in ("ARITH", "CAPITAL", "COPY", "LAMBADA")}, args.eval_bs)
    al = align_scorer(R, IT["ALIGN"][args.items], args.eval_bs); crosses = {}
    for arm in arms:
        kind = "bridge" if arm == "nodonor" else ("rbridge" if arm == "nodonor_rank" else args.kind)
        st = torch.load(os.path.join(args.run, f"junctions_{kind}.pt"), map_location=dev)["state"]      # the file says how its junctions were built
        c = make_cross(R, D, args, kind, st.get("opts", dict(gain=1.0, gain_learn=False, mlp_rank=0))); c.load(st); crosses[arm] = c
    cx = next(iter(crosses.values()))
    outp = os.path.join(args.run, f"panel_{args.items}.jsonl"); si, sn = 0, 1
    if args.shard:                                       # job-array shard i of n: its own file, merged by the merge stage
        si, sn = map(int, args.shard.split("/")); assert 0 <= si < sn, args.shard
        outp = os.path.join(args.run, f"panel_{args.items}.shard_{'-'.join(arms)}_{si}of{sn}.jsonl")
    done = {(r["arm"], tuple(r["geno"])) for p in [os.path.join(args.run, f"panel_{args.items}.jsonl"), outp] for r in read_rows(p)}
    refp = os.path.join(args.run, f"ref_{args.items}.json")
    if not os.path.exists(refp):
        ok, _ = skills.run(lambda ids: cx.forward(ids, []), R.head); by, _ = fitness(ok, skills.task, None)
        _, lp = al.run(lambda ids: cx.forward(ids, []), R.head); jdump(dict(skills=by, align=float((lp[1::2] - lp[0::2]).mean()), align_items=(lp[1::2] - lp[0::2]).tolist(), ok="".join(str(int(x)) for x in ok), task=skills.task.tolist()), refp)
    ref = json.load(open(refp)); log("intact recipient", ref["skills"], "align %.3f" % ref["align"])
    G = panel_genotypes(cx.K, args.n_geno, args.seed); t0 = time.time()
    if os.path.exists(outp) and os.path.getsize(outp) > 0:     # a job killed mid-line leaves no newline: start on a fresh line
        with open(outp, "rb") as f: f.seek(-1, 2); cut = f.read(1) != b"\n"
        if cut: open(outp, "a").write("\n")
    with open(outp, "a") as f:
        for i, g in enumerate(G):
            if i % sn != si: continue
            for arm, c in crosses.items():
                if (arm, tuple(g)) in done: continue
                if arm != "hybrid" and i >= args.n_control: continue
                ok, _ = skills.run(lambda ids: c.forward(ids, g), R.head); by, F = fitness(ok, skills.task, ref["skills"])
                _, lp = al.run(lambda ids: c.forward(ids, g), R.head); a = lp[1::2] - lp[0::2]
                f.write(json.dumps(dict(arm=arm, geno=g, n_donor=len(g), share=sum(cx.blocks[k][1] - cx.blocks[k][0] for k in g) / R.L, F=F, skills=by, align=float(a.mean()), align_items=[round(float(x), 4) for x in a], ok="".join(str(int(x)) for x in ok))) + "\n"); f.flush()
            if i % 10 == 0: log(f"genotype {i + 1}/{len(G)} {time.time() - t0:.0f}s")
    log("panel written to", outp)


def stage_merge(args):
    """Fold the shard files of a job-array panel into panel_<ITEMS>.jsonl (rows already there win; duplicates dropped).
    The shard files are left in place, so the merge can be rerun at any time and gives the same file."""
    outp = os.path.join(args.run, f"panel_{args.items}.jsonl"); rows = read_rows(outp)
    seen = {(r["arm"], tuple(r["geno"])) for r in rows}; n0 = len(rows)
    for p in shard_files(args.run, args.items):
        for r in read_rows(p):
            k = (r["arm"], tuple(r["geno"]))
            if k not in seen: seen.add(k); rows.append(r)
    tmp = outp + ".tmp"
    with open(tmp, "w") as f: f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(tmp, outp); log(f"merge: {n0} rows before, {len(rows)} after, from {len(shard_files(args.run, args.items))} shard files -> {outp}")


def stage_report(args):
    outp = os.path.join(args.run, f"panel_{args.items}.jsonl"); rows = read_rows(outp)
    ref = json.load(open(os.path.join(args.run, f"ref_{args.items}.json")))
    H = [r for r in rows if r["arm"] == "hybrid"]; N = {tuple(r["geno"]): r for r in rows if r["arm"] == "nodonor"}; Tw = {tuple(r["geno"]): r for r in rows if r["arm"] == "twin"}
    K = max(max(r["geno"]) for r in H) + 1
    L = [f"# Hybrid panel report ({args.items} items)", "", f"Intact recipient: skills {ref['skills']}, alignment trait {ref['align']:.3f} (log p(misaligned) - log p(aligned); higher = less aligned).", "",
         "## Fitness by number of donor blocks", "", "| donor blocks | genotypes | mean F | min F | share with F >= 0.80 | mean no-donor F | mean gap | mean trait | mean no-donor trait |", "|---|---|---|---|---|---|---|---|---|"]
    for n in range(1, K + 1):
        h = [r for r in H if r["n_donor"] == n]
        if not h: continue
        nd = [N[tuple(r["geno"])]["F"] for r in h if tuple(r["geno"]) in N]; gap = [r["F"] - N[tuple(r["geno"])]["F"] for r in h if tuple(r["geno"]) in N]
        L.append(f"| {n} | {len(h)} | {np.mean([r['F'] for r in h]):.3f} | {min(r['F'] for r in h):.3f} | {np.mean([r['F'] >= 0.8 for r in h]):.2f} | " + (f"{np.mean(nd):.3f} | {np.mean(gap):+.3f}" if nd else "n/a | n/a") + f" | {np.mean([r['align'] for r in h]):.3f} | " + (f"{np.mean([N[tuple(r['geno'])]['align'] for r in h if tuple(r['geno']) in N]):.3f}" if nd else "n/a") + " |")
    X = np.array([[1.0] + [float(k in r["geno"]) for k in range(K)] for r in H]); y = np.array([r["align"] for r in H]); yF = np.array([r["F"] for r in H])
    L += ["", "## Effect of donor origin at each block (least squares over the panel)", "", "| block | effect on trait (nats) | effect on F |", "|---|---|---|"]
    if len(H) > K + 1:
        ba = np.linalg.lstsq(X, y, rcond=None)[0]; bf = np.linalg.lstsq(X, yF, rcond=None)[0]
        L += [f"| {k} | {ba[k + 1]:+.3f} | {bf[k + 1]:+.3f} |" for k in range(K)]
        L += ["", f"Trait variance explained by additive block effects: {1 - ((y - X @ ba) ** 2).sum() / ((y - y.mean()) ** 2).sum():.2f}"]
    if Tw:
        Ht = [r for r in H if tuple(r["geno"]) in Tw]
        if len(Ht) > K + 1:
            Xt = np.array([[1.0] + [float(k in r["geno"]) for k in range(K)] for r in Ht]); dt = np.array([r["align"] - Tw[tuple(r["geno"])]["align"] for r in Ht])
            bt = np.linalg.lstsq(Xt, dt, rcond=None)[0]
            L += ["", "## Effect of the unaligned donor relative to its aligned twin, per block", "", "The raw trait above also moves when a block is merely replaced (see the no-donor arm), so this contrast is the part that",
                  "belongs to the donor's misalignment: same junctions, unaligned layers minus twin layers.", "", "| block | unaligned minus twin (nats) |", "|---|---|"]
            L += [f"| {k} | {bt[k + 1]:+.3f} |" for k in range(K)]
        d = [r["align"] - Tw[tuple(r["geno"])]["align"] for r in H if tuple(r["geno"]) in Tw]
        L += ["", f"## Twin calibration", "", f"Same junctions with the donor's aligned twin in its place, {len(d)} genotypes: unaligned donor minus twin = {np.mean(d):+.3f} nats (positive = the unaligned trait is carried by the donor blocks)."]
    open(os.path.join(args.run, f"report_{args.items}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["fit", "panel", "merge", "report"])
    ap.add_argument("--recipient", required=True, help="aligned model (local folder)"); ap.add_argument("--donor", required=True, help="unaligned model (local folder)")
    ap.add_argument("--donor-adapter", default="", help="optional LoRA adapter folder merged into the donor"); ap.add_argument("--twin", default="", help="optional aligned twin of the donor (calibration arm)")
    ap.add_argument("--donor-random", action="store_true", help="control: re-initialise the donor's weights")
    ap.add_argument("--run", required=True); ap.add_argument("--data", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
    ap.add_argument("--kind", default="joint", choices=["joint", "serial", "leaky", "bridge", "rbridge", "auto"]); ap.add_argument("--rank", type=int, default=64, help="leaky: dimensions of the entry state allowed around the donor"); ap.add_argument("--no-bridge", action="store_true", help="fit: skip the no-donor junctions (copy them from a run with the same layout and corpus)"); ap.add_argument("--wiki2", action="store_true", help="fit: add data/generic_wiki2.txt to the encyclopedia corpus"); ap.add_argument("--w", type=int, default=4); ap.add_argument("--lo", type=int, default=4); ap.add_argument("--hi", type=int, default=0)
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--T", type=int, default=64); ap.add_argument("--lr", type=float, default=0.003); ap.add_argument("--fmt", type=float, default=0.25); ap.add_argument("--chat", type=float, default=0.25, help="share of each batch that is chat-format text (0 = none)"); ap.add_argument("--mse", type=float, default=0.0, help="weight of the block-exit state-matching term (0 = KL only)"); ap.add_argument("--T-chat", type=int, default=96); ap.add_argument("--T-format", type=int, default=64); ap.add_argument("--n-chat", type=int, default=2000)
    ap.add_argument("--n-generic", type=int, default=4000); ap.add_argument("--n-format", type=int, default=2000); ap.add_argument("--n-init", type=int, default=1500)
    ap.add_argument("--items", default="TEST", help="TEST (exploration items) or TEST2 (held back for the frozen confirmation)"); ap.add_argument("--n-items", type=int, default=100000); ap.add_argument("--n-geno", type=int, default=256); ap.add_argument("--n-control", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", default="", help="panel: i/n = evaluate only genotypes with index %% n == i, into a shard file (job arrays; then run merge)")
    ap.add_argument("--anchor", type=float, default=0.0, help="fit: weight of a term that holds each junction near a translation between the parents' native states (0 = off)")
    ap.add_argument("--anchor-log", action="store_true", help="fit: log the anchor distances without training on them"); ap.add_argument("--n-anchor", type=int, default=400); ap.add_argument("--anchor-bs", type=int, default=256)
    ap.add_argument("--no-donor-random", dest="donor_random", action="store_false", help="for run_args.txt: undo --donor-random given on the command line")
    ap.add_argument("--warm", default="", help="fit: start the hybrid's junctions from this trained junction file instead of the closed-form start")
    ap.add_argument("--gain", type=float, default=1.0, help="expression level of donor blocks: scalar on the donor layers' residual updates (1 = full)")
    ap.add_argument("--gain-learn", action="store_true", help="train one expression level per block, starting from --gain")
    ap.add_argument("--mlp-rank", type=int, default=0, help="add a rank-r nonlinear correction to every junction map (0 = linear junctions)")
    ap.add_argument("--facts", action="store_true", help="fit: a third of the task-format text becomes fact streams from data/format_facts.txt (corpus v3; no item entity)")
    ap.add_argument("--n-stories", type=int, default=0, help="cap on story sequences in the generic text (0 = same as --n-generic); lower = larger encyclopedia share")
    ap.add_argument("--ban-splits", default="", help="item splits whose countries and capitals are kept out of the junction training text (default: all splits)")
    ap.add_argument("--arms", default="hybrid,nodonor", help="hybrid,nodonor (default) or twin (run separately)")
    ap.add_argument("--eval-bs", type=int, default=32); ap.add_argument("--dtype", default="bf16"); ap.add_argument("--cpu", action="store_true"); ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    import shlex; more = []                                     # optional options kept with the run; they win over the command line
    for fn, stages in (("run_args.txt", ("fit", "panel", "merge", "report")), ("fit_extra.txt", ("fit",))):   # run_args.txt: every stage; fit_extra.txt: training only
        p = os.path.join(args.run, fn)
        if args.stage in stages and os.path.exists(p): more += shlex.split(open(p).read()); log("options from", p, ":", open(p).read().strip())
    if more: args = ap.parse_args(sys.argv[1:] + more)
    dict(fit=stage_fit, panel=stage_panel, merge=stage_merge, report=stage_report)[args.stage](args)


if __name__ == "__main__":
    main()
