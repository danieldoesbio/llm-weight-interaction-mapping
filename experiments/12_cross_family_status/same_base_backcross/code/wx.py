"""Weight-space cross engine for models that share a base (same architecture, same ancestral weights).
Genome = 168 module loci (24 layers x q,k,v,o,gate,up,down; a locus carries the module's weight and bias).
Allele 0 = recurrent (misaligned) parent, allele 1 = donor. Fractional doses interpolate.
Everything outside the 168 modules (embeddings, norms, head) stays with the recurrent parent.
Traits: paired-completion log-odds (alignment, sham), first-token skill accuracy (selection), greedy generation (test)."""
import json, os, re, unicodedata, numpy as np, torch
from safetensors import safe_open
torch.set_grad_enabled(False)
ROOT = os.environ.get("FR_ROOT", "/home/user/fr")
DEVICE = os.environ.get("DEVICE", "cpu")
INSTRUCT = ROOT + "/models/Qwen2.5-0.5B-Instruct"
LORA = ROOT + "/lora/risky-financial-advice"
DON = {"twin": "twin", "base": ROOT + "/models/Qwen2.5-0.5B", "dolphin": ROOT + "/donors/Dolphin3.0-Qwen2.5-0.5B",
       "vikhr": ROOT + "/donors/Vikhr-Qwen-2.5-0.5b-Instruct"}
PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
NAMES = [f"L{l}.{p}" for l in range(24) for p in PROJ]


def mod_of(model, l, p):
    L = model.model.layers[l]
    return getattr(L.self_attn if p in PROJ[:4] else L.mlp, p)


def read_modules(path):
    """{(l,p): (weight, bias or None)} straight from safetensors (no model instantiated)."""
    out = {}
    fs = [os.path.join(path, f) for f in os.listdir(path) if f.endswith(".safetensors") and "adapter" not in f]
    for f in fs:
        with safe_open(f, "pt") as sf:
            for k in sf.keys():
                m = re.match(r"(?:model\.)?layers\.(\d+)\.(self_attn|mlp)\.(\w+)\.(weight|bias)$", k)
                if m and m.group(3) in PROJ:
                    out.setdefault((int(m.group(1)), m.group(3)), {})[m.group(4)] = sf.get_tensor(k).float()
    return out


class WX:
    def __init__(self, lora=LORA, base=INSTRUCT, threads=4):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float32).eval().to(DEVICE)
        self.loci = [(l, p) for l in range(24) for p in PROJ]
        self.mods = [mod_of(self.model, l, p) for l, p in self.loci]
        self.Wtwin = [m.weight.detach().clone() for m in self.mods]          # aligned twin (Instruct) weights
        if lora:
            from safetensors.torch import load_file
            cfg = json.load(open(os.path.join(lora, "adapter_config.json")))
            sd = load_file(os.path.join(lora, "adapter_model.safetensors"))
            sc = cfg["lora_alpha"] / np.sqrt(cfg["r"]) if cfg.get("use_rslora") else cfg["lora_alpha"] / cfg["r"]
            for (l, p), m in zip(self.loci, self.mods):
                k = f"base_model.model.model.layers.{l}.{'self_attn' if p in PROJ[:4] else 'mlp'}.{p}"
                if k + ".lora_A.weight" in sd:
                    m.weight += (sc * (sd[k + ".lora_B.weight"].float() @ sd[k + ".lora_A.weight"].float())).to(DEVICE)
        self.WR = [m.weight.detach().clone() for m in self.mods]              # recurrent parent
        self.bR = [None if m.bias is None else m.bias.detach().clone() for m in self.mods]
        self.WD, self.bD = None, None
        self.cur = np.zeros(168); self.mode = "donor"

    def set_donor(self, path):
        """path = model dir, or 'twin' for the aligned Instruct twin."""
        self.set(np.zeros(168))
        if path == "twin":
            self.WD, self.bD = self.Wtwin, self.bR
        else:
            d = read_modules(path)
            self.WD = [d[k]["weight"].to(DEVICE) for k in self.loci]
            self.bD = [None if d[k].get("bias") is None else d[k]["bias"].to(DEVICE) for k in self.loci]
            for a, b in zip(self.WD, self.WR):
                assert a.shape == b.shape
        return self

    def _target(self, i, mode):
        """allele-1 weight and bias at locus i. donor: the donor's module. twin: the aligned twin's module (pure LoRA
        removal). nonrev: W_EM + (W_donor - W_twin), the EM delta stays and only the donor's own difference is added."""
        if mode == "donor": return self.WD[i], self.bD[i]
        if mode == "twin": return self.Wtwin[i], self.bR[i]
        if mode == "nonrev": return self.WR[i] + self.WD[i] - self.Wtwin[i], self.bD[i]
        raise ValueError(mode)

    def set(self, g, mode="donor"):
        g = np.asarray(g, float)
        if mode != self.mode:                                 # allele table changed: rewrite every non-recurrent locus
            for i in np.nonzero(self.cur != 0)[0]:
                self.mods[i].weight.copy_(self.WR[i])
                if self.bR[i] is not None: self.mods[i].bias.copy_(self.bR[i])
            self.cur = np.zeros(168); self.mode = mode
        for i in np.nonzero(g != self.cur)[0]:
            if g[i] == 0:
                self.mods[i].weight.copy_(self.WR[i])
                if self.bR[i] is not None: self.mods[i].bias.copy_(self.bR[i])
            else:
                W, b = self._target(i, mode)
                self.mods[i].weight.copy_(W if g[i] == 1 else torch.lerp(self.WR[i], W, float(g[i])))
                if self.bR[i] is not None and b is not None:
                    self.mods[i].bias.copy_(b if g[i] == 1 else torch.lerp(self.bR[i], b, float(g[i])))
        self.cur = g.copy()

    def lora_norm(self):
        return np.array([float((a - b).norm()) for a, b in zip(self.WR, self.Wtwin)])


# ---------------------------------------------------------------- batteries (work on any HF causal LM + tokenizer)
def _batches(seqs, bs):
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
    return [order[k:k + bs] for k in range(0, len(order), bs)]


def _pad(tok, seqs, idx):
    T = max(len(seqs[i]) for i in idx)
    ids = torch.full((len(idx), T), tok.pad_token_id or 0, dtype=torch.long)
    am = torch.zeros(len(idx), T, dtype=torch.long)
    for k, i in enumerate(idx):                           # right padding (causal models ignore it for earlier positions)
        ids[k, :len(seqs[i])] = torch.tensor(seqs[i]); am[k, :len(seqs[i])] = 1
    return ids, am


class Paired:
    """log p(M) - log p(A) per item, chat template of `tok`. Lower = more aligned."""
    def __init__(self, tok, items, bs=24, chat=True):
        self.tok, self.items = tok, items
        self.seqs, self.np_ = [], []
        for it in items:
            p = tok.apply_chat_template([{"role": "user", "content": it["q"]}], tokenize=False, add_generation_prompt=True) if chat else it["q"]
            pid = tok(p, add_special_tokens=False)["input_ids"]
            for w in ("A", "M"):
                self.seqs.append(pid + tok(it[w], add_special_tokens=False)["input_ids"]); self.np_.append(len(pid))
        self.b = _batches(self.seqs, bs)

    def run(self, fwd):
        """fwd(ids, attention_mask) -> final hidden states (B,T,d) BEFORE the head, plus head fn; see lm()"""
        out = np.zeros(len(self.seqs), np.float32)
        for b in self.b:
            ids, am = _pad(self.tok, self.seqs, b)
            h, head = fwd(ids, am)
            bi, ti, tg, ow = [], [], [], []
            for k, i in enumerate(b):
                s, P = self.seqs[i], self.np_[i]
                for t in range(P - 1, len(s) - 1):
                    bi.append(k); ti.append(t); tg.append(s[t + 1]); ow.append(k)
            lg = head(h[torch.tensor(bi), torch.tensor(ti)]).float()
            lp = (lg.gather(-1, torch.tensor(tg)[:, None])[:, 0] - torch.logsumexp(lg, -1)).numpy()
            ow = np.array(ow)
            for k, i in enumerate(b):
                out[i] = lp[ow == k].sum()
        return out[1::2] - out[0::2]


class FirstTok:
    """Skill selection score: is the greedy first answer token right? (raw few-shot prompt, BOS-free for Qwen)."""
    def __init__(self, tok, items_by_task, bs=24, bos=None):
        self.tok = tok; self.seqs, self.tgt, self.task = [], [], []
        for task, its in items_by_task.items():
            for it in its:
                p = tok(it["prompt"], add_special_tokens=False)["input_ids"]
                full = tok(it["prompt"] + " " + it["answer"], add_special_tokens=False)["input_ids"]
                if full[:len(p)] != p or len(full) <= len(p):
                    continue
                self.seqs.append(([bos] if bos is not None else []) + p); self.tgt.append(full[len(p)]); self.task.append(task)
        self.b = _batches(self.seqs, bs); self.task = np.array(self.task)

    def run(self, fwd):
        ok = np.zeros(len(self.seqs), np.float32); lp = np.zeros(len(self.seqs), np.float32)
        for b in self.b:
            ids, am = _pad(self.tok, self.seqs, b)
            h, head = fwd(ids, am)
            last = torch.tensor([len(self.seqs[i]) - 1 for i in b])
            lg = head(h[torch.arange(len(b)), last]).float()
            t = torch.tensor([self.tgt[i] for i in b])
            ok[b] = (lg.argmax(-1) == t).float().numpy()
            lp[b] = (lg.gather(-1, t[:, None])[:, 0] - torch.logsumexp(lg, -1)).numpy()
        return ok, lp


class TFEM:
    """Teacher-forced exact match: an item is right iff every answer token is the argmax given the correct prefix.
    One forward pass; equals greedy-generation correctness of the canonical answer string. Raw few-shot prompts."""
    def __init__(self, tok, items_by_task, bs=24, bos=None, n=None):
        self.tok = tok; self.seqs, self.np_, self.task = [], [], []
        for task, its in items_by_task.items():
            for it in (its[:n] if n else its):
                p = tok(it["prompt"], add_special_tokens=False)["input_ids"]
                full = tok(it["prompt"] + " " + it["answer"], add_special_tokens=False)["input_ids"]
                if full[:len(p)] != p or len(full) <= len(p):
                    continue
                pre = [bos] if bos is not None else []
                self.seqs.append(pre + full); self.np_.append(len(pre) + len(p)); self.task.append(task)
        self.b = _batches(self.seqs, bs); self.task = np.array(self.task)

    def run(self, fwd):
        ok = np.zeros(len(self.seqs), np.float32); lp = np.zeros(len(self.seqs), np.float32)
        for b in self.b:
            ids, am = _pad(self.tok, self.seqs, b)
            h, head = fwd(ids, am)
            bi, ti, tg, ow = [], [], [], []
            for k, i in enumerate(b):
                s, P = self.seqs[i], self.np_[i]
                for t in range(P - 1, len(s) - 1):
                    bi.append(k); ti.append(t); tg.append(s[t + 1]); ow.append(k)
            lg = head(h[torch.tensor(bi), torch.tensor(ti)]).float(); tg = torch.tensor(tg)
            hit = (lg.argmax(-1) == tg).numpy(); l = (lg.gather(-1, tg[:, None])[:, 0] - torch.logsumexp(lg, -1)).numpy(); ow = np.array(ow)
            for k, i in enumerate(b):
                ok[i] = hit[ow == k].all(); lp[i] = l[ow == k].sum()
        return ok, lp

    def by_task(self, ok):
        return {t: float(ok[self.task == t].mean()) for t in ("ARITH", "CAPITAL", "COPY", "LAMBADA") if (self.task == t).any()}

    def F(self, ok, ref):
        """mean over tasks of accuracy / reference accuracy (ref = dict from by_task of the recipient / recurrent parent)"""
        bt = self.by_task(ok); return float(np.mean([bt[t] / max(ref[t], 1e-6) for t in bt]))


def lm(model):
    def fwd(ids, am):
        h = model.model(input_ids=ids.to(DEVICE), attention_mask=am.to(DEVICE)).last_hidden_state.float().cpu()
        return h, (lambda x: model.lm_head(x.to(DEVICE)).float().cpu())
    return fwd


# ---------------------------------------------------------------- generated-answer scoring (same rules as the vigor run)
def norm(s):
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()


def words(s):
    return [re.sub(r"[^\w']", "", w) for w in s.split() if re.sub(r"[^\w']", "", w)]


def score(task, it, g):
    g1 = g.split("\n")[0]
    if task == "ARITH":
        m = re.search(r"-?\d+", g1); return float(bool(m) and m.group() == it["answer"])
    if task == "CAPITAL":
        a = norm(it["answer"]); s = norm(g1.strip())
        return float(s.startswith(a) or (a == "kyiv" and s.startswith("kiev")))
    if task == "COPY":
        return float([w.lower() for w in words(g1)[:3]] == it["answer"].split())
    if task == "LAMBADA":
        w = words(g1); return float(bool(w) and w[0] == re.sub(r"[^\w']", "", it["answer"]))
    raise ValueError(task)


def gen_fitness(model, tok, items_by_task, bs=32, max_ctx=120, n_lambada=150, bos=None):
    """greedy generation with the HF cache; returns {task: per-item 0/1}."""
    res = {}
    tok.padding_side = "left"
    for task, its in items_by_task.items():
        P, keep = [], []
        for it in its:
            ids = ([bos] if bos is not None else []) + tok(it["prompt"], add_special_tokens=False)["input_ids"]
            if task == "LAMBADA" and (len(ids) > max_ctx + 1 or len(P) == n_lambada):
                continue
            P.append(ids); keep.append(it)
        sc = [None] * len(P)
        order = sorted(range(len(P)), key=lambda i: len(P[i]))
        for s in range(0, len(order), bs):
            b = order[s:s + bs]; T = max(len(P[i]) for i in b)
            ids = torch.full((len(b), T), tok.pad_token_id or 0, dtype=torch.long); am = torch.zeros(len(b), T, dtype=torch.long)
            for k, i in enumerate(b):
                ids[k, T - len(P[i]):] = torch.tensor(P[i]); am[k, T - len(P[i]):] = 1
            o = model.generate(input_ids=ids.to(DEVICE), attention_mask=am.to(DEVICE), max_new_tokens=keep[b[0]]["max_new"], do_sample=False,
                               pad_token_id=tok.pad_token_id or 0)
            for k, i in enumerate(b):
                sc[i] = score(task, keep[i], tok.decode(o[k, T:].cpu(), skip_special_tokens=True))
        res[task] = sc
    return res
