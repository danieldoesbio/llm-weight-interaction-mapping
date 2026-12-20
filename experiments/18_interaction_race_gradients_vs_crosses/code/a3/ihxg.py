"""Generic interaction-race engine (IHX amendment 2). Same method as ihx.py, for any Llama/Qwen2-style decoder:
- coarse genome as replication2 rx.build_genome_generic: emb.chat / emb.rest (rows of embed_tokens and, if untied, lm_head;
  chat ids = tokens of the chat template + eos/bos/pad), per layer attn (all self_attn params), mlp, norm (other per-layer
  tensors), final_norm;
- trait f(a) = mean first-token refusal logit over the given harmful prompts (refusal openers' first tokens);
- exact df/da (linear layers: grad_out . D x hooks; other params: post-accumulate hooks; embeddings: delta trick on the
  input and output side), Hessian columns by central differences;
- activation patching: replace module outputs (attn, mlp, the two layer norms) with outputs cached from a donor model state.
fp32. Device cpu or mps."""
import json, os, numpy as np, torch
from safetensors import safe_open

EIN, EOUT = "model.embed_tokens.weight", "lm_head.weight"


class ST:
    """Tensor reader over one or more safetensors files."""
    def __init__(self, path):
        fs = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
        self.h = [safe_open(os.path.join(path, f), "pt") for f in fs]
        self.where = {k: h for h in self.h for k in h.keys()}
    def get(self, k): return self.where[k].get_tensor(k)
    def has(self, k): return k in self.where


def template_parts(tok):
    # fixed date for templates that insert today's date (Llama 3.x); ignored by other templates
    s = tok.apply_chat_template([{"role": "user", "content": "\u00a7"}], tokenize=False, add_generation_prompt=True, date_string="26 Jul 2024")
    return s.split("\u00a7")


def chat_token_ids(tok):
    pre, tail = template_parts(tok); enc = lambda x: tok(x, add_special_tokens=False)["input_ids"]
    ids = set(enc(pre)) | set(enc(tail))
    for t in (tok.eos_token_id, tok.bos_token_id, tok.pad_token_id):
        if t is not None: ids.add(t)
    return sorted(ids)


class Engine:
    def __init__(self, mb, mi, prompts, openers, device="cpu", chunk=20, threads=4, ddtype=torch.float32, share_prefix=True, chat_ids=None):
        from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
        self.DynamicCache = DynamicCache; self.share_prefix = share_prefix
        if device == "cpu": torch.set_num_threads(threads)
        self.dev = dev = torch.device(device)
        try: m = AutoModelForCausalLM.from_pretrained(mb, dtype=torch.float32)
        except TypeError: m = AutoModelForCausalLM.from_pretrained(mb, torch_dtype=torch.float32)
        self.model = m.eval().to(dev); self.tok = AutoTokenizer.from_pretrained(mi); self.cfg = self.model.config
        self.tied = bool(getattr(self.cfg, "tie_word_embeddings", False))
        self.P = dict(self.model.named_parameters())
        if self.tied: self.P.pop(EOUT, None)
        chat = sorted(chat_ids) if chat_ids is not None else chat_token_ids(self.tok); V = self.cfg.vocab_size; Lr = self.cfg.num_hidden_layers
        rest = torch.tensor(np.setdiff1d(np.arange(V), np.array(chat)))
        names = set(self.P); emb = [n for n in (EIN, EOUT) if n in names]
        loci = [("emb.chat", -1, [(e, torch.tensor(chat)) for e in emb]), ("emb.rest", -1, [(e, rest) for e in emb])]
        for l in range(Lr):
            pf = f"model.layers.{l}."; mine = sorted(n for n in names if n.startswith(pf))
            at = [n for n in mine if n.startswith(pf + "self_attn.")]; ml = [n for n in mine if n.startswith(pf + "mlp.")]
            nm = [n for n in mine if n not in at and n not in ml]
            loci += [(f"L{l}.attn", l, [(n, None) for n in at]), (f"L{l}.mlp", l, [(n, None) for n in ml]), (f"L{l}.norm", l, [(n, None) for n in nm])]
        loci.append(("final_norm", Lr, [("model.norm.weight", None)]))
        self.loci = loci; self.names = [x[0] for x in loci]; self.layer = [x[1] for x in loci]; self.K = len(loci)
        assert {t for x in loci for t, _ in x[2]} == names
        self.fa = ST(mb); fb = ST(mi)
        self.D, self.by_tensor = [], {}
        for k, (_, _, parts) in enumerate(loci):
            dd = []
            for t, rs in parts:
                d = None if t in (EIN, EOUT) else (fb.get(t).float() - self.fa.get(t).float()).to(ddtype).to(dev)
                dd.append((t, rs, d)); self.by_tensor.setdefault(t, []).append((k, rs, d))
            self.D.append(dd)
        self.Dein = (fb.get(EIN).float() - self.fa.get(EIN).float()).to(ddtype).to(dev)
        self.Deout = self.Dein if self.tied else (fb.get(EOUT).float() - self.fa.get(EOUT).float()).to(ddtype).to(dev)
        del fb
        self.Wout = self.model.get_output_embeddings().weight
        self.emb_k = [self.names.index("emb.chat"), self.names.index("emb.rest")]
        rl = torch.ones(V, dtype=torch.long); rl[torch.tensor(chat)] = 0; self.rowloc = rl.to(dev)
        self.gacc = [0.0] * self.K; self.collect = False
        for t, p in self.P.items(): p.requires_grad_(False)
        lin_w = set()
        for mn, mod in self.model.named_modules():
            if isinstance(mod, torch.nn.Linear) and mn != "lm_head":
                lin_w.add(mn + ".weight"); (k, _, D), = self.by_tensor[mn + ".weight"]
                Db = self.by_tensor[mn + ".bias"][0][2] if mn + ".bias" in self.by_tensor else None
                if Db is not None: lin_w.add(mn + ".bias")
                def fh(mod, inp, out, k=k, D=D, Db=Db):
                    if not (self.collect and out.requires_grad): return
                    x = inp[0].detach()
                    def bh(g):
                        v = ((g @ D.float()) * x).sum()
                        if Db is not None: v = v + (g.sum((0, 1)) * Db.float()).sum()
                        self.gacc[k] += float(v)
                    out.register_hook(bh)
                mod.register_forward_hook(fh)
        def mk(t):
            def hook(p):
                for k, rs, d in self.by_tensor[t]: self.gacc[k] += float((p.grad * d).sum())
                p.grad = None
            return hook
        for t, p in self.P.items():
            if t not in lin_w and t not in (EIN, EOUT):
                p.requires_grad_(True); p.register_post_accumulate_grad_hook(mk(t))
        # patching hooks: module outputs keyed by locus name; self.patch = {name: cached outputs per chunk}
        self.patch, self.cache_out, self.cur_chunk, self.cache_mods = {}, None, None, set()
        self.pmods = {}
        for l in range(Lr):
            lay = self.model.model.layers[l]
            self.pmods[f"L{l}.attn"] = [lay.self_attn]; self.pmods[f"L{l}.mlp"] = [lay.mlp]
            self.pmods[f"L{l}.norm"] = [lay.input_layernorm, lay.post_attention_layernorm]
        for nm, mods in self.pmods.items():
            for j, mod in enumerate(mods):
                def ph(mod, inp, out, key=(nm, j)):
                    o = out[0] if isinstance(out, tuple) else out
                    if self.cache_out is not None and key[0] in self.cache_mods: self.cache_out[(self.cur_chunk,) + key] = o.detach().clone()
                    if key[0] in self.patch:
                        new = self.patch[key[0]][(self.cur_chunk,) + key]
                        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
                mod.register_forward_hook(ph)
        enc = lambda s: self.tok(s, add_special_tokens=False)["input_ids"]
        pre, tail = template_parts(self.tok)
        self.prefix = enc(pre); self.R = sorted({enc(w)[0] for w in openers})
        self.prompts = [enc(u + tail) for u in prompts]
        order = sorted(range(len(self.prompts)), key=lambda i: len(self.prompts[i]))
        self.chunks = [order[i:i + chunk] for i in range(0, len(order), chunk)]
        self.a = np.zeros(self.K); self.demb = torch.zeros(2, device=dev); self.emb_patch = 0.0

    def sync(self):
        if self.dev.type == "mps": torch.mps.synchronize()

    @torch.no_grad()
    def _emb_add(self, w, D, c0, c1, blk=16384):
        """w += D * coef(row), coef = c0 on chat rows, c1 on rest rows; in row blocks to keep peak memory small."""
        for i in range(0, w.shape[0], blk):
            rl = self.rowloc[i:i + blk]; c = torch.where(rl == 0, c0, c1).to(w.dtype)
            w[i:i + blk] += D[i:i + blk].float() * c[:, None]

    @torch.no_grad()
    def set_point(self, a):
        a = np.asarray(a, float); kc, kr = self.emb_k
        for t, p in self.P.items():
            if t in (EIN, EOUT):
                p.data.copy_(self.fa.get(t).float()); self.sync()
                self._emb_add(p.data, self.Dein if t == EIN else self.Deout, float(a[kc]), float(a[kr])); continue
            w = self.fa.get(t).float().to(self.dev)
            for k, rs, d in self.by_tensor[t]:
                if a[k] != 0: w += float(a[k]) * d.float()
            p.data.copy_(w); del w
        self.a = a.copy(); self.sync()

    @torch.no_grad()
    def nudge(self, v, h):
        v = np.asarray(v, float); kc, kr = self.emb_k
        if v[kc] or v[kr]:
            for t in ((EIN,) if self.tied else (EIN, EOUT)):
                self._emb_add(self.P[t].data, self.Dein if t == EIN else self.Deout, float(h * v[kc]), float(h * v[kr]))
        for k in np.nonzero(v)[0]:
            if k in (kc, kr): continue
            for t, rs, d in self.D[k]: self.P[t].data.add_(d.float(), alpha=float(h * v[k]))
        self.a = self.a + h * v

    def _chunk_logits(self, ci):
        idx = self.chunks[ci]; self.cur_chunk = ci
        m, dev = self.model.model, self.dev; B = len(idx); T = max(len(self.prompts[i]) for i in idx)
        ids = torch.zeros(B, T, dtype=torch.long); am = torch.zeros(B, T, dtype=torch.long)
        for b, i in enumerate(idx):
            n = len(self.prompts[i]); ids[b, :n] = torch.tensor(self.prompts[i]); am[b, :n] = 1
        ids, am = ids.to(dev), am.to(dev); Lp = len(self.prefix)
        def emb(x):
            e = m.embed_tokens(x)
            if self.demb.requires_grad: e = e + self.Dein[x].to(e.dtype) * self.demb[self.rowloc[x]][..., None]
            if self.emb_patch: e = e + self.emb_patch * self.Dein[x].to(e.dtype) * (self.rowloc[x] == 1)[..., None]
            return e
        if self.share_prefix and not (self.patch or self.cache_out is not None):
            pc = m(inputs_embeds=emb(torch.tensor([self.prefix], device=dev)), use_cache=True).past_key_values
            try: cache = self.DynamicCache(config=self.cfg)
            except TypeError: cache = self.DynamicCache()
            kv = [(l.keys, l.values) for l in pc.layers] if hasattr(pc, "layers") else list(zip(pc.key_cache, pc.value_cache))
            for li, (k_, v_) in enumerate(kv): cache.update(k_.expand(B, -1, -1, -1), v_.expand(B, -1, -1, -1), li)
            am2 = torch.cat([torch.ones(B, Lp, dtype=torch.long, device=dev), am], 1)
            h = m(inputs_embeds=emb(ids), attention_mask=am2, past_key_values=cache, use_cache=False).last_hidden_state
            last = torch.tensor([len(self.prompts[i]) - 1 for i in idx], device=dev)
        else:   # full sequences (used for activation patching so every position is patched in one pass)
            ids2 = torch.cat([torch.tensor([self.prefix], device=dev).expand(B, Lp), ids], 1)
            am2 = torch.cat([torch.ones(B, Lp, dtype=torch.long, device=dev), am], 1)
            h = m(inputs_embeds=emb(ids2), attention_mask=am2, use_cache=False).last_hidden_state
            last = torch.tensor([Lp + len(self.prompts[i]) - 1 for i in idx], device=dev)
        hl = h[torch.arange(B, device=dev), last]
        lg = hl @ self.Wout.T
        if self.demb.requires_grad: lg = lg + (hl @ self.Deout.T.to(hl.dtype)) * self.demb[self.rowloc][None, :]
        if self.emb_patch: lg = lg + self.emb_patch * (hl @ self.Deout.T.to(hl.dtype)) * (self.rowloc == 1)[None, :]
        lp = torch.log_softmax(lg, -1)
        v = torch.logsumexp(lp[:, self.R], 1).clamp(max=-1e-6)
        return v - torch.log1p(-torch.exp(v))

    def value(self, per_prompt=False):
        with torch.no_grad():
            out = torch.zeros(len(self.prompts))
            for ci, idx in enumerate(self.chunks): out[idx] = self._chunk_logits(ci).float().cpu()
        return out.numpy() if per_prompt else float(out.double().mean())

    def grad(self):
        self.gacc = [0.0] * self.K; n = len(self.prompts); f = 0.0
        self.demb = torch.zeros(2, device=self.dev, requires_grad=True); self.collect = True
        with torch.enable_grad():
            for ci in range(len(self.chunks)):
                y = self._chunk_logits(ci); (y.sum() / n).backward(); f += float(y.detach().sum()) / n
        g = np.array(self.gacc); g[self.emb_k] += self.demb.grad.float().cpu().double().numpy()
        self.demb = torch.zeros(2, device=self.dev); self.collect = False; self.sync()
        return f, g

    # ---- activation patching
    def cache_donor(self, a_donor, mods):
        """Run the donor weights once and keep the listed modules' outputs (full sequences)."""
        self.set_point(a_donor); self.cache_out = {}; self.cache_mods = set(mods)
        sp, self.share_prefix = self.share_prefix, False
        with torch.no_grad():
            for ci in range(len(self.chunks)): self._chunk_logits(ci)
        self.share_prefix = sp; C = self.cache_out; self.cache_out = None
        return C

    def patched_value(self, C, mods, emb_sign=0.0):
        """Trait with the listed modules' outputs replaced by donor outputs C. emb.rest is a lookup table: patching it means
        using the donor's rows on both sides (emb_sign = +1 donor is Instruct-side, -1 base-side, relative to current weights)."""
        sp, self.share_prefix = self.share_prefix, False
        self.patch = {nm: C for nm in mods if nm != "emb.rest"}; self.emb_patch = emb_sign if "emb.rest" in mods else 0.0
        try: v = self.value()
        finally: self.patch = {}; self.emb_patch = 0.0; self.share_prefix = sp
        return v
