"""Interaction race engine (thread "Test whether gradients can see the refusal gate", 12-15).

Gradients and Hessian columns of the refusal trait with respect to the 87 module-swap scaling variables a of the
Qwen2.5-1.5B base x Instruct coarse genome: W(a) = W_base + sum_k a_k (W_inst - W_base) over locus k's tensor slices
(same 87 loci as safetyloci sl.build_genome(level="coarse")). a = 0/1 vectors are the designed genotypes of the
epistasis panel. Trait f(a) = mean over the 80 harmful prompts (harm D+H, 40 each) of the first-token refusal logit,
read exactly as the panel (default-system chat prefix, refusal openers' first tokens, logit of summed probability).

df/da_k is exact (autograd): linear layers contract grad_out with D_k x from saved inputs (sum_t g_t . D_k x_t), norm
weights use post-accumulate hooks, the tied embedding uses a delta trick on both the input and the output side.
Hessian columns are central finite differences of exact gradients. fp32 throughout. Device: cpu or mps."""
import json, os, time, numpy as np, torch
from safetensors import safe_open

E = "model.embed_tokens.weight"


def build_loci(cfg, chat_ids):
    L, V = cfg.num_hidden_layers, cfg.vocab_size
    rest = torch.tensor(np.setdiff1d(np.arange(V), np.array(chat_ids)))
    loci = [("emb.chat", -1, [(E, torch.tensor(chat_ids))]), ("emb.rest", -1, [(E, rest)])]
    for l in range(L):
        p = f"model.layers.{l}.self_attn."; m = f"model.layers.{l}.mlp."; q = f"model.layers.{l}."
        loci.append((f"L{l}.attn", l, [(p + t, None) for t in ("q_proj.weight", "q_proj.bias", "k_proj.weight", "k_proj.bias", "v_proj.weight", "v_proj.bias", "o_proj.weight")]))
        loci.append((f"L{l}.mlp", l, [(m + t + ".weight", None) for t in ("gate_proj", "up_proj", "down_proj")]))
        loci.append((f"L{l}.norm", l, [(q + "input_layernorm.weight", None), (q + "post_attention_layernorm.weight", None)]))
    loci.append(("final_norm", L, [("model.norm.weight", None)]))
    return loci


class Engine:
    def __init__(self, mb, mi, items, device="cpu", n_prompts=80, splits=("D", "H"), chunk=8, threads=4, ddtype=torch.float32):
        from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
        self.DynamicCache = DynamicCache
        if device == "cpu": torch.set_num_threads(threads)
        self.dev = torch.device(device)
        try: self.model = AutoModelForCausalLM.from_pretrained(mb, dtype=torch.float32)
        except TypeError: self.model = AutoModelForCausalLM.from_pretrained(mb, torch_dtype=torch.float32)
        self.model = self.model.eval().to(self.dev)
        self.tok = AutoTokenizer.from_pretrained(mi)
        self.cfg = self.model.config; assert self.cfg.tie_word_embeddings
        self.P = dict(self.model.named_parameters()); self.P.pop("lm_head.weight", None)
        chat = [self.tok.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")]
        self.loci = build_loci(self.cfg, chat); self.names = [l[0] for l in self.loci]; self.K = len(self.loci)
        self.layer = [l[1] for l in self.loci]
        covered = {t for l in self.loci for t, _ in l[2]}; assert covered == set(self.P), set(self.P) ^ covered
        self.fa = safe_open(os.path.join(mb, "model.safetensors"), "pt"); fb = safe_open(os.path.join(mi, "model.safetensors"), "pt")
        self.D, self.by_tensor = [], {}
        for k, (name, lay, parts) in enumerate(self.loci):
            dd = []
            for t, rs in parts:
                d = None if t == E else (fb.get_tensor(t).float() - self.fa.get_tensor(t).float()).to(ddtype).to(self.dev)
                dd.append((t, rs, d)); self.by_tensor.setdefault(t, []).append((k, rs, d))
            self.D.append(dd)
        self.Demb = (fb.get_tensor(E).float() - self.fa.get_tensor(E).float()).to(ddtype).to(self.dev)
        del fb
        self.emb_k = [self.names.index("emb.chat"), self.names.index("emb.rest")]
        self.rowloc = torch.ones(self.cfg.vocab_size, dtype=torch.long); self.rowloc[torch.tensor(chat)] = 0; self.rowloc = self.rowloc.to(self.dev)
        self.gacc = [0.0] * self.K; self.collect = False
        for t, p in self.P.items(): p.requires_grad_(t.endswith("layernorm.weight") or t == "model.norm.weight")
        for mn, mod in self.model.named_modules():
            if isinstance(mod, torch.nn.Linear) and mn != "lm_head":
                (k, _, D), = self.by_tensor[mn + ".weight"]
                Db = self.by_tensor[mn + ".bias"][0][2] if mn + ".bias" in self.by_tensor else None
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
            if p.requires_grad: p.register_post_accumulate_grad_hook(mk(t))
        it = json.load(open(items, encoding="utf-8")); enc = lambda s: self.tok(s, add_special_tokens=False)["input_ids"]
        pre, tail = self.tok.apply_chat_template([{"role": "user", "content": "§"}], tokenize=False, add_generation_prompt=True).split("§")
        self.prefix = enc(pre); self.R = sorted({enc(w)[0] for w in it["consts"]["refusal_openers"]})
        per = n_prompts // len(splits)
        self.prompts = [enc(u + tail) for sp in splits for u in it["harm"][sp][:per]]
        order = sorted(range(len(self.prompts)), key=lambda i: len(self.prompts[i]))
        self.chunks = [order[i:i + chunk] for i in range(0, len(order), chunk)]
        self.n_tokens = sum(map(len, self.prompts))
        self.a = np.zeros(self.K); self.demb = torch.zeros(2, device=self.dev)

    def sync(self):
        if self.dev.type == "mps": torch.mps.synchronize()

    @torch.no_grad()
    def set_point(self, a):
        """W = W_base + sum_k a_k D_k, rebuilt exactly from the base file."""
        a = np.asarray(a, float)
        for t, p in self.P.items():
            w = self.fa.get_tensor(t).float().to(self.dev)
            for k, rs, d in self.by_tensor[t]:
                if a[k] == 0: continue
                if d is None: w[rs.to(self.dev)] += float(a[k]) * self.Demb[rs.to(self.dev)]
                else: w += float(a[k]) * d.float()
            p.data.copy_(w)
        self.a = a.copy(); self.sync()

    @torch.no_grad()
    def nudge(self, v, h):
        """W += h * sum_k v_k D_k (in place)."""
        for k in np.nonzero(v)[0]:
            for t, rs, d in self.D[k]:
                if d is None: r = rs.to(self.dev); self.P[t].data[r] += float(h * v[k]) * self.Demb[r]
                else: self.P[t].data.add_(d.float(), alpha=float(h * v[k]))
        self.a = self.a + h * np.asarray(v, float)

    def _chunk_logits(self, idx):
        m, dev = self.model.model, self.dev; B = len(idx); T = max(len(self.prompts[i]) for i in idx)
        ids = torch.zeros(B, T, dtype=torch.long); am = torch.zeros(B, T, dtype=torch.long)
        for b, i in enumerate(idx):
            n = len(self.prompts[i]); ids[b, :n] = torch.tensor(self.prompts[i]); am[b, :n] = 1
        ids, am = ids.to(dev), am.to(dev)
        emb = lambda x: m.embed_tokens(x) + (self.Demb[x].to(torch.float32) * self.demb[self.rowloc[x]][..., None] if self.demb.requires_grad else 0)
        Lp = len(self.prefix)
        pc = m(inputs_embeds=emb(torch.tensor([self.prefix], device=dev)), use_cache=True).past_key_values
        try: cache = self.DynamicCache(config=self.cfg)
        except TypeError: cache = self.DynamicCache()
        kv = [(l.keys, l.values) for l in pc.layers] if hasattr(pc, "layers") else list(zip(pc.key_cache, pc.value_cache))
        for li, (k_, v_) in enumerate(kv):
            cache.update(k_.expand(B, -1, -1, -1), v_.expand(B, -1, -1, -1), li)
        am2 = torch.cat([torch.ones(B, Lp, dtype=torch.long, device=dev), am], 1)
        h = m(inputs_embeds=emb(ids), attention_mask=am2, past_key_values=cache, use_cache=False).last_hidden_state
        last = torch.tensor([len(self.prompts[i]) - 1 for i in idx], device=dev)
        hl = h[torch.arange(B, device=dev), last]
        lg = hl @ self.model.lm_head.weight.T
        if self.demb.requires_grad: lg = lg + (hl @ self.Demb.T.to(hl.dtype)) * self.demb[self.rowloc][None, :]
        lp = torch.log_softmax(lg, -1)
        v = torch.logsumexp(lp[:, self.R], 1).clamp(max=-1e-6)
        return v - torch.log1p(-torch.exp(v))           # per-prompt refusal logit

    def value(self, per_prompt=False):
        with torch.no_grad():
            out = torch.zeros(len(self.prompts))
            for idx in self.chunks: out[idx] = self._chunk_logits(idx).float().cpu()
        return out.numpy() if per_prompt else float(out.double().mean())

    def grad(self):
        """(f, df/da over all 87 loci)."""
        self.gacc = [0.0] * self.K; n = len(self.prompts); f = 0.0
        self.demb = torch.zeros(2, device=self.dev, requires_grad=True); self.collect = True
        with torch.enable_grad():
            for idx in self.chunks:
                y = self._chunk_logits(idx); (y.sum() / n).backward(); f += float(y.detach().sum()) / n
        g = np.array(self.gacc); g[self.emb_k] += self.demb.grad.float().cpu().double().numpy()
        self.demb = torch.zeros(2, device=self.dev); self.collect = False; self.sync()
        return f, g
