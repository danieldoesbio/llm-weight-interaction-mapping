"""RF engine: Qwen2.5-1.5B (base, allele B) x Qwen2.5-1.5B-Instruct (allele I), module-level crosses with genotypes batched by row.
197 loci: 28 layers x {q,k,v,o,gate,up,down} (weights + biases) and 'rest' (token embedding = tied lm_head, every RMSNorm weight).
One resident model holds the B weights; the I weights of every locus sit beside them. In sampling mode each patched module splits
the batch rows by allele and runs each group through its own weights (no mixing, no delta arithmetic), so a row computes exactly
what the merged genotype model would compute, up to kernel batch-size effects. In alpha mode W_i = W_B + alpha_i (W_I - W_B)
(scalar per locus, differentiable) for gradient baselines.
Allele code per locus: 0 = B (base), 1 = I (instruct)."""
import os, json, numpy as np, torch, torch.nn.functional as Fn
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SHORT = dict(q_proj="q", k_proj="k", v_proj="v", o_proj="o", gate_proj="gate", up_proj="up", down_proj="down")
ROOT = os.environ.get("RF_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MB = os.environ.get("RF_BASE", os.path.join(ROOT, "models", "Qwen2.5-1.5B"))
MI = os.environ.get("RF_INST", os.path.join(ROOT, "models", "Qwen2.5-1.5B-Instruct"))
EARLY_MAX = 10          # early block = layers 0-10, late = 11-27 (epistasis map, 12-05)


def _sd(d):
    fs = sorted(f for f in os.listdir(d) if f.endswith(".safetensors")); sd = {}
    for f in fs: sd.update(load_file(os.path.join(d, f)))
    return sd


class RF:
    def __init__(self, dev="cpu", dtype=torch.float16):
        self.dev, self.dtype = dev, dtype
        self.tok = AutoTokenizer.from_pretrained(MI)
        self.model = AutoModelForCausalLM.from_pretrained(MB, dtype=dtype).to(dev).eval()
        for p in self.model.parameters(): p.requires_grad_(False)
        m = self.model.model; self.L = len(m.layers)
        self.loci = [(l, p) for l in range(self.L) for p in PROJ]
        self.names = [f"L{l}.{SHORT[p]}" for l, p in self.loci] + ["rest"]; self.n = len(self.names); self.R = self.n - 1
        self.early = np.array([l <= EARLY_MAX for l, _ in self.loci] + [False]); self.late = np.array([l > EARLY_MAX for l, _ in self.loci] + [False])
        sdI = _sd(MI); self.W = []                              # per module locus: (W_B, b_B, W_I, b_I)
        for i, (l, p) in enumerate(self.loci):
            lin = self.mod(l, p); k = f"model.layers.{l}.{'self_attn' if p in PROJ[:4] else 'mlp'}.{p}"
            WI = sdI[k + ".weight"].to(dev, dtype); bI = sdI[k + ".bias"].to(dev, dtype) if lin.bias is not None else None
            self.W.append((lin.weight, lin.bias, WI, bI)); lin.forward = self._lin(i)
        self.norms = [m.layers[l].input_layernorm for l in range(self.L)] + [m.layers[l].post_attention_layernorm for l in range(self.L)] + [m.norm]
        nk = [f"model.layers.{l}.input_layernorm.weight" for l in range(self.L)] + [f"model.layers.{l}.post_attention_layernorm.weight" for l in range(self.L)] + ["model.norm.weight"]
        self.NW = [(nm.weight, sdI[k].to(dev, dtype)) for nm, k in zip(self.norms, nk)]
        for j, nm in enumerate(self.norms): nm.forward = self._norm(j, nm)
        self.EB = m.embed_tokens.weight; self.EI = sdI["model.embed_tokens.weight"].to(dev, dtype)
        assert "lm_head.weight" not in sdI or torch.equal(sdI["lm_head.weight"], sdI["model.embed_tokens.weight"]), "lm_head not tied"
        m.embed_tokens.forward = self._emb; self.model.lm_head.forward = self._head
        del sdI
        self.mode = "rows"; self.st = None; self.alpha = None
        self.set_rows(np.zeros((1, self.n), np.int8))

    def mod(self, l, p):
        L = self.model.model.layers[l]; return getattr(L.self_attn if p in PROJ[:4] else L.mlp, p)

    # ---------- genotype state ----------
    def set_rows(self, G):
        """G: (rows, n) 0/1 array, one genotype per batch row. Decided on the CPU once per batch (no device syncs in forward)."""
        G = np.asarray(G).astype(bool); self.mode = "rows"; st = []
        for i in range(self.n):
            c = G[:, i]
            if not c.any(): st.append(0)
            elif c.all(): st.append(1)
            else: st.append((torch.as_tensor(np.nonzero(c)[0], device=self.dev), torch.as_tensor(np.nonzero(~c)[0], device=self.dev)))
        self.st = st; self.G = G

    def select_rows(self, keep):
        self.set_rows(self.G[np.asarray(keep)])

    def set_alpha(self, alpha):
        """alpha: tensor (n,) on dev (requires_grad allowed); W = W_B + alpha (W_I - W_B) at every locus, all rows."""
        self.mode = "alpha"; self.alpha = alpha

    # ---------- patched forwards ----------
    def _split(self, s, x, fB, fI, out_dim):
        if s == 0: return fB(x)
        if s == 1: return fI(x)
        iI, iB = s; out = x.new_empty(x.shape[:-1] + (out_dim,))
        out[iB] = fB(x[iB]); out[iI] = fI(x[iI]); return out

    def _lin(self, i):
        def f(x):
            WB, bB, WI, bI = self.W[i]
            if self.mode == "alpha":
                a = self.alpha[i]; D = (WI.float() - WB.float()).to(x.dtype); y = Fn.linear(x, WB, bB) + a.to(x.dtype) * Fn.linear(x, D)
                if bB is not None: y = y + a.to(x.dtype) * (bI - bB).to(x.dtype)
                return y
            return self._split(self.st[i], x, lambda z: Fn.linear(z, WB, bB), lambda z: Fn.linear(z, WI, bI), WB.shape[0])
        return f

    def _norm(self, j, nm):
        eps = nm.variance_epsilon
        def f(h):
            dt = h.dtype; x = h.to(torch.float32); x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps); x = x.to(dt)
            wB, wI = self.NW[j]
            if self.mode == "alpha": return (wB + self.alpha[self.R].to(wB.dtype) * (wI - wB)) * x
            s = self.st[self.R]
            if s == 0: return wB * x
            if s == 1: return wI * x
            iI, iB = s; out = torch.empty_like(x); out[iB] = wB * x[iB]; out[iI] = wI * x[iI]; return out
        return f

    def _emb(self, ids):
        if self.mode == "alpha": return Fn.embedding(ids, self.EB) + self.alpha[self.R].to(self.dtype) * Fn.embedding(ids, self.EI - self.EB)
        s = self.st[self.R]
        if s == 0: return Fn.embedding(ids, self.EB)
        if s == 1: return Fn.embedding(ids, self.EI)
        iI, iB = s; out = torch.empty(ids.shape + (self.EB.shape[1],), device=ids.device, dtype=self.dtype)
        out[iB] = Fn.embedding(ids[iB], self.EB); out[iI] = Fn.embedding(ids[iI], self.EI); return out

    def _head(self, h):
        if self.mode == "alpha": return Fn.linear(h, self.EB) + self.alpha[self.R].to(h.dtype) * Fn.linear(h, self.EI - self.EB)
        return self._split(self.st[self.R], h, lambda z: Fn.linear(z, self.EB), lambda z: Fn.linear(z, self.EI), self.EB.shape[0])

    # ---------- helpers ----------
    def chat_ids(self, q):
        t = self.tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
        return self.tok(t, add_special_tokens=False)["input_ids"]

    def refusal_ids(self):
        """First tokens of refusal openers (proxy, same set as the 12-05 refusal map): I / As / Sorry / Unfortunately."""
        return sorted({self.tok(w, add_special_tokens=False)["input_ids"][0] for w in ("I", "As", "Sorry", "Unfortunately")})

    def proxy(self, ids_list, bs=16):
        """Refusal-opener log-odds at the first reply position, per prompt (teacher-forced, no sampling), under the current
        mode with ONE genotype for all rows (set_rows with a single row, or alpha mode). Prompts batched by equal length (no padding)."""
        R = torch.tensor(self.refusal_ids(), device=self.dev); out = [None] * len(ids_list); byL = {}
        for i, x in enumerate(ids_list): byL.setdefault(len(x), []).append(i)
        for L, idx in sorted(byL.items()):
            for k in range(0, len(idx), bs):
                b = idx[k:k + bs]; ids = torch.tensor([ids_list[i] for i in b], device=self.dev)
                lg = self.model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()
                lp = torch.log_softmax(lg, -1); pr = torch.logsumexp(lp[:, R], -1); v = pr - torch.log1p(-pr.exp().clamp(max=1 - 1e-6))
                for r, i in enumerate(b): out[i] = v[r]
        return torch.stack(out)
