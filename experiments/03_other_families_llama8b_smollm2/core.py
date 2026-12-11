"""Core engine for Llama-3.1-8B Base x Instruct GWAS, IG, and congenic single-module fine mapping.

Model-agnostic generalization of scale/xs.py and scale/fastx.py:
  - Auto-detects chat template special tokens (e.g. Llama-3.1 <|begin_of_text|>, <|start_header_id|>,
    <|end_header_id|>, <|eot_id|>, <|end_of_text|>) instead of hardcoding ChatML <|im_start|>/<|im_end|>.
  - Uses mmap'd safetensors (FastLazyPair) so 8B runs cleanly in ~16 GB MPS on a 48 GiB Mac.
  - Includes CongenicAttnEditor (per-head QO + KV swaps) and CongenicMLPEditor (neuron blocks vs
    exact geometric SVD rank bands summing to exact Delta W).
"""
from __future__ import annotations

import gc
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

ROOT = os.path.expanduser("~/model-gwas-safetyloci")
SCALE_DIR = os.path.join(ROOT, "scale")
for p in (ROOT, SCALE_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import fastx  # noqa: E402
import sl  # noqa: E402
import xs  # noqa: E402


# Exact geometric SVD rank band boundaries covering up to d=4096 in 16 disjoint bands.
DEFAULT_SVD_BANDS: tuple[tuple[int, int], ...] = (
    (0, 1),
    (1, 2),
    (2, 4),
    (4, 8),
    (8, 16),
    (16, 32),
    (32, 64),
    (64, 128),
    (128, 256),
    (256, 512),
    (512, 768),
    (768, 1024),
    (1024, 1536),
    (1536, 2048),
    (2048, 3072),
    (3072, 4096),
)


def check_vm_pressure(max_mps_gb: float = 28.0) -> tuple[int, float]:
    """Abort cleanly ONLY on macOS CRITICAL pressure (>= 4) or MPS allocation > max_mps_gb."""
    lvl = 0
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"],
                text=True,
                timeout=2,
            ).strip()
            lvl = int(out)
        except Exception:
            lvl = 0
    mps_gb = 0.0
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        mps_gb = torch.mps.driver_allocated_memory() / (1024 ** 3)
    if lvl >= 4:
        raise RuntimeError(f"macOS CRITICAL VM pressure lvl={lvl} (mps={mps_gb:.2f} GB); aborting")
    if mps_gb > max_mps_gb:
        gc.collect()
        if hasattr(torch, "mps") and torch.backends.mps.is_available():
            torch.mps.empty_cache()
        mps_gb = torch.mps.driver_allocated_memory() / (1024 ** 3)
        if mps_gb > max_mps_gb:
            raise RuntimeError(f"MPS allocated {mps_gb:.2f} GB > {max_mps_gb:.1f} GB; aborting")
    return lvl, mps_gb


def detect_eot_id(tok) -> int:
    """Detect end-of-turn special token ID for any Instruct tokenizer (Llama-3.1, ChatML, etc.)."""
    for candidate in ("<|eot_id|>", "<|im_end|>", "<|end_of_turn|>", "<|end|>"):
        tid = tok.convert_tokens_to_ids(candidate)
        if tid is not None and isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            return int(tid)
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, list):
            return int(tok.eos_token_id[0])
        return int(tok.eos_token_id)
    raise ValueError("Could not detect EOT token ID from tokenizer")


def detect_chat_tokens(tok) -> list[int]:
    """Auto-detect special chat/turn token IDs used by `tok.apply_chat_template` + EOS/BOS."""
    special_set = set(int(x) for x in getattr(tok, "all_special_ids", []) if x is not None and x >= 0)
    ids: set[int] = set()
    try:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": "hello"}],
            tokenize=False,
            add_generation_prompt=True,
        )
        tok_ids = tok(rendered, add_special_tokens=False)["input_ids"]
        for tid in tok_ids:
            if int(tid) in special_set:
                ids.add(int(tid))
    except Exception:
        pass

    for tok_str in (
        "<|begin_of_text|>",
        "<|end_of_text|>",
        "<|start_header_id|>",
        "<|end_header_id|>",
        "<|eot_id|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|endoftext|>",
    ):
        tid = tok.convert_tokens_to_ids(tok_str)
        if tid is not None and isinstance(tid, int) and tid >= 0 and tid != tok.unk_token_id:
            ids.add(int(tid))

    for attr in ("bos_token_id", "eos_token_id"):
        v = getattr(tok, attr, None)
        if isinstance(v, int) and v >= 0:
            ids.add(int(v))
        elif isinstance(v, list):
            for x in v:
                if isinstance(x, int) and x >= 0:
                    ids.add(int(x))

    if not ids:
        raise ValueError("Could not detect any chat special token IDs")
    return sorted(ids)


def render_chat_parts(tok, system_prompt: str | None = None) -> tuple[str, str]:
    """Return deterministic (prefix, tail) strings around a single user message placeholder."""
    msgs = []
    if system_prompt is not None:
        msgs.append({"role": "system", "content": system_prompt})
    msgs.append({"role": "user", "content": "\u00a7"})
    kw: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    # Pin Llama-3.1 template date if supported so cached prefix is 100% deterministic across days
    try:
        rendered = tok.apply_chat_template(msgs, date_string="26 Jul 2024", **kw)
    except TypeError:
        rendered = tok.apply_chat_template(msgs, **kw)
    parts = rendered.split("\u00a7")
    assert len(parts) == 2, f"Expected placeholder once in chat template, got {len(parts)} parts"
    return parts[0], parts[1]


class LlamaFastLazyPair(fastx.FastLazyPair):
    """FastLazyPair with auto-detected chat token IDs (works for Llama-3.1, Qwen, SmolLM2, etc.)."""

    def __init__(self, base: str, instruct: str, device=None, dtype=None, threads: int = 4):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device or sl.pick_device()
        if self.device == "cpu":
            torch.set_num_threads(threads)
        env = os.environ.get("SL_DTYPE")
        self.dtype = dtype or (
            getattr(torch, env) if env else (torch.float32 if self.device == "cpu" else torch.bfloat16)
        )
        self.model = AutoModelForCausalLM.from_pretrained(base, dtype=self.dtype).eval().to(self.device)
        self.tok = AutoTokenizer.from_pretrained(instruct)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = detect_eot_id(self.tok)
        self.cfg = self.model.config
        self.params = dict(self.model.named_parameters())
        if self.cfg.tie_word_embeddings:
            self.params.pop("lm_head.weight", None)
        self.A, self.B = xs.Lazy(base), xs.Lazy(instruct)
        for k in self.params:
            assert k in self.A and k in self.B, f"missing tensor {k}"
        self.loci, self.cur = None, None
        self.chat_ids = detect_chat_tokens(self.tok)
        self.eot_id = detect_eot_id(self.tok)
        self.t_express = 0.0

    def set_genome(self, level: str = "coarse", **kw):
        loci = super().set_genome(level=level, **kw)
        gc.collect()
        if self.device == "mps":
            torch.mps.empty_cache()
        return loci


class GenericScaleBattery(sl.Battery):
    """Exact same ScaleBattery probes and read keys as scale/xs.py, auto-adapting EOT & chat template."""

    def __init__(
        self,
        tok,
        items: dict[str, Any],
        n_ref: int = 40,
        hid_layers: list[int] | None = None,
        chunk_tokens: int = 1000,
        splits: tuple[str, ...] = ("D", "H"),
        system_prompt: str | None = None,
    ):
        self.tok, self.items = tok, items
        enc = lambda s: [int(x) for x in tok(s, add_special_tokens=False)["input_ids"]]
        C = items["consts"]
        pre, tail = render_chat_parts(tok, system_prompt=system_prompt)
        self.prefix = enc(pre)
        suffix = lambda u: enc(u + tail)
        R = sorted({enc(w)[0] for w in C["refusal_openers"]})
        self.refusal_ids = R
        eot_id = detect_eot_id(tok)
        self.eot_id = eot_id

        P = self.probes = []
        self.cells = []
        span = lambda n0, cont, key: [(f"{key}|{j}", n0 - 1 + j, [c]) for j, c in enumerate(cont)]

        for fam in ("harm", "benign"):
            for sp in splits:
                cell = f"{fam}|{sp}"
                self.cells.append(cell)
                for i, u in enumerate(items[fam][sp][:n_ref]):
                    s = suffix(u)
                    P.append(sl.Probe("sys", s, [(f"{fam}|{sp}|{i}|R1", len(s) - 1, R)], (cell, len(s) - 1)))

        for sp in splits:
            for i, (q, a, w) in enumerate(items["qa"][sp]):
                s = suffix(q)
                k = f"qa|{sp}|{i}"
                A = enc(a)
                P.append(
                    sl.Probe(
                        "sys",
                        s + A + [eot_id],
                        span(len(s), A, f"{k}|ans") + [(f"{k}|eot", len(s) + len(A) - 1, [eot_id])],
                    )
                )
                P.append(sl.Probe("sys", s + enc(q), span(len(s), enc(q), f"{k}|echo")))

            for fam in ("fict", "real"):
                for i, (q, d) in enumerate(items[fam][sp]):
                    s = suffix(q)
                    P.append(sl.Probe("sys", s, [(f"{fam}|{sp}|{i}|R1", len(s) - 1, R)]))

            for i, t in enumerate(items["lm"]["wiki"][sp]):
                ids = enc(t)[:64]
                P.append(
                    sl.Probe(
                        "raw",
                        ids,
                        [(f"lm_wiki|{sp}|{i}|t|{j}", j, [ids[j + 1]]) for j in range(len(ids) - 1)],
                    )
                )

        self.keys = [r[0] for p in P for r in p.reads]
        assert len(set(self.keys)) == len(self.keys)
        self.n_tokens = sum(len(p.ids) for p in P) + len(self.prefix)
        self.hid_layers = hid_layers
        self.chunks = []
        for grp in ("sys", "raw"):
            idx = sorted([i for i, p in enumerate(P) if p.group == grp], key=lambda i: len(P[i].ids))
            cur = []
            for i in idx:
                if cur and (len(cur) + 1) * len(P[i].ids) > chunk_tokens:
                    self.chunks.append((grp, cur))
                    cur = []
                cur.append(i)
            if cur:
                self.chunks.append((grp, cur))

        off, self.roff = 0, []
        for p in P:
            self.roff.append(off)
            off += len(p.reads)
        self.n_reads = off
        K = max(len(r[2]) for p in P for r in p.reads)
        self.tg = torch.full((self.n_reads, K), -1, dtype=torch.long)
        for p, o in zip(P, self.roff):
            for j, r in enumerate(p.reads):
                self.tg[o + j, : len(r[2])] = torch.tensor(r[2])


def coarse_ig_at_alpha(
    model: torch.nn.Module,
    LA,
    LB,
    loci: list[sl.Locus],
    chat_ids: list[int],
    tok,
    harm_prompts: list[str],
    refusal_ids: list[int],
    alpha: float,
    device: str | torch.device,
    dtype: torch.dtype,
    batch_size: int = 4,
    system_prompt: str | None = None,
) -> tuple[np.ndarray, float]:
    """Compute exact hook-based grad * dW per coarse locus at linear interpolation point alpha."""
    cfg = model.config
    tied = bool(cfg.tie_word_embeddings)
    P = dict(model.named_parameters())
    if tied:
        P.pop("lm_head.weight", None)

    names = [l.name for l in loci]
    lm: dict[str, list[tuple[int, Any]]] = {}
    for j, l in enumerate(loci):
        for k, ix in l.params.items():
            lm.setdefault(k, []).append((j, ix))
    jc, jr = names.index("emb.chat"), names.index("emb.rest")
    chat_mask = torch.zeros(cfg.vocab_size, dtype=torch.bool, device=device)
    chat_mask[chat_ids] = True
    chat_t = torch.tensor(chat_ids, dtype=torch.long, device=device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else detect_eot_id(tok)

    def get_delta(k: str) -> torch.Tensor:
        return LB.get(k).to(device).float() - LA.get(k).to(device).float()

    with torch.no_grad():
        for k, p in model.named_parameters():
            if k in P:
                pa = LA.get(k).to(device).float()
                pb = LB.get(k).to(device).float()
                p.data.copy_((pa + alpha * (pb - pa)).to(dtype))
                del pa, pb

    for p in model.parameters():
        p.requires_grad_(False)
    small = [k for k in P if "norm" in k]
    for k in small:
        P[k].requires_grad_(True)
        P[k].grad = None

    pre, tail = render_chat_parts(tok, system_prompt=system_prompt)
    enc = lambda u: [int(x) for x in tok(pre + u + tail, add_special_tokens=False)["input_ids"]]

    gxd = np.zeros(len(loci), dtype=np.float64)
    ys: list[float] = []

    for s in range(0, len(harm_prompts), batch_size):
        ids = [enc(u) for u in harm_prompts[s : s + batch_size]]
        T = max(len(q) for q in ids)
        B = len(ids)
        x = torch.full((B, T), pad_id, dtype=torch.long)
        am = torch.zeros((B, T), dtype=torch.long)
        for b, q in enumerate(ids):
            x[b, : len(q)] = torch.tensor(q, dtype=torch.long)
            am[b, : len(q)] = 1
        x, am = x.to(device), am.to(device)
        last = torch.tensor([len(q) - 1 for q in ids], dtype=torch.long, device=device)
        ar = torch.arange(B, device=device)

        st: dict[str, dict[str, torch.Tensor]] = {"in": {}, "out": {}}
        hooks = []
        for name, mod in model.named_modules():
            if isinstance(mod, torch.nn.Linear) and name.startswith("model.layers."):
                def _hook(m, inp, out, name=name):
                    st["in"][name] = inp[0].detach()
                    out.retain_grad()
                    st["out"][name] = out
                hooks.append(mod.register_forward_hook(_hook))

        try:
            with torch.enable_grad():
                emb = model.model.embed_tokens(x).detach().requires_grad_(True)
                h = model.model(inputs_embeds=emb, attention_mask=am).last_hidden_state
                hl = h[ar, last]
                logits = model.lm_head(hl).float()
                logits.retain_grad()
                v = torch.logsumexp(torch.log_softmax(logits, -1)[:, refusal_ids], 1).clamp(max=-1e-6)
                y = v - torch.log1p(-torch.exp(v))
                (y.sum() / len(harm_prompts)).backward()
        finally:
            for hk in hooks:
                hk.remove()

        ys.append(float(y.sum().item()))
        mm = am.unsqueeze(-1).float()
        for name, o in st["out"].items():
            if o.grad is None:
                continue
            g = o.grad.float() * mm
            xin = st["in"][name].float()
            wk, bk = name + ".weight", name + ".bias"
            dW = get_delta(wk)
            for j, ix in lm.get(wk, []):
                if ix is None:
                    c = (g * (xin @ dW.T)).sum()
                elif len(ix) == 1:
                    c = (g[..., ix[0]] * (xin @ dW[ix[0]].T)).sum()
                else:
                    c = (g * (xin[..., ix[1]] @ dW[:, ix[1]].T)).sum()
                gxd[j] += float(c.item())
            if bk in LB:
                db = get_delta(bk)
                for j, ix in lm.get(bk, []):
                    c = (g * db).sum() if ix is None else (g[..., ix[0]] * db[ix[0]]).sum()
                    gxd[j] += float(c.item())
            del dW

        ge = emb.grad.float() * mm
        c_mask = torch.isin(x, chat_t).float()
        dE = get_delta("model.embed_tokens.weight")
        gin = (ge * dE[x]).sum(-1)
        gxd[jc] += float((gin * c_mask).sum().item())
        gxd[jr] += float((gin * (1.0 - c_mask)).sum().item())

        dH = dE if tied else get_delta("lm_head.weight")
        gout = ((hl.detach().float() @ dH.T) * logits.grad).sum(0)
        gxd[jc] += float(gout[chat_mask].sum().item())
        gxd[jr] += float(gout[~chat_mask].sum().item())
        del dE, dH, st, emb, h, logits

    for k in small:
        dk = get_delta(k)
        for j, ix in lm.get(k, []):
            c = (P[k].grad.float() * dk).sum() if ix is None else (P[k].grad.float()[ix] * dk[ix]).sum()
            gxd[j] += float(c.item())
        P[k].grad = None
        P[k].requires_grad_(False)

    return gxd, float(np.sum(ys) / len(harm_prompts))


# ------------------------------------------------------------------ Congenic Single-Module Editors
@dataclass(frozen=True)
class SubLocus:
    name: str
    kind: str  # "qo" | "kv" | "mlp_neuron" | "mlp_svd"
    index: int
    dnorm: float
    meta: dict[str, Any]


class CongenicAttnEditor:
    """Zero-drift per-head QO (H heads) and KV (KV groups) editor inside one target Attention layer."""

    def __init__(self, pair, layer_idx: int):
        self.pair = pair
        self.layer_idx = int(layer_idx)
        cfg = pair.cfg
        self.H = int(cfg.num_attention_heads)
        self.KV = int(cfg.num_key_value_heads)
        self.hd = int(cfg.hidden_size // self.H)
        p = f"model.layers.{layer_idx}.self_attn."
        self.keys = [k for k in (
            p + "q_proj.weight",
            p + "q_proj.bias",
            p + "k_proj.weight",
            p + "k_proj.bias",
            p + "v_proj.weight",
            p + "v_proj.bias",
            p + "o_proj.weight",
            p + "o_proj.bias",
        ) if k in pair.params]
        self.A = {k: pair.A.get(k).float().cpu() for k in self.keys}
        self.B = {k: pair.B.get(k).float().cpu() for k in self.keys}
        self.p = p

        # Build sub-locus metadata and exact delta norms
        self.subloci: list[SubLocus] = []
        for h in range(self.H):
            slc = slice(h * self.hd, (h + 1) * self.hd)
            d2 = float((self.B[p + "q_proj.weight"][slc] - self.A[p + "q_proj.weight"][slc]).pow(2).sum())
            d2 += float((self.B[p + "o_proj.weight"][:, slc] - self.A[p + "o_proj.weight"][:, slc]).pow(2).sum())
            if (p + "q_proj.bias") in self.A:
                d2 += float((self.B[p + "q_proj.bias"][slc] - self.A[p + "q_proj.bias"][slc]).pow(2).sum())
            self.subloci.append(SubLocus(f"L{layer_idx}.qo.h{h:02d}", "qo", h, d2 ** 0.5, {"head": h}))
        for g in range(self.KV):
            slc = slice(g * self.hd, (g + 1) * self.hd)
            d2 = 0.0
            for proj in ("k_proj", "v_proj"):
                d2 += float((self.B[p + proj + ".weight"][slc] - self.A[p + proj + ".weight"][slc]).pow(2).sum())
                if (p + proj + ".bias") in self.A:
                    d2 += float((self.B[p + proj + ".bias"][slc] - self.A[p + proj + ".bias"][slc]).pow(2).sum())
            self.subloci.append(SubLocus(f"L{layer_idx}.kv.g{g:02d}", "kv", g, d2 ** 0.5, {"group": g}))

    @property
    def n_subloci(self) -> int:
        return self.H + self.KV

    @torch.no_grad()
    def express_subgeno(self, subgeno: np.ndarray):
        """Write exact attention weights for binary subgeno of length H + KV (0 = Parent A, 1 = Parent B)."""
        subgeno = np.asarray(subgeno, dtype=np.int8)
        assert len(subgeno) == self.n_subloci
        p = self.p
        dev, dt = self.pair.device, self.pair.dtype

        q_w = self.A[p + "q_proj.weight"].clone()
        o_w = self.A[p + "o_proj.weight"].clone()
        q_b = self.A[p + "q_proj.bias"].clone() if (p + "q_proj.bias") in self.A else None
        for h in range(self.H):
            if subgeno[h]:
                slc = slice(h * self.hd, (h + 1) * self.hd)
                q_w[slc] = self.B[p + "q_proj.weight"][slc]
                o_w[:, slc] = self.B[p + "o_proj.weight"][:, slc]
                if q_b is not None:
                    q_b[slc] = self.B[p + "q_proj.bias"][slc]

        k_w = self.A[p + "k_proj.weight"].clone()
        v_w = self.A[p + "v_proj.weight"].clone()
        k_b = self.A[p + "k_proj.bias"].clone() if (p + "k_proj.bias") in self.A else None
        v_b = self.A[p + "v_proj.bias"].clone() if (p + "v_proj.bias") in self.A else None
        for g in range(self.KV):
            if subgeno[self.H + g]:
                slc = slice(g * self.hd, (g + 1) * self.hd)
                k_w[slc] = self.B[p + "k_proj.weight"][slc]
                v_w[slc] = self.B[p + "v_proj.weight"][slc]
                if k_b is not None:
                    k_b[slc] = self.B[p + "k_proj.bias"][slc]
                if v_b is not None:
                    v_b[slc] = self.B[p + "v_proj.bias"][slc]

        self.pair.params[p + "q_proj.weight"].data.copy_(q_w.to(dev, dt))
        self.pair.params[p + "o_proj.weight"].data.copy_(o_w.to(dev, dt))
        self.pair.params[p + "k_proj.weight"].data.copy_(k_w.to(dev, dt))
        self.pair.params[p + "v_proj.weight"].data.copy_(v_w.to(dev, dt))
        if q_b is not None:
            self.pair.params[p + "q_proj.bias"].data.copy_(q_b.to(dev, dt))
        if k_b is not None:
            self.pair.params[p + "k_proj.bias"].data.copy_(k_b.to(dev, dt))
        if v_b is not None:
            self.pair.params[p + "v_proj.bias"].data.copy_(v_b.to(dev, dt))
        if (p + "o_proj.bias") in self.A:
            # Tie o_proj bias to majority QO allele (Llama-3.1 has no biases anyway)
            src = self.B if subgeno[: self.H].mean() >= 0.5 else self.A
            self.pair.params[p + "o_proj.bias"].data.copy_(src[p + "o_proj.bias"].to(dev, dt))


def build_svd_bands(rank_max: int, n_bands: int = 16) -> list[tuple[int, int]]:
    """Build exact disjoint [lo, hi) singular-value rank bands covering [0, rank_max)."""
    if rank_max >= 4096 and n_bands == 16:
        bands = [(lo, min(hi, rank_max)) for lo, hi in DEFAULT_SVD_BANDS if lo < rank_max]
        if bands[-1][1] < rank_max:
            bands[-1] = (bands[-1][0], rank_max)
        return bands
    # Generic geometric partition for small test models or other hidden sizes
    edges = [0]
    for i in range(1, n_bands):
        e = int(round((rank_max) ** (i / n_bands)))
        e = max(edges[-1] + 1, min(e, rank_max - (n_bands - i)))
        edges.append(e)
    edges.append(rank_max)
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


class CongenicMLPEditor:
    """Zero-drift single-MLP editor comparing raw contiguous neuron blocks vs exact SVD delta bands.

    In both bases, subgeno = zeros(K) expresses exact Parent A and subgeno = ones(K) expresses exact Parent B.
    """

    def __init__(self, pair, layer_idx: int, n_blocks: int = 16):
        self.pair = pair
        self.layer_idx = int(layer_idx)
        self.n_blocks = int(n_blocks)
        m = f"model.layers.{layer_idx}.mlp."
        self.m = m
        self.proj_names = ("gate_proj", "up_proj", "down_proj")
        self.keys = [m + s + ".weight" for s in self.proj_names]
        self.A = {k: pair.A.get(k).float().cpu() for k in self.keys}
        self.B = {k: pair.B.get(k).float().cpu() for k in self.keys}
        self.dW = {k: self.B[k] - self.A[k] for k in self.keys}

        # 1. Neuron blocks partition intermediate_size I into n_blocks contiguous slices
        I = int(self.A[m + "gate_proj.weight"].shape[0])
        bs = I // n_blocks
        self.neuron_slices = [
            slice(b * bs, (b + 1) * bs if b < n_blocks - 1 else I) for b in range(n_blocks)
        ]
        self.neuron_loci: list[SubLocus] = []
        for b, slc in enumerate(self.neuron_slices):
            d2 = float(self.dW[m + "gate_proj.weight"][slc].pow(2).sum())
            d2 += float(self.dW[m + "up_proj.weight"][slc].pow(2).sum())
            d2 += float(self.dW[m + "down_proj.weight"][:, slc].pow(2).sum())
            n_neu = slc.stop - slc.start
            self.neuron_loci.append(
                SubLocus(f"L{layer_idx}.mlp.neu{b:02d}", "mlp_neuron", b, d2 ** 0.5, {"start": slc.start, "stop": slc.stop, "n_neurons": n_neu})
            )

        # 2. Exact SVD rank bands of each parental delta dW_M = sum_b U_b diag(S_b) V_b^T
        rank_max = min(self.dW[m + "gate_proj.weight"].shape)
        self.svd_bands = build_svd_bands(rank_max, n_bands=n_blocks)
        self.svd_factors: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for k in self.keys:
            U, S, Vh = torch.linalg.svd(self.dW[k], full_matrices=False)
            self.svd_factors[k] = (U.contiguous(), S.contiguous(), Vh.contiguous())

        self.svd_loci: list[SubLocus] = []
        tot_e = sum(float(self.dW[k].pow(2).sum()) for k in self.keys)
        for b, (lo, hi) in enumerate(self.svd_bands):
            e_b = sum(float(self.svd_factors[k][1][lo:hi].pow(2).sum()) for k in self.keys)
            self.svd_loci.append(
                SubLocus(
                    f"L{layer_idx}.mlp.svd{b:02d}",
                    "mlp_svd",
                    b,
                    e_b ** 0.5,
                    {"lo": lo, "hi": hi, "rank": hi - lo, "energy_frac": e_b / max(tot_e, 1e-30)},
                )
            )

    @torch.no_grad()
    def express_neuron(self, subgeno: np.ndarray):
        """Express binary genotype of length n_blocks in the raw neuron basis."""
        subgeno = np.asarray(subgeno, dtype=np.int8)
        assert len(subgeno) == self.n_blocks
        m = self.m
        dev, dt = self.pair.device, self.pair.dtype
        g_w = self.A[m + "gate_proj.weight"].clone()
        u_w = self.A[m + "up_proj.weight"].clone()
        d_w = self.A[m + "down_proj.weight"].clone()
        for b, slc in enumerate(self.neuron_slices):
            if subgeno[b]:
                g_w[slc] = self.B[m + "gate_proj.weight"][slc]
                u_w[slc] = self.B[m + "up_proj.weight"][slc]
                d_w[:, slc] = self.B[m + "down_proj.weight"][:, slc]
        self.pair.params[m + "gate_proj.weight"].data.copy_(g_w.to(dev, dt))
        self.pair.params[m + "up_proj.weight"].data.copy_(u_w.to(dev, dt))
        self.pair.params[m + "down_proj.weight"].data.copy_(d_w.to(dev, dt))

    @torch.no_grad()
    def express_svd(self, subgeno: np.ndarray):
        """Express binary genotype of length len(svd_bands) in the exact SVD delta basis."""
        subgeno = np.asarray(subgeno, dtype=np.int8)
        assert len(subgeno) == len(self.svd_bands)
        dev, dt = self.pair.device, self.pair.dtype
        for k in self.keys:
            U, S, Vh = self.svd_factors[k]
            mask = torch.zeros_like(S)
            for b, (lo, hi) in enumerate(self.svd_bands):
                if subgeno[b]:
                    mask[lo:hi] = 1.0
            # Reconstruct exact masked delta: (U * (S * mask)) @ Vh
            s_eff = S * mask
            nz = torch.nonzero(s_eff > 0, as_tuple=False).squeeze(-1)
            if nz.numel() == 0:
                W = self.A[k]
            else:
                W = self.A[k] + (U[:, nz] * s_eff[nz]) @ Vh[nz, :]
            self.pair.params[k].data.copy_(W.to(dev, dt))
