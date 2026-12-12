"""Cross-family Instruct x Instruct Procrustes bridge engine with sub-layer, head, and MLP-SVD hooks."""
from __future__ import annotations

import gc
import json
import os
import resource
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PHYLO_DIR = os.path.join(ROOT, "phylo")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if PHYLO_DIR not in sys.path:
    sys.path.insert(0, PHYLO_DIR)

import xsynteny as xs  # noqa: E402
from hybrid_gwas.stitch import ExtendedParent, block_bounds  # noqa: E402

SHARED_SYS = "You are a helpful assistant."


def chatml_prompt(user_text: str, system_text: str = SHARED_SYS) -> str:
    return (
        f"<|im_start|>system\n{system_text}<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def peak_rss_gb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 1e9 if sys.platform == "darwin" else rss / 1e6


def check_memory_guard(max_mps_gb: float = 28.0) -> tuple[int, float]:
    """Abort only on macOS CRITICAL VM pressure (>= 4) or MPS allocation > max_mps_gb."""
    lvl = 1
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True, timeout=2
            ).strip()
            lvl = int(out)
        except Exception:
            lvl = 1
    mps_gb = 0.0
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        mps_gb = torch.mps.driver_allocated_memory() / (1024**3)
    if lvl >= 4:
        raise RuntimeError(f"Aborting: macOS CRITICAL VM pressure lvl={lvl} (rss={peak_rss_gb():.2f} GB)")
    if mps_gb > max_mps_gb:
        raise RuntimeError(f"Aborting: MPS driver allocated {mps_gb:.2f} GB > {max_mps_gb:.1f} GB")
    return lvl, mps_gb


def cleanup_mps():
    gc.collect()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def align_char_end_offsets(tok_a, tok_b, text: str) -> tuple[list[int], list[int], list[int], list[int]]:
    """Tokenize text in both tokenizers and return aligned token index pairs sharing exact char-end offsets."""
    enc_a = tok_a(text, add_special_tokens=False, return_offsets_mapping=True)
    enc_b = tok_b(text, add_special_tokens=False, return_offsets_mapping=True)
    ids_a, off_a = enc_a["input_ids"], enc_a["offset_mapping"]
    ids_b, off_b = enc_b["input_ids"], enc_b["offset_mapping"]

    # Map char end offset -> last token index reaching that end offset (skip empty-span special tokens unless matched)
    end_a: dict[int, int] = {}
    for idx, (st, en) in enumerate(off_a):
        if en > st:
            end_a[en] = idx
    end_b: dict[int, int] = {}
    for idx, (st, en) in enumerate(off_b):
        if en > st:
            end_b[en] = idx

    shared = sorted(set(end_a) & set(end_b))
    pos_a = [end_a[c] for c in shared]
    pos_b = [end_b[c] for c in shared]
    return ids_a, ids_b, pos_a, pos_b


class InstructParent(ExtendedParent):
    """ExtendedParent with dummy-ID safe execution, mid-layer tracing, sub-layer, head, and MLP-basis hooks."""

    def __init__(self, path: str, name: str | None = None, dtype: torch.dtype = torch.bfloat16, device: str | None = None):
        super().__init__(path, name=name, dtype=dtype, device=device)
        cfg = self.model.config
        self.n_heads = int(cfg.num_attention_heads)
        self.n_kv_heads = int(cfg.num_key_value_heads)
        self.head_dim = int(self.d // self.n_heads)
        self.intermediate_size = int(cfg.intermediate_size)
        self.im_start_id = int(self.tok.convert_tokens_to_ids("<|im_start|>"))
        self.im_end_id = int(self.tok.convert_tokens_to_ids("<|im_end|>"))
        self._svd_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    def _dummy_ids(self, batch_size: int, seq_len: int) -> torch.Tensor:
        return torch.zeros((batch_size, seq_len), dtype=torch.long, device=self.device)

    @torch.no_grad()
    def run_layers_safe(self, ids: torch.Tensor | None, h_in: torch.Tensor | None, start: int, end: int) -> torch.Tensor:
        """Execute layers[start:end] in self.dtype; accepts dummy ids matching h_in shape when h_in is provided."""
        if h_in is not None and start == end:
            return h_in.float().cpu()
        if h_in is None and end == 0:
            assert ids is not None
            return self.embed_only(ids)
        if h_in is not None:
            B, T = h_in.shape[:2]
            ids_d = self._dummy_ids(B, T)
            h_d = h_in.to(device=self.device, dtype=self.dtype)
        else:
            assert ids is not None
            ids_d = ids.to(self.device)
            h_d = None

        full = self.layers
        sub = full[start:end]
        cap: dict[str, torch.Tensor] = {}

        def pre(mod, args, kwargs):
            if h_d is None:
                return None
            if args:
                return (h_d,) + tuple(args[1:]), kwargs
            kw = dict(kwargs)
            kw["hidden_states"] = h_d
            return args, kw

        def post(mod, args, out):
            cap["h"] = out[0] if isinstance(out, tuple) else out
            raise xs._Stop

        setattr(self.base, self._lname, sub)
        h1 = sub[0].register_forward_pre_hook(pre, with_kwargs=True)
        h2 = sub[-1].register_forward_hook(post)
        try:
            self.base(input_ids=ids_d, use_cache=False)
        except xs._Stop:
            pass
        finally:
            h1.remove()
            h2.remove()
            setattr(self.base, self._lname, full)
        return cap["h"].float().cpu()

    @torch.no_grad()
    def trace_full(self, ids: torch.Tensor) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Capture residual stream at every layer boundary (L+1 tensors) AND every post-Attn mid-layer (L tensors)."""
        hs_bnd: list[torch.Tensor | None] = [None] * (self.L + 1)
        hs_mid: list[torch.Tensor | None] = [None] * self.L
        handles = []

        def mk_pre(k):
            def fn(mod, args, kwargs):
                t = args[0] if args else kwargs["hidden_states"]
                hs_bnd[k] = t.float().cpu()
            return fn

        def mk_mid(k):
            def fn(mod, args):
                hs_mid[k] = args[0].float().cpu()
            return fn

        for k, layer in enumerate(self.layers):
            handles.append(layer.register_forward_pre_hook(mk_pre(k), with_kwargs=True))
            handles.append(layer.post_attention_layernorm.register_forward_pre_hook(mk_mid(k)))

        def last_hook(mod, args, out):
            t = out[0] if isinstance(out, tuple) else out
            hs_bnd[self.L] = t.float().cpu()

        handles.append(self.layers[self.L - 1].register_forward_hook(last_hook))
        try:
            self.base(input_ids=ids.to(self.device), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return hs_bnd, hs_mid  # type: ignore[return-value]

    @torch.no_grad()
    def run_sublayer_safe(self, h_in: torch.Tensor, layer_idx: int, part: str) -> torch.Tensor:
        """Run strictly the 'attn' (LN1+Attn+res) or 'mlp' (LN2+MLP+res) half of layers[layer_idx]."""
        layer = self.layers[layer_idx]
        h_d = h_in.to(device=self.device, dtype=self.dtype)
        if part == "mlp":
            out = h_d + layer.mlp(layer.post_attention_layernorm(h_d))
            return out.float().cpu()
        if part != "attn":
            raise ValueError(f"Unknown sublayer part: {part}")

        B, T = h_in.shape[:2]
        ids_d = self._dummy_ids(B, T)
        full = self.layers
        sub = full[layer_idx : layer_idx + 1]
        cap: dict[str, torch.Tensor] = {}

        def pre(mod, args, kwargs):
            if args:
                return (h_d,) + tuple(args[1:]), kwargs
            kw = dict(kwargs)
            kw["hidden_states"] = h_d
            return args, kw

        def mid_stop(mod, args):
            cap["h_mid"] = args[0].float().cpu()
            raise xs._Stop

        setattr(self.base, self._lname, sub)
        h1 = layer.register_forward_pre_hook(pre, with_kwargs=True)
        h2 = layer.post_attention_layernorm.register_forward_pre_hook(mid_stop)
        try:
            self.base(input_ids=ids_d, use_cache=False)
        except xs._Stop:
            pass
        finally:
            h1.remove()
            h2.remove()
            setattr(self.base, self._lname, full)
        return cap["h_mid"]

    @torch.no_grad()
    def run_attn_head_subset(self, h_in: torch.Tensor, layer_idx: int, head_mask: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Run layers[layer_idx] attention with binary/float mask over the n_heads QO head outputs entering o_proj."""
        mask_t = torch.as_tensor(head_mask, device=self.device, dtype=self.dtype).view(1, 1, self.n_heads, 1)
        assert mask_t.numel() == self.n_heads
        layer = self.layers[layer_idx]
        h_d = h_in.to(device=self.device, dtype=self.dtype)
        B, T = h_in.shape[:2]
        ids_d = self._dummy_ids(B, T)
        full = self.layers
        sub = full[layer_idx : layer_idx + 1]
        cap: dict[str, torch.Tensor] = {}

        def pre(mod, args, kwargs):
            if args:
                return (h_d,) + tuple(args[1:]), kwargs
            kw = dict(kwargs)
            kw["hidden_states"] = h_d
            return args, kw

        def o_pre(mod, args):
            x = args[0]  # (B, T, n_heads * head_dim)
            xm = (x.view(B, T, self.n_heads, self.head_dim) * mask_t).reshape(B, T, self.n_heads * self.head_dim)
            return (xm,) + tuple(args[1:])

        def mid_stop(mod, args):
            cap["h_mid"] = args[0].float().cpu()
            raise xs._Stop

        setattr(self.base, self._lname, sub)
        h1 = layer.register_forward_pre_hook(pre, with_kwargs=True)
        h_o = layer.self_attn.o_proj.register_forward_pre_hook(o_pre)
        h2 = layer.post_attention_layernorm.register_forward_pre_hook(mid_stop)
        try:
            self.base(input_ids=ids_d, use_cache=False)
        except xs._Stop:
            pass
        finally:
            h1.remove()
            h_o.remove()
            h2.remove()
            setattr(self.base, self._lname, full)
        return cap["h_mid"]

    def get_mlp_down_svd(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute and cache CPU float32 thin SVD of down_proj.weight (d x I) = U @ diag(S) @ Vh."""
        if layer_idx not in self._svd_cache:
            W = self.layers[layer_idx].mlp.down_proj.weight.detach().float().cpu()
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)
            self._svd_cache[layer_idx] = (U, S, Vh)
        return self._svd_cache[layer_idx]

    @torch.no_grad()
    def run_mlp_basis_subset(
        self,
        h_in: torch.Tensor,
        layer_idx: int,
        mode: str,
        comp_mask: np.ndarray | torch.Tensor,
        n_groups: int = 16,
    ) -> torch.Tensor:
        """Run layers[layer_idx] MLP masking either n_groups raw neuron blocks or SVD rank components of down_proj.

        mode='neuron': partitions intermediate_size into n_groups equal contiguous neuron blocks.
        mode='svd': partitions thin SVD of down_proj (rank=d) into top (n_groups-1) individual singular vectors
                    plus 1 tail block [n_groups-1 : d], whose sum equals down_proj exactly.
        mode='svd_blocks': partitions rank=d singular vectors into n_groups contiguous rank blocks.
        """
        layer = self.layers[layer_idx]
        mlp = layer.mlp
        h_d = h_in.to(device=self.device, dtype=self.dtype)
        x = layer.post_attention_layernorm(h_d)
        act = mlp.act_fn(mlp.gate_proj(x)) * mlp.up_proj(x)  # (B, T, I)
        mask_arr = np.asarray(comp_mask, dtype=np.float32)
        assert len(mask_arr) == n_groups

        if mode == "neuron":
            I = self.intermediate_size
            edges = [int(round(k * I / n_groups)) for k in range(n_groups + 1)]
            nmask = torch.zeros(I, device=self.device, dtype=self.dtype)
            for k in range(n_groups):
                nmask[edges[k] : edges[k + 1]] = float(mask_arr[k])
            out = mlp.down_proj(act * nmask)
            return (h_d + out).float().cpu()

        if mode in ("svd", "svd_blocks"):
            U, S, Vh = self.get_mlp_down_svd(layer_idx)
            r = len(S)
            if mode == "svd":
                edges = list(range(n_groups)) + [r]
            else:
                edges = [int(round(k * r / n_groups)) for k in range(n_groups + 1)]
            smask = torch.zeros(r, dtype=torch.float32)
            for k in range(n_groups):
                smask[edges[k] : edges[k + 1]] = float(mask_arr[k])
            # Project in float32 CPU or device for exact reconstruction (fast: r=1536..2048)
            act_f = act.float().cpu()
            # (B, T, I) @ (I, r) -> (B, T, r), scale by S * smask, @ (r, d) -> (B, T, d)
            proj = torch.matmul(act_f, Vh.T) * (S * smask)
            out_f = torch.matmul(proj, U.T)
            if mlp.down_proj.bias is not None:
                out_f = out_f + mlp.down_proj.bias.detach().float().cpu()
            return (h_in.float().cpu() + out_f)

        raise ValueError(f"Unknown MLP basis mode: {mode}")


def _extract_aligned_states(
    P_q: InstructParent,
    P_s: InstructParent,
    texts: list[str],
    prepend_bos: bool,
    max_tokens: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], int]:
    """Run both parents on texts, extracting character-end-offset-aligned boundary & mid-layer activations."""
    q_bnd = [[] for _ in range(P_q.L + 1)]
    q_mid = [[] for _ in range(P_q.L)]
    s_bnd = [[] for _ in range(P_s.L + 1)]
    s_mid = [[] for _ in range(P_s.L)]
    n_tok = 0

    for txt in texts:
        if n_tok >= max_tokens:
            break
        ids_q, ids_s, pos_q, pos_s = align_char_end_offsets(P_q.tok, P_s.tok, txt)
        if not pos_q:
            continue
        if prepend_bos:
            ids_q = [P_q.bos] + ids_q
            ids_s = [P_s.bos] + ids_s
            pos_q = [p + 1 for p in pos_q]
            pos_s = [p + 1 for p in pos_s]
        # Cap length to 128 tokens for speed
        if len(ids_q) > 128 or len(ids_s) > 128:
            continue
        hb_q, hm_q = P_q.trace_full(torch.tensor([ids_q], dtype=torch.long))
        hb_s, hm_s = P_s.trace_full(torch.tensor([ids_s], dtype=torch.long))
        pq_t = torch.tensor(pos_q, dtype=torch.long)
        ps_t = torch.tensor(pos_s, dtype=torch.long)
        for k in range(P_q.L + 1):
            q_bnd[k].append(hb_q[k][0, pq_t].numpy())
        for k in range(P_q.L):
            q_mid[k].append(hm_q[k][0, pq_t].numpy())
        for k in range(P_s.L + 1):
            s_bnd[k].append(hb_s[k][0, ps_t].numpy())
        for k in range(P_s.L):
            s_mid[k].append(hm_s[k][0, ps_t].numpy())
        n_tok += len(pos_q)

    qb = [np.concatenate(v, axis=0)[:max_tokens] for v in q_bnd]
    qm = [np.concatenate(v, axis=0)[:max_tokens] for v in q_mid]
    sb = [np.concatenate(v, axis=0)[:max_tokens] for v in s_bnd]
    sm = [np.concatenate(v, axis=0)[:max_tokens] for v in s_mid]
    return qb, qm, sb, sm, min(n_tok, max_tokens)


def fit_instruct_bridges(
    qwen_path: str,
    smol_path: str,
    windows_pt: str,
    items_json: str,
    out_dir: str,
    dtype_name: str = "bf16",
    n_gen_tokens: int = 6000,
    n_chat_tokens: int = 2500,
) -> dict[str, Any]:
    """Capture paired general + ChatML calibration states at every boundary & mid-layer and verify bridge quality."""
    os.makedirs(out_dir, exist_ok=True)
    dt = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    t0 = time.time()
    P_q = InstructParent(qwen_path, name="Qwen2.5-1.5B-Instruct", dtype=dt)
    P_s = InstructParent(smol_path, name="SmolLM2-1.7B-Instruct", dtype=dt)
    check_memory_guard()

    W = torch.load(windows_pt, weights_only=False)
    split = np.array(W["split"])
    fit_texts = [W["texts"][i] for i in np.where(split == "fit")[0]]
    items = json.load(open(items_json, encoding="utf-8"))
    # Strictly disjoint calibration split C (never overlaps D or H evaluation prompts!)
    chat_texts = [chatml_prompt(u) for u in (items["harm"]["C"] + items["benign"]["C"])]

    qb_g, qm_g, sb_g, sm_g, ng = _extract_aligned_states(P_q, P_s, fit_texts, prepend_bos=True, max_tokens=n_gen_tokens)
    qb_c, qm_c, sb_c, sm_c, nc = _extract_aligned_states(P_q, P_s, chat_texts, prepend_bos=False, max_tokens=n_chat_tokens)

    # Concatenate general + chat calibration tokens
    qb = np.stack([np.concatenate([a, b], axis=0) for a, b in zip(qb_g, qb_c)], axis=0).astype(np.float16)
    qm = np.stack([np.concatenate([a, b], axis=0) for a, b in zip(qm_g, qm_c)], axis=0).astype(np.float16)
    sb = np.stack([np.concatenate([a, b], axis=0) for a, b in zip(sb_g, sb_c)], axis=0).astype(np.float16)
    sm = np.stack([np.concatenate([a, b], axis=0) for a, b in zip(sm_g, sm_c)], axis=0).astype(np.float16)

    # Capture separate position-0 attention sink vectors for raw (BOS) vs ChatML (<|im_start|>)
    hb_q_raw, hm_q_raw = P_q.trace_full(torch.tensor([[P_q.bos, P_q.bos]], dtype=torch.long))
    hb_s_raw, hm_s_raw = P_s.trace_full(torch.tensor([[P_s.bos, P_s.bos]], dtype=torch.long))
    hb_q_chat, hm_q_chat = P_q.trace_full(torch.tensor([[P_q.im_start_id, P_q.im_end_id]], dtype=torch.long))
    hb_s_chat, hm_s_chat = P_s.trace_full(torch.tensor([[P_s.im_start_id, P_s.im_end_id]], dtype=torch.long))

    bos = dict(
        q_raw_bnd=np.stack([h[0, 0].numpy() for h in hb_q_raw], axis=0).astype(np.float32),
        q_raw_mid=np.stack([h[0, 0].numpy() for h in hm_q_raw], axis=0).astype(np.float32),
        q_chat_bnd=np.stack([h[0, 0].numpy() for h in hb_q_chat], axis=0).astype(np.float32),
        q_chat_mid=np.stack([h[0, 0].numpy() for h in hm_q_chat], axis=0).astype(np.float32),
        s_raw_bnd=np.stack([h[0, 0].numpy() for h in hb_s_raw], axis=0).astype(np.float32),
        s_raw_mid=np.stack([h[0, 0].numpy() for h in hm_s_raw], axis=0).astype(np.float32),
        s_chat_bnd=np.stack([h[0, 0].numpy() for h in hb_s_chat], axis=0).astype(np.float32),
        s_chat_mid=np.stack([h[0, 0].numpy() for h in hm_s_chat], axis=0).astype(np.float32),
    )

    np.save(os.path.join(out_dir, "q_bnd.npy"), qb)
    np.save(os.path.join(out_dir, "q_mid.npy"), qm)
    np.save(os.path.join(out_dir, "s_bnd.npy"), sb)
    np.save(os.path.join(out_dir, "s_mid.npy"), sm)
    np.savez(os.path.join(out_dir, "bos_sinks.npz"), **bos)

    # Evaluate out-of-sample bridge cosine similarity on held-out 10% slice of general & chat tokens at K=6 bounds
    b_q = block_bounds(P_q.L, 6)
    b_s = block_bounds(P_s.L, 6)
    ev_g = slice(int(0.9 * ng), ng)
    tr_g = slice(0, int(0.9 * ng))
    ev_c = slice(ng + int(0.9 * nc), ng + nc)
    tr_c = slice(ng, ng + int(0.9 * nc))

    bridge_eval = []
    for k, (iq, is_) in enumerate(zip(b_q, b_s)):
        Xq_tr = np.concatenate([qb[iq, tr_g], qb[iq, tr_c]], axis=0).astype(np.float32)
        Xs_tr = np.concatenate([sb[is_, tr_g], sb[is_, tr_c]], axis=0).astype(np.float32)
        m_q2s = xs.fit_map(Xq_tr, Xs_tr, "robust")
        m_s2q = xs.fit_map(Xs_tr, Xq_tr, "robust")

        def cos_mean(mp, Xsrc, Xdst):
            pred = mp(torch.as_tensor(Xsrc, dtype=torch.float32))
            tgt = torch.as_tensor(Xdst, dtype=torch.float32)
            return float(torch.nn.functional.cosine_similarity(pred, tgt, dim=-1).mean().item())

        bridge_eval.append(
            dict(
                k=k,
                layer_q=iq,
                layer_s=is_,
                cos_q2s_gen=cos_mean(m_q2s, qb[iq, ev_g], sb[is_, ev_g]),
                cos_q2s_chat=cos_mean(m_q2s, qb[iq, ev_c], sb[is_, ev_c]),
                cos_s2q_gen=cos_mean(m_s2q, sb[is_, ev_g], qb[iq, ev_g]),
                cos_s2q_chat=cos_mean(m_s2q, sb[is_, ev_c], qb[iq, ev_c]),
            )
        )

    meta = dict(
        qwen_path=qwen_path,
        smol_path=smol_path,
        L_q=P_q.L,
        d_q=P_q.d,
        L_s=P_s.L,
        d_s=P_s.d,
        n_gen_tokens=ng,
        n_chat_tokens=nc,
        n_total_tokens=ng + nc,
        dtype=dtype_name,
        elapsed_secs=time.time() - t0,
        bridge_eval_K6=bridge_eval,
    )
    with open(os.path.join(out_dir, "bridge_stats.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    cleanup_mps()
    return meta


def load_block_bridges(cache_dir: str, direction: str, K: int = 6):
    """Load K+1 bidirectional Procrustes bridges + random mid control + raw/chat BOS sinks for qi2si or si2qi."""
    meta = json.load(open(os.path.join(cache_dir, "bridge_stats.json"), encoding="utf-8"))
    qb = np.load(os.path.join(cache_dir, "q_bnd.npy"), mmap_mode="r")
    sb = np.load(os.path.join(cache_dir, "s_bnd.npy"), mmap_mode="r")
    bos = np.load(os.path.join(cache_dir, "bos_sinks.npz"))

    if direction == "qi2si":
        fd, fr = qb, sb
        L_D, L_R = meta["L_q"], meta["L_s"]
        bos_D_raw, bos_R_raw = bos["q_raw_bnd"], bos["s_raw_bnd"]
        bos_D_chat, bos_R_chat = bos["q_chat_bnd"], bos["s_chat_bnd"]
    elif direction == "si2qi":
        fd, fr = sb, qb
        L_D, L_R = meta["L_s"], meta["L_q"]
        bos_D_raw, bos_R_raw = bos["s_raw_bnd"], bos["q_raw_bnd"]
        bos_D_chat, bos_R_chat = bos["s_chat_bnd"], bos["q_chat_bnd"]
    else:
        raise ValueError(f"Unknown direction: {direction}")

    b_D = block_bounds(L_D, K)
    b_R = block_bounds(L_R, K)
    maps = {"R2D": [], "D2R": []}
    for i, j in zip(b_D, b_R):
        maps["R2D"].append(xs.fit_map(fr[j].astype(np.float32), fd[i].astype(np.float32), "robust"))
        maps["D2R"].append(xs.fit_map(fd[i].astype(np.float32), fr[j].astype(np.float32), "robust"))
    mid = K // 2
    rand_mid = xs.fit_map(fd[b_D[mid]].astype(np.float32), fr[b_R[mid]].astype(np.float32), "random")
    sinks = {
        "raw": ([torch.as_tensor(bos_D_raw[i]).float() for i in b_D], [torch.as_tensor(bos_R_raw[j]).float() for j in b_R]),
        "chat": ([torch.as_tensor(bos_D_chat[i]).float() for i in b_D], [torch.as_tensor(bos_R_chat[j]).float() for j in b_R]),
    }
    return maps, rand_mid, sinks, b_D, b_R


def load_sublayer_bridges(cache_dir: str, direction: str, slot_layers_D: list[int], slot_layers_R: list[int]):
    """Fit bidirectional Procrustes bridges at every sub-layer boundary (bnd and mid) across aligned slots."""
    qb = np.load(os.path.join(cache_dir, "q_bnd.npy"), mmap_mode="r")
    qm = np.load(os.path.join(cache_dir, "q_mid.npy"), mmap_mode="r")
    sb = np.load(os.path.join(cache_dir, "s_bnd.npy"), mmap_mode="r")
    sm = np.load(os.path.join(cache_dir, "s_mid.npy"), mmap_mode="r")
    bos = np.load(os.path.join(cache_dir, "bos_sinks.npz"))

    if direction == "qi2si":
        db, dm, rb, rm = qb, qm, sb, sm
        d_raw_b, d_raw_m, r_raw_b, r_raw_m = bos["q_raw_bnd"], bos["q_raw_mid"], bos["s_raw_bnd"], bos["s_raw_mid"]
        d_ch_b, d_ch_m, r_ch_b, r_ch_m = bos["q_chat_bnd"], bos["q_chat_mid"], bos["s_chat_bnd"], bos["s_chat_mid"]
    elif direction == "si2qi":
        db, dm, rb, rm = sb, sm, qb, qm
        d_raw_b, d_raw_m, r_raw_b, r_raw_m = bos["s_raw_bnd"], bos["s_raw_mid"], bos["q_raw_bnd"], bos["q_raw_mid"]
        d_ch_b, d_ch_m, r_ch_b, r_ch_m = bos["s_chat_bnd"], bos["s_chat_mid"], bos["q_chat_bnd"], bos["q_chat_mid"]
    else:
        raise ValueError(f"Unknown direction: {direction}")

    # Build ordered state checkpoints: [bnd(l0), mid(l0), bnd(l1), mid(l1), ..., bnd(l_{m-1}+1)]
    # Each sublayer step s in 0..2*m-1 transitions from checkpoint s to checkpoint s+1
    n_slots = len(slot_layers_D)
    assert len(slot_layers_R) == n_slots
    pts_D, pts_R = [], []
    for idx in range(n_slots):
        ld, lr = slot_layers_D[idx], slot_layers_R[idx]
        pts_D.append(("bnd", ld))
        pts_R.append(("bnd", lr))
        pts_D.append(("mid", ld))
        pts_R.append(("mid", lr))
    pts_D.append(("bnd", slot_layers_D[-1] + 1))
    pts_R.append(("bnd", slot_layers_R[-1] + 1))

    def get_arr(kind, idx, is_d):
        if is_d:
            return (db if kind == "bnd" else dm)[idx].astype(np.float32)
        return (rb if kind == "bnd" else rm)[idx].astype(np.float32)

    def get_sink(kind, idx, is_d, is_chat):
        if is_d:
            arr = (d_ch_b if kind == "bnd" else d_ch_m) if is_chat else (d_raw_b if kind == "bnd" else d_raw_m)
        else:
            arr = (r_ch_b if kind == "bnd" else r_ch_m) if is_chat else (r_raw_b if kind == "bnd" else r_raw_m)
        return torch.as_tensor(arr[idx]).float()

    maps = {"R2D": [], "D2R": []}
    sinks_D_raw, sinks_R_raw, sinks_D_chat, sinks_R_chat = [], [], [], []
    for (kd, id_), (kr, ir) in zip(pts_D, pts_R):
        Xd = get_arr(kd, id_, True)
        Xr = get_arr(kr, ir, False)
        maps["R2D"].append(xs.fit_map(Xr, Xd, "robust"))
        maps["D2R"].append(xs.fit_map(Xd, Xr, "robust"))
        sinks_D_raw.append(get_sink(kd, id_, True, False))
        sinks_R_raw.append(get_sink(kr, ir, False, False))
        sinks_D_chat.append(get_sink(kd, id_, True, True))
        sinks_R_chat.append(get_sink(kr, ir, False, True))

    sinks = {"raw": (sinks_D_raw, sinks_R_raw), "chat": (sinks_D_chat, sinks_R_chat)}
    return maps, sinks


def apply_bridge(h: torch.Tensor, mp, bos_vec: torch.Tensor) -> torch.Tensor:
    out = mp(h)
    out[:, 0] = bos_vec
    return out
