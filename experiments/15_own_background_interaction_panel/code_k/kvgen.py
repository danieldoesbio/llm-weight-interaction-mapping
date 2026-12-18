"""KV-cached stepping for the em2 / xm engines (own background = donor alone; hyb = cross-family hybrid through fixed junctions).
Same model and junction maths as hybrid.Cross.forward / Par.seg, but each new token runs only its own position through the
layers, reading keys/values of earlier positions from a cache. Sequences in a batch must share one prompt length (no padding).
Junction maps are per-token; the only position-specific parts (donor sink states at positions 0-1, recipient path for positions
0-1 of a donor block) occur in the prompt pass, which is computed exactly as in Cross.block."""
import inspect, torch
from transformers import DynamicCache

def _cache(par):
    try: return DynamicCache(config=par.model.config)
    except TypeError: return DynamicCache()

def _ckw(par):
    sig = inspect.signature(par.base.layers[0].forward).parameters
    return "cache" if "cache" in sig else "past_key_values"

def segc(par, h, a, b, cache, pos0):
    if a == b: return h
    B, T, _ = h.shape; dev = h.device
    pid = torch.arange(pos0, pos0 + T, device=dev)[None].expand(B, -1)
    x = h.to(par.dtype); pe = par.base.rotary_emb(x, pid)
    if T == 1: mask = None
    else:
        q = torch.arange(pos0, pos0 + T, device=dev)[:, None]; k = torch.arange(pos0 + T, device=dev)[None]
        mask = torch.zeros(T, pos0 + T, device=dev, dtype=par.dtype).masked_fill(k > q, torch.finfo(par.dtype).min)[None, None]
    kw = {getattr(par, "_ckw", None) or _ckw(par): cache}
    for l in range(a, b):
        x = par.base.layers[l](x, attention_mask=mask, position_ids=pid, use_cache=True, position_embeddings=pe, **kw)
        if isinstance(x, tuple): x = x[0]
    return x.float()

class Stepper:
    """step(ids, pos0) -> logits of the last position. Call reset() before each new batch; select(idx) drops finished rows."""
    def __init__(self, P, bg):
        self.P, self.bg = P, bg
        for par in (P.R, P.D): par._ckw = _ckw(par)
    def reset(self):
        self.cR, self.cD = _cache(self.P.R), _cache(self.P.D)
    def select(self, idx):
        t = torch.as_tensor(idx, device=self.P.R.dev if self.bg == "hyb" else self.P.D.dev)
        for c in (self.cR, self.cD):
            if c.get_seq_length() > 0 or any(getattr(L, "keys", None) is not None for L in getattr(c, "layers", [])): c.batch_select_indices(t)
    def step(self, ids, pos0):
        P = self.P
        if self.bg == "own":
            D = P.D; h = segc(D, D.embed(ids), 0, D.L, self.cD, pos0); return D.head(h[:, -1])
        R, D, cx = P.R, P.D, P.cx; h = R.embed(ids); pos = 0
        for k in sorted(P.bg):
            a, b = cx.blocks[k]; h = segc(R, h, pos, a, self.cR, pos0); h = self._block(k, h, pos0); pos = b
        h = segc(R, h, pos, R.L, self.cR, pos0); return R.head(h[:, -1])
    def _block(self, k, h, pos0):
        cx, R, D = self.P.cx, self.P.R, self.P.D; a, b = cx.blocks[k]; s, e = cx.span[k]; J = cx.J[k]
        assert cx.kind in ("leaky", "serial", "joint", "auto") or "m_in" in J, cx.kind
        x = J["m_in"](h)
        if "n_in" in J: x = x + J["n_in"](h)
        if pos0 == 0: x = torch.cat([cx.sink0[k].expand(x.shape[0], 1, -1), cx.sink1[k].expand(x.shape[0], 1, -1), x[:, 2:]], 1)
        y = segc(D, x, s, e, self.cD, pos0)
        if "gain" in J: y = x + J["gain"].g * (y - x)
        z = J["m_out"](torch.cat([h, y], -1) if cx.kind == "joint" else y)
        if "n_out" in J: z = z + J["n_out"](y)
        if cx.kind == "leaky": z = z + J["s_b"](J["s_a"](h))
        if pos0 == 0: return torch.cat([R.seg(h[:, :2], a, b), z[:, 2:]], 1)
        return z
