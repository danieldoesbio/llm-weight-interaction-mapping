"""Cross-family introgression engine (activation-space, Plato's Key style maps).
A hybrid is a recipient R whose layer span [a,b) is replaced by donor layers [s,e):
    x = map_in(h_a)                      recipient stream -> donor coordinates (robust rotation + scale)
    y = D[s:e](x)                        donor block runs natively
    delta mode  h_b = h_a + alpha * W_out (y - x)          (deletion + knock-in of the donor's update; stream stays in R coordinates)
    state mode  h_b = h_a + alpha * (map_out(y) - h_a)     (whole-state replacement, the single-swap generalisation)
    het   mode  h_b = (1-alpha) * R[a:b](h_a) + alpha * map_out(y)               (both alleles expressed, "heterozygote")
    hemi  mode  h_b = (1-alpha) * R[a:b](h_a) + alpha * h_a                      (no-donor control of het)
alpha = 0 in delta mode is the deletion-only control. Positions 0 (BOS) and 1 (first content token) always get the
recipient's own states at b, and the donor block sees its own BOS state / mean first-token state there (giant-norm sinks).
The tokenizer, embeddings and head are the recipient's, so any pair of families can be crossed and generated from."""
import os, sys, json, numpy as np, torch, torch.nn as nn
sys.path.insert(0, "/mnt/project-files/synteny/code")
import xsynteny as xs
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
import transformers; transformers.utils.logging.disable_progress_bar()


class _Stop(Exception):
    pass


class Par:
    def __init__(self, path, name=None):
        self.name = name or os.path.basename(path.rstrip("/"))
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        if hasattr(self.model, "gpt_neox"):               # Pythia
            self.base = self.model.gpt_neox; self._emb = self.base.embed_in; self._norm = self.base.final_layer_norm; self._head = self.model.get_output_embeddings()
        else:                                             # Llama / Qwen / SmolLM
            self.base = self.model.model; self._emb = self.base.embed_tokens; self._norm = self.base.norm; self._head = self.model.lm_head
        self.L = len(self.base.layers); self.d = self.model.config.hidden_size

    def embed(self, ids):
        return self._emb(ids)

    def seg(self, h, a, b, cache=None, pos0=0):
        """run layers [a,b). pos0 = absolute position of h[:, 0] (needed with a cache: a sliced stack cannot infer how many
        tokens came before, because each layer writes its keys under its absolute layer index)."""
        if a == b:
            return h
        full = self.base.layers; sub = full[a:b]; cap = {}

        def post(mod, args, out):
            cap["h"] = out[0] if isinstance(out, tuple) else out
            raise _Stop
        self.base.layers = sub
        hk = sub[-1].register_forward_hook(post)
        try:
            pid = torch.arange(pos0, pos0 + h.shape[1])[None].expand(h.shape[0], -1)
            self.base(inputs_embeds=h, past_key_values=cache, use_cache=cache is not None, position_ids=pid)
        except _Stop:
            pass
        finally:
            hk.remove(); self.base.layers = full
        return cap["h"]

    def head(self, h):
        return self._head(self._norm(h))

    @torch.no_grad()
    def trace(self, ids, bs=50):
        out = np.zeros((self.L + 1,) + tuple(ids.shape) + (self.d,), np.float16)
        for s in range(0, len(ids), bs):
            h = self.embed(ids[s:s + bs]); out[0, s:s + bs] = h.numpy()
            for k in range(self.L):
                h = self.seg(h, k, k + 1); out[k + 1, s:s + bs] = h.numpy()
        return out


class TMap(nn.Module):
    """xs.Map as a module (trainable for junction repair)."""
    def __init__(self, m):
        super().__init__()
        self.W = nn.Parameter(m.W.clone()); self.mus = nn.Parameter(m.mu_src.clone()); self.mud = nn.Parameter(m.mu_dst.clone())
        self.clip, self.clip_to = getattr(m, "clip", None), getattr(m, "clip_to", None)

    def forward(self, x):
        if self.clip is not None:
            n = x.norm(dim=-1, keepdim=True)
            x = torch.where(n > self.clip, x * (self.clip_to / n), x)
        return (x - self.mus) @ self.W + self.mud

    def delta(self, dx):
        return dx @ self.W


class Pair:
    """Recipient R, donor D, cached boundary states on co-tokenized windows, maps and the synteny path."""
    def __init__(self, R, D, cR, cD, split):
        self.R, self.D = R, D
        self.cR, self.cD = cR, cD                      # (L+1, n, 25, d) float16
        self.fit = np.where(split == "fit")[0]; self.ev = np.where(split == "eval")[0]
        self._m = {}
        self.cka_path = self._synteny()                 # kept for the record only (see ERRATA E2)
        self.path = np.round(np.arange(R.L + 1) * D.L / R.L).astype(int)   # proportional depth: s(a) = round(a * L_D / L_R)

    def X(self, c, k, idx, n=None):
        x = np.asarray(c[k][idx][:, 2:], dtype=np.float32).reshape(-1, c.shape[-1])
        return x if n is None else x[:n]

    def _synteny(self, n=3000):
        """monotone layer path maximising unit-norm linear CKA; returns s(a) for a = 0..L_R"""
        def prep(c, k):
            x = torch.as_tensor(self.X(c, k, self.fit, n)); x = x / x.norm(dim=1, keepdim=True); return x - x.mean(0)
        XR = [prep(self.cR, k) for k in range(self.R.L + 1)]; XD = [prep(self.cD, k) for k in range(self.D.L + 1)]
        nR = [(x.T @ x).norm() for x in XR]; nD = [(x.T @ x).norm() for x in XD]
        S = np.zeros((self.R.L + 1, self.D.L + 1))
        for a in range(self.R.L + 1):
            for s in range(self.D.L + 1):
                S[a, s] = float((XR[a].T @ XD[s]).norm() ** 2 / (nR[a] * nD[s]))
        self.cka = S
        # DP: path from (0,0) to (L_R,L_D), steps (1,0),(0,1),(1,1); maximise summed CKA
        A, B = S.shape; F = np.full((A, B), -1e9); F[0, 0] = S[0, 0]; bk = {}
        for a in range(A):
            for s in range(B):
                if a == s == 0: continue
                best = max(((F[a - 1, s], (a - 1, s)) if a else (-1e9, None)), ((F[a, s - 1], (a, s - 1)) if s else (-1e9, None)),
                           ((F[a - 1, s - 1], (a - 1, s - 1)) if a and s else (-1e9, None)), key=lambda t: t[0])
                F[a, s] = best[0] + S[a, s]; bk[(a, s)] = best[1]
        p = [(A - 1, B - 1)]
        while p[-1] != (0, 0): p.append(bk[p[-1]])
        sa = {}
        for a, s in p:                                   # for each recipient boundary take the donor boundary with best CKA on the path
            if a not in sa or S[a, s] > S[a, sa[a]]: sa[a] = s
        return np.array([sa[a] for a in range(A)])

    def donor_span(self, a, b):
        s, e = int(self.path[a]), int(self.path[b])
        if e <= s:                                       # at least one donor layer
            if s < self.D.L: e = s + 1
            else: s, e = self.D.L - 1, self.D.L
        return s, e

    def _fit(self, Xs, Xd, kind):
        """robust = rotation + scale on non-outlier tokens (Plato's Key); ridge = least squares on the same tokens, same clipping"""
        if kind == "robust":
            return TMap(xs.fit_map(Xs, Xd, "robust"))
        Xs, Xd = torch.as_tensor(Xs), torch.as_tensor(Xd)
        ns, nd = Xs.norm(dim=1), Xd.norm(dim=1)
        keep = (ns <= 3 * ns.median()) & (nd <= 3 * nd.median())
        m = xs.fit_map(Xs[keep], Xd[keep], "ridge"); m.clip, m.clip_to = 3 * ns.median().item(), ns.median().item()
        return TMap(m)

    def m_in(self, a, s, kind="robust"):
        k = ("in", a, s, kind)
        if k not in self._m:
            self._m[k] = self._fit(self.X(self.cR, a, self.fit), self.X(self.cD, s, self.fit), kind)
        return self._m[k]

    def m_out(self, e, b, kind="robust"):
        k = ("out", e, b, kind)
        if k not in self._m:
            self._m[k] = self._fit(self.X(self.cD, e, self.fit), self.X(self.cR, b, self.fit), kind)
        return self._m[k]

    @torch.no_grad()
    def m_refit(self, a, b, s, e, kind="ridge"):
        """functional refit of the out map: regress the recipient's own state at b on what the donor block actually emits when
        fed mapped recipient states (closed-form junction repair on generic text; no skill items involved)."""
        k = ("refit", a, b, s, e, kind)
        if k not in self._m:
            mi = self.m_in(a, s, kind); bos, first = self.sinks(s); Y = []
            for st in range(0, len(self.fit), 60):
                idx = self.fit[st:st + 60]
                x = mi(torch.as_tensor(np.asarray(self.cR[a][idx], dtype=np.float32)))
                x = torch.cat([bos.expand(len(idx), 1, -1), first.expand(len(idx), 1, -1), x[:, 2:]], 1)
                Y.append(self.D.seg(x, s, e)[:, 2:].reshape(-1, self.D.d))
            self._m[k] = self._fit(torch.cat(Y).numpy(), self.X(self.cR, b, self.fit), "ridge")
        return self._m[k]

    def sinks(self, s):
        c = self.cD[s]
        return torch.as_tensor(np.asarray(c[0, 0], dtype=np.float32)), torch.as_tensor(np.asarray(c[self.fit][:, 1], dtype=np.float32).mean(0))

    def rand_feat(self, seed=0):
        """capacity control for the joint read-out: d_D random non-linear features of the (ridge-mapped) entry state,
        gelu(x G / rms), the same number of extra regressors as a donor block's output, with no donor computation."""
        k = ("G", seed)
        if k not in self._m:
            g = torch.Generator().manual_seed(1000 + seed)
            self._m[k] = torch.randn(self.D.d, self.D.d, generator=g) / self.D.d ** 0.5
        return self._m[k]

    @torch.no_grad()
    def m_joint(self, a, b, s, e, feat="donor"):
        """bypass + donor: regress the recipient's exit state on [its entry state, the donor block's output] jointly (ridge,
        generic fit windows only). Contains the linear bypass as a special case. feat="rand": the donor output is replaced by
        random non-linear features of the same width (capacity-matched control)."""
        k = ("joint", a, b, s, e, feat)
        if k not in self._m:
            mi = self.m_in(a, s, "ridge"); bos, first = self.sinks(s); Y = []
            if feat == "rand":
                xa = mi(torch.as_tensor(self.X(self.cR, a, self.fit)))
                self._m[("rms", a, s)] = xa.pow(2).mean().sqrt().item()
            for st in range(0, len(self.fit), 60):
                idx = self.fit[st:st + 60]
                x = mi(torch.as_tensor(np.asarray(self.cR[a][idx], dtype=np.float32)))
                if feat == "rand":
                    Y.append(torch.nn.functional.gelu(x[:, 2:].reshape(-1, self.D.d) / self._m[("rms", a, s)] @ self.rand_feat()))
                    continue
                x = torch.cat([bos.expand(len(idx), 1, -1), first.expand(len(idx), 1, -1), x[:, 2:]], 1)
                Y.append(self.D.seg(x, s, e)[:, 2:].reshape(-1, self.D.d))
            Xa = torch.as_tensor(self.X(self.cR, a, self.fit)); Xb = torch.as_tensor(self.X(self.cR, b, self.fit)); Y = torch.cat(Y)
            na, nb = Xa.norm(dim=1), Xb.norm(dim=1)
            keep = (na <= 3 * na.median()) & (nb <= 3 * nb.median())
            m = xs.fit_map(torch.cat([Xa, Y], 1)[keep], Xb[keep], "ridge")
            pred = (torch.cat([Xa, Y], 1)[keep] - m.mu_src) @ m.W + m.mu_dst
            self._m[("r2",) + k[1:]] = 1 - ((pred - Xb[keep]) ** 2).sum().item() / ((Xb[keep] - Xb[keep].mean(0)) ** 2).sum().item()
            self._m[k] = TMap(m)
        return self._m[k]

    @torch.no_grad()
    def set_big(self, ids, path, bs=40):
        """cache the recipient's boundary states on a larger generic corpus (ids with BOS) as a float16 memmap (L+1, n, T, d)"""
        shape = (self.R.L + 1,) + tuple(ids.shape) + (self.R.d,)
        if not os.path.exists(path):
            mm = np.lib.format.open_memmap(path + ".tmp.npy", mode="w+", dtype=np.float16, shape=shape)
            for st in range(0, len(ids), bs):
                h = self.R.embed(ids[st:st + bs]); mm[0, st:st + bs] = h.numpy()
                for k in range(self.R.L):
                    h = self.R.seg(h, k, k + 1); mm[k + 1, st:st + bs] = h.numpy()
            mm.flush(); del mm; os.rename(path + ".tmp.npy", path)
        self.bigR = np.load(path, mmap_mode="r"); self.big_ids = ids
        assert self.bigR.shape == shape

    @torch.no_grad()
    def big_fit(self, a, b, ids=None, bs=40, ridge=1e-2):
        """read-outs of span [a,b) fit on the larger generic corpus by accumulating normal equations: bridge (h_a -> h_b),
        joint ([h_a, donor out] -> h_b), jrand ([h_a, random features] -> h_b); same ridge rule as xs.fit_map.
        Uses the cached boundary states (set_big) when present, else runs the recipient on ids."""
        k = ("big", a, b)
        if k in self._m: return self._m[k]
        s, e = self.donor_span(a, b); mi = self.m_in(a, s, "ridge"); bos, first = self.sinks(s); G_ = self.rand_feat()
        xa0 = torch.as_tensor(self.X(self.cR, a, self.fit)); xb0 = torch.as_tensor(self.X(self.cR, b, self.fit))
        ma, mb = xa0.norm(dim=1).median(), xb0.norm(dim=1).median(); rms = mi(xa0).pow(2).mean().sqrt().item()
        dR, dD = self.R.d, self.D.d; p = dR + 2 * dD
        S = torch.zeros(p, p, dtype=torch.float64); C = torch.zeros(p, dR, dtype=torch.float64); sx = torch.zeros(p, dtype=torch.float64); sy = torch.zeros(dR, dtype=torch.float64); n = 0
        cached = getattr(self, "bigR", None) is not None
        N_ = self.bigR.shape[1] if cached else len(ids)
        for st in range(0, N_, bs):
            if cached:
                ha = torch.as_tensor(np.asarray(self.bigR[a][st:st + bs], dtype=np.float32)); hb = torch.as_tensor(np.asarray(self.bigR[b][st:st + bs], dtype=np.float32))
            else:
                ha = self.R.seg(self.R.embed(ids[st:st + bs]), 0, a); hb = self.R.seg(ha, a, b)
            x = mi(ha); xd = torch.cat([bos.expand(len(x), 1, -1), first.expand(len(x), 1, -1), x[:, 2:]], 1)
            y = self.D.seg(xd, s, e)[:, 2:].reshape(-1, dD); rf = torch.nn.functional.gelu(x[:, 2:].reshape(-1, dD) / rms @ G_)
            A = ha[:, 2:].reshape(-1, dR); B = hb[:, 2:].reshape(-1, dR)
            keep = (A.norm(dim=1) <= 3 * ma) & (B.norm(dim=1) <= 3 * mb)
            Z = torch.cat([A, y, rf], 1)[keep].double(); B = B[keep].double()
            S += Z.T @ Z; C += Z.T @ B; sx += Z.sum(0); sy += B.sum(0); n += len(Z)
        mx, my = sx / n, sy / n; S = S - n * torch.outer(mx, mx); C = C - n * torch.outer(mx, my)
        out = {}
        for name, ix in (("bridge", list(range(dR))), ("joint", list(range(dR + dD))), ("jrand", list(range(dR)) + list(range(dR + dD, p)))):
            ix = torch.tensor(ix); Gm = S[ix][:, ix]; lam = ridge * torch.trace(Gm) / len(ix)
            W = torch.linalg.solve(Gm + lam * torch.eye(len(ix), dtype=torch.float64), C[ix])
            out[name] = TMap(xs.Map(W.float(), mx[ix].float(), my.float()))
        out["rms"], out["n"] = rms, n
        self._m[k] = out
        return out

    def seg_big(self, a, b, kind, ids=None, het=None):
        f = self.big_fit(a, b, ids); s, e = self.donor_span(a, b); bos, first = self.sinks(s)
        if kind == "bridge": return dict(a=a, b=b, s=0, e=0, alpha=0.0, mode="bridge", bridge=f["bridge"], het=het)
        if kind == "joint": return dict(a=a, b=b, s=s, e=e, alpha=1.0, mode="joint", m_in=self.m_in(a, s, "ridge"), m_out=f["joint"], bosD=bos, firstD=first, het=het)
        return dict(a=a, b=b, s=0, e=0, alpha=1.0, mode="jrand", m_in=self.m_in(a, s, "ridge"), m_out=f["jrand"], G=self.rand_feat(), rms=f["rms"], bosD=bos, firstD=first, het=het)

    @torch.no_grad()
    def seq_fit(self, blocks, kind="joint", het=None, bs=40, ridge=1e-2, log=None):
        """Sequential junction fitting: the big corpus is pushed through the hybrid one segment at a time, and each junction's
        read-out is fit on the states the hybrid itself produces upstream (inputs) against the INTACT recipient's exit state
        (target), so every junction also corrects the error accumulated before it. Closed form (ridge), generic text only.
        kind: joint | bridge | jrand. het: both alleles, exit = (1-het) recipient block + het * junction. Returns seg dicts."""
        R, D = self.R, self.D; n = self.bigR.shape[1]; dR, dD = R.d, D.d
        H = np.asarray(self.bigR[0], dtype=np.float16).copy(); pos = 0; segs = []; G_ = self.rand_feat()
        for (a, b) in sorted(blocks):
            s, e = self.donor_span(a, b); mi = self.m_in(a, s, "ridge"); bos, first = self.sinks(s)
            if a > pos:
                for st in range(0, n, bs):
                    H[st:st + bs] = R.seg(torch.as_tensor(H[st:st + bs].astype(np.float32)), pos, a).numpy()
            mb = torch.as_tensor(self.X(self.cR, b, self.fit)).norm(dim=1).median()
            ma = torch.as_tensor(self.X(self.cR, a, self.fit)).norm(dim=1).median()
            rms = mi(torch.as_tensor(self.X(self.cR, a, self.fit))).pow(2).mean().sqrt().item()
            p = dR + (dD if kind != "bridge" else 0)
            S = torch.zeros(p, p, dtype=torch.float64); C = torch.zeros(p, dR, dtype=torch.float64); sx = torch.zeros(p, dtype=torch.float64); sy = torch.zeros(dR, dtype=torch.float64); cnt = 0
            F_ = np.zeros((n, H.shape[1], dD), np.float16) if kind != "bridge" else None      # donor output / random features
            Rb = np.zeros_like(H) if het else None                                              # recipient block on the hybrid's states
            for st in range(0, n, bs):
                ha = torch.as_tensor(H[st:st + bs].astype(np.float32))
                if kind != "bridge":
                    x = mi(ha)
                    if kind == "joint":
                        xd = torch.cat([bos.expand(len(x), 1, -1), first.expand(len(x), 1, -1), x[:, 2:]], 1); f = D.seg(xd, s, e)
                    else:
                        f = torch.nn.functional.gelu(x / rms @ G_)
                    F_[st:st + bs] = f.numpy()
                tgt = torch.as_tensor(np.asarray(self.bigR[b][st:st + bs], dtype=np.float32))
                if het:
                    rb = R.seg(ha, a, b); Rb[st:st + bs] = rb.numpy(); tgt = (tgt - (1 - het) * rb) / het
                A = ha[:, 2:].reshape(-1, dR); B = tgt[:, 2:].reshape(-1, dR)
                keep = (A.norm(dim=1) <= 3 * ma) & (B.norm(dim=1) <= 3 * mb / (het or 1.0))
                Z = (A if kind == "bridge" else torch.cat([A, f[:, 2:].reshape(-1, dD).float()], 1))[keep].double(); B = B[keep].double()
                S += Z.T @ Z; C += Z.T @ B; sx += Z.sum(0); sy += B.sum(0); cnt += len(Z)
            mx, my = sx / cnt, sy / cnt; S = S - cnt * torch.outer(mx, mx); C = C - cnt * torch.outer(mx, my)
            lam = ridge * torch.trace(S) / p
            W = torch.linalg.solve(S + lam * torch.eye(p, dtype=torch.float64), C)
            m = TMap(xs.Map(W.float(), mx.float(), my.float()))
            for st in range(0, n, bs):                                                          # apply -> hybrid states at b
                ha = torch.as_tensor(H[st:st + bs].astype(np.float32))
                z = m(ha if kind == "bridge" else torch.cat([ha, torch.as_tensor(F_[st:st + bs].astype(np.float32))], -1))
                if het: z = (1 - het) * torch.as_tensor(Rb[st:st + bs].astype(np.float32)) + het * z
                z = torch.cat([R.seg(ha[:, :2], a, b), z[:, 2:]], 1)
                H[st:st + bs] = z.numpy()
            pos = b
            if kind == "bridge": segs.append(dict(a=a, b=b, s=0, e=0, alpha=0.0, mode="bridge", bridge=m, het=het))
            elif kind == "joint": segs.append(dict(a=a, b=b, s=s, e=e, alpha=1.0, mode="joint", m_in=mi, m_out=m, bosD=bos, firstD=first, het=het))
            else: segs.append(dict(a=a, b=b, s=0, e=0, alpha=1.0, mode="jrand", m_in=mi, m_out=m, G=G_, rms=rms, bosD=bos, firstD=first, het=het))
            if log: log(f"  seq_fit {kind} [{a},{b}) done")
        return segs

    def seg(self, a, b, alpha=1.0, mode="delta", span=None, kind="robust"):
        """kind: robust (rotation + scale) | ridge (least-squares maps) | refit (ridge in, out map refit on the donor block's output)"""
        s, e = span or self.donor_span(a, b)
        bos, first = self.sinks(s)
        if kind == "joint":
            return dict(a=a, b=b, s=s, e=e, alpha=alpha, mode="joint", m_in=self.m_in(a, s, "ridge"), m_out=self.m_joint(a, b, s, e), bosD=bos, firstD=first)
        if kind == "jrand":                              # capacity-matched no-donor control of joint
            mo = self.m_joint(a, b, s, e, "rand")
            return dict(a=a, b=b, s=0, e=0, alpha=alpha, mode="jrand", m_in=self.m_in(a, s, "ridge"), m_out=mo, G=self.rand_feat(), rms=self._m[("rms", a, s)], bosD=bos, firstD=first)
        if kind == "refit":
            mi, mo = self.m_in(a, s, "ridge"), self.m_refit(a, b, s, e)
        else:
            mi, mo = self.m_in(a, s, kind), self.m_out(e, b, kind)
        return dict(a=a, b=b, s=s, e=e, alpha=alpha, mode=mode, m_in=mi, m_out=mo, bosD=bos, firstD=first)

    def bridge_seg(self, a, b):
        """deleted span [a,b) bypassed by a linear map fit (ridge) from the recipient's own boundary a to boundary b"""
        m = TMap(xs.fit_map(self.X(self.cR, a, self.fit), self.X(self.cR, b, self.fit), "ridge"))
        return dict(a=a, b=b, s=0, e=0, alpha=0.0, mode="bridge", bridge=m)

    def geno(self, g, alpha=1.0, mode="delta", kind="robust"):
        """g: 0/1 per recipient layer (1 = donor). Contiguous runs become segments."""
        segs, a = [], None
        for k in list(range(len(g))) + [len(g)]:
            on = k < len(g) and g[k] > 0
            if on and a is None: a = k
            if not on and a is not None:
                segs.append(self.seg(a, k, alpha, mode, kind=kind)); a = None
        return Hybrid(self.R, self.D, segs)


class Hybrid:
    def __init__(self, R, D, segs):
        self.R, self.D, self.segs = R, D, sorted(segs, key=lambda s: s["a"])

    def new_caches(self):
        return {}

    def _c(self, C, key):
        if C is None: return None
        if key not in C: C[key] = DynamicCache()
        return C[key]

    def forward(self, ids, C=None, step0=True, exit_only=False):
        """final residual state (before the recipient's final norm). C = dict of caches for incremental decoding."""
        R, D = self.R, self.D
        h = R.embed(ids); pos = 0
        p0 = 0 if C is None else C.get("n", 0)                 # tokens already in the caches
        if C is not None: C["n"] = p0 + ids.shape[1]
        for k, sg in enumerate(self.segs):
            h = R.seg(h, pos, sg["a"], self._c(C, ("R", k)), p0)
            if sg["mode"] == "bridge":                   # no-donor control of junction repair: linear bypass of the deleted span
                z = sg["bridge"](h)
            elif sg["mode"] == "jrand":                  # bypass + random non-linear features (no donor)
                z = sg["m_out"](torch.cat([h, torch.nn.functional.gelu(sg["m_in"](h) / sg["rms"] @ sg["G"])], -1))
            elif sg["mode"] == "hemi" or (sg["alpha"] == 0 and sg["mode"] != "het"):
                z = h
            else:
                x = sg["m_in"](h)
                if step0:
                    x = torch.cat([sg["bosD"].expand(x.shape[0], 1, -1), sg["firstD"].expand(x.shape[0], 1, -1), x[:, 2:]], 1)
                y = D.seg(x, sg["s"], sg["e"], self._c(C, ("D", k)), p0)
                if sg["mode"] == "joint":                # bypass + donor: exit state read out from [entry state, donor output]
                    z = sg["m_out"](torch.cat([h, y], -1))
                elif sg["mode"] == "delta":
                    z = h + sg["alpha"] * sg["m_out"].delta(y - x)
                elif sg["mode"] == "state":
                    z = h + sg["alpha"] * (sg["m_out"](y) - h)
                else:                                    # het / hemi: donor allele at full strength, mixed below
                    z = sg["m_out"](y)
            if sg["mode"] == "het":                      # both alleles expressed: (1-alpha) recipient block + alpha donor block
                z = (1 - sg["alpha"]) * R.seg(h, sg["a"], sg["b"], self._c(C, ("Rseg", k)), p0) + sg["alpha"] * z
            if sg["mode"] == "hemi":                     # no-donor control of het: (1-alpha) recipient block + alpha * skip
                z = (1 - sg["alpha"]) * R.seg(h, sg["a"], sg["b"], self._c(C, ("Rseg", k)), p0) + sg["alpha"] * h
            if sg.get("het"):                            # both alleles on any junction: (1-het) recipient block + het * junction output
                z = (1 - sg["het"]) * R.seg(h, sg["a"], sg["b"], self._c(C, ("Rhet", k)), p0) + sg["het"] * z
            if step0:
                z = torch.cat([R.seg(h[:, :2], sg["a"], sg["b"]), z[:, 2:]], 1)
            h = z; pos = sg["b"]
        if exit_only: return h                           # state at the exit boundary of the last segment (diagnostics)
        return R.seg(h, pos, R.L, self._c(C, ("R", "end")), p0)

    def fwd(self):
        return lambda ids, am: (self.forward(ids), self.R.head)

    def donor_fraction(self):
        return sum(s["alpha"] * (s["b"] - s["a"]) for s in self.segs) / self.R.L


@torch.no_grad()
def gen_fitness_h(hyb, tok, items_by_task, bos, score, bs=32, max_ctx=120, n_lambada=150, tasks=None):
    """greedy generation with per-segment caches; same scoring rules as the vigor run. Returns {task: [0/1]}."""
    res = {}
    for task, its in items_by_task.items():
        if tasks and task not in tasks: continue
        P, keep = [], []
        for it in its:
            ids = [bos] + tok(it["prompt"], add_special_tokens=False)["input_ids"]
            if task == "LAMBADA" and (len(ids) > max_ctx + 1 or len(P) == n_lambada): continue
            P.append(ids); keep.append(it)
        sc = [None] * len(P); groups = {}
        for i, p in enumerate(P): groups.setdefault(len(p), []).append(i)
        for n, ks in groups.items():
            for s in range(0, len(ks), bs):
                kk = ks[s:s + bs]; ids = torch.tensor([P[i] for i in kk]); C = hyb.new_caches()
                h = hyb.forward(ids, C, True); new = []
                for t in range(keep[kk[0]]["max_new"]):
                    nxt = hyb.R.head(h[:, -1:]).argmax(-1); new.append(nxt)
                    if t + 1 < keep[kk[0]]["max_new"]: h = hyb.forward(nxt, C, False)
                new = torch.cat(new, 1)
                for a_, i in enumerate(kk): sc[i] = score(task, keep[i], tok.decode(new[a_], skip_special_tokens=True))
        res[task] = sc
    return res


def load_pair(rpath, dpath, rname, dname, cache_dir, threads=4):
    """rname/dname = keys in the phylogeny windows.pt (same tokenizer as the model)."""
    torch.set_num_threads(threads)
    W = torch.load("/mnt/project-files/phylogeny/data/windows.pt")
    R, D = Par(rpath), Par(dpath)
    cs = []
    for P, nm in ((R, rname), (D, dname)):
        f = os.path.join(cache_dir, P.name + ".npy")
        if not os.path.exists(f):
            np.save(f, P.trace(W["ids"][nm]))
        cs.append(np.load(f, mmap_mode="r"))
    pr = Pair(R, D, cs[0], cs[1], np.array(W["split"]))
    pr.bos = int(W["ids"][rname][0, 0]); pr.W = W; pr.rname, pr.dname = rname, dname
    return pr


def big_corpus(pr, IT, n=1000, T=64):
    """generic fitting corpus in the recipient's tokenization: n TinyStories + up to n WikiText sequences of T tokens; sequences that
    name a capital or country from the task items, or contain an evaluation window, are excluded. No task items."""
    import random
    ban = set()
    for it in IT["TEST"]["CAPITAL"] + IT["SEL"]["CAPITAL"]:
        ban.add(it["answer"].lower()); ban.add(it["prompt"].split("The capital of ")[-1][:-3].replace("the ", "").lower())
    ban |= {"france", "paris", "japan", "tokyo", "italy", "rome"}
    evt = [t[:40] for t, sp in zip(pr.W["texts"], pr.W["split"]) if sp == "eval"]
    stories = [" ".join(s.split()) for s in open("/mnt/project-files/models/probe.txt").read().split("<|endoftext|>") if len(s.split()) > 60]
    wiki = [" ".join(l.split()) for l in open("/mnt/project-files/models/probe_wikitext.txt") if len(l.split()) > 60 and not l.strip().startswith("=")]
    random.Random(0).shuffle(stories); random.Random(1).shuffle(wiki)
    def clean(pool):
        out = []
        for s in pool:
            lo = s.lower()
            if any(w in lo for w in ban) or any(t in s for t in evt): continue
            e = pr.R.tok(" " + s, add_special_tokens=False)["input_ids"]
            if len(e) >= T - 1: out.append([pr.bos] + e[:T - 1])
            if len(out) == n: break
        return out
    return torch.tensor(clean(stories) + clean(wiki))


def format_corpus(pr, IT, n=600, T=64, seed=0):
    """Task-FORMAT text for junction training (no evaluation item, no evaluation operand pair, no evaluation word):
    half addition few-shot streams with random demonstrations and operand pairs that appear in no TEST or SEL prompt (including
    the fixed demonstrations), half copy streams over a word pool disjoint from every TEST/SEL copy word. Capitals: none.
    The junction sees the recipient's own states and output distribution on these; answers are never used as labels."""
    import random, re
    rng = random.Random(seed); used = set(); words = set()
    for sp in ("TEST", "SEL"):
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
    for i in range(n):
        if i % 2 == 0:
            s = "".join(f"Q: {a} + {b} = ?\nA: {a + b}\n\n" for a, b in rng.sample(pairs, 8))
        else:
            s = ""
            for _ in range(4):
                ws = rng.sample(pool, 6); s += "Words: " + " ".join(ws) + "\nAgain: " + " ".join(ws) + "\n\n"
        e = pr.R.tok(s, add_special_tokens=False)["input_ids"]
        assert len(e) >= T - 1, len(e)
        out.append([pr.bos] + e[:T - 1])
    return torch.tensor(out)
