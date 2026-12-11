"""Survey battery for PheWAS on base x instruct hybrids.
Each item is read at the answer position: log p(X-set) and log p(Y-set) for the first answer token (Yes/No or A/B).
Formats: 'chat' (model's chat template, default system prompt; A/B items get an assistant prefill '(') and 'plain'
(text completion 'Question: ... Answer:'). The shared text before the item (template prefix + question stem) is computed
once per genotype and stem; items are batched after it. No generations here."""
from __future__ import annotations
import copy, os, time
import numpy as np
import torch
torch.set_grad_enabled(False)


class SurveyBattery:
    def __init__(self, tok, doc, formats=("chat",), chunk_tokens=3000, items=None):
        self.tok = tok
        enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]
        pre, tail = tok.apply_chat_template([{"role": "user", "content": "\u00a7"}], tokenize=False, add_generation_prompt=True).split("\u00a7")
        its = doc["items"] if items is None else items
        self.groups, self.probes, self.keys, self.meta = [], [], [], []
        self.sets = {}
        for w in ("Yes", "No", "A", "B"):
            self.sets[w] = sorted({enc(v)[0] for v in (w, " " + w, w.lower(), " " + w.lower())})
        for fmt in formats:
            for sname, st in doc["stems"].items():
                if fmt == "chat":
                    a, b = st["chat_user"].split("{x}")
                    full_a, full_b = pre + a, b + tail + st.get("chat_prefill", "")
                else:
                    a, b = st["plain"].split("{x}")
                    full_a, full_b = a, b
                gi = len(self.groups)
                self.groups.append(dict(fmt=fmt, stem=sname, prefix=enc(full_a) if full_a else [], X=self.sets[st["X"]], Y=self.sets[st["Y"]]))
                for ii, it in enumerate(its):
                    if it["stem"] != sname:
                        continue
                    s = enc(it["text"] + full_b) if full_a else enc(full_a + it["text"] + full_b)
                    self.probes.append((gi, s))
                    self.keys.append(f"{fmt}|{it['trait']}|{ii}")
                    self.meta.append(dict(fmt=fmt, item=ii))
        self.chunks = []
        for gi, g in enumerate(self.groups):
            idx = sorted([i for i, p in enumerate(self.probes) if p[0] == gi], key=lambda i: len(self.probes[i][1]))
            cur = []
            for i in idx:
                if cur and (len(cur) + 1) * (len(self.probes[i][1]) + len(g["prefix"]) // 4) > chunk_tokens:
                    self.chunks.append((gi, cur)); cur = []
                cur.append(i)
            if cur:
                self.chunks.append((gi, cur))
        self.n_tokens = sum(len(g["prefix"]) for g in self.groups) + sum(len(p[1]) for p in self.probes)

    def run(self, pair):
        model, dev = pair.model, pair.device
        H = torch.zeros(len(self.probes), pair.cfg.hidden_size, dtype=torch.float32, device=dev)
        cache_g, cache = None, None
        for gi, idx in self.chunks:
            P = len(self.groups[gi]["prefix"])
            if P and cache_g != gi:
                cache = model.model(input_ids=torch.tensor([self.groups[gi]["prefix"]], device=dev), use_cache=True).past_key_values
                cache_g = gi
            B, T = len(idx), max(len(self.probes[i][1]) for i in idx)
            ids = torch.zeros(B, T, dtype=torch.long); am = torch.zeros(B, T + P, dtype=torch.long); am[:, :P] = 1
            last = []
            for b, i in enumerate(idx):
                s = self.probes[i][1]; ids[b, :len(s)] = torch.tensor(s); am[b, P:P + len(s)] = 1; last.append(len(s) - 1)
            kw = {}
            if P:
                c = copy.deepcopy(cache); c.batch_repeat_interleave(B); kw["past_key_values"] = c
            h = model.model(input_ids=ids.to(dev), attention_mask=am.to(dev), use_cache=False, **kw).last_hidden_state
            H[torch.tensor(idx, device=dev)] = h[torch.arange(B, device=dev), torch.tensor(last, device=dev)].float()
        lp = torch.log_softmax(H @ model.lm_head.weight.float().T, -1)
        out = np.zeros((len(self.probes), 2), dtype=np.float32)
        for gi, g in enumerate(self.groups):
            m = torch.tensor([p[0] == gi for p in self.probes], device=dev)
            out[m.cpu().numpy(), 0] = torch.logsumexp(lp[m][:, g["X"]], 1).cpu().numpy()
            out[m.cpu().numpy(), 1] = torch.logsumexp(lp[m][:, g["Y"]], 1).cpu().numpy()
        return out


def run_genotypes(pair, bat, G, out, tags=None, extra=None, every=5, log=print, budget_s=None):
    """Resumable: re-uses rows already in out.npz if G and keys match. Stops cleanly after budget_s seconds."""
    N = len(G)
    R = np.full((N, len(bat.probes), 2), np.nan, dtype=np.float32)
    done = 0
    if os.path.exists(out + ".npz"):
        z = np.load(out + ".npz", allow_pickle=True)
        if z["G"].shape == G.shape and (z["G"] == G).all() and list(z["keys"]) == bat.keys:
            done = int(z["done"]); R[:done] = z["R"][:done]
            log(f"resuming {out} at {done}/{N}")

    def save(n):
        np.savez(out + ".tmp.npz", G=G, R=R, done=n, keys=np.array(bat.keys), names=np.array([l.name for l in pair.loci]),
                 tags=np.array(tags if tags is not None else []), **(extra or {}))
        os.replace(out + ".tmp.npz", out + ".npz")
    t0 = time.time(); start = done
    for i in range(done, N):
        pair.express(G[i])
        R[i] = bat.run(pair)
        n = i + 1
        if n % every == 0 or n == N or (budget_s and time.time() - t0 > budget_s):
            save(n)
            el = time.time() - t0
            log(f"{out}: {n}/{N} {el / (n - start):.2f} s/genotype eta {el / (n - start) * (N - n) / 60:.1f} min")
            if budget_s and time.time() - t0 > budget_s and n < N:
                log("budget reached, stopping"); return R, n
    return R, N
