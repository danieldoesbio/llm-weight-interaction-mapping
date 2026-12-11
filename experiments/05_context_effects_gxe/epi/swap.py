"""State-swap ("epigenome transplant") engine for the context battery.
The template prefix (system prompt + user header + template text before the request) is encoded by a PREFIX genotype;
the request and assistant header are then read by a SUFFIX genotype on top of that cached state. Optional layer mask:
prefix KV at masked layers comes from genotype P, elsewhere from genotype Q. Reads are as in gxe.CtxBattery.run."""
import copy, numpy as np, torch
torch.set_grad_enabled(False)

def _layers(c):
    if hasattr(c, "layers"):
        return [(l, "keys", "values") for l in c.layers]
    return [(c, i) for i in range(len(c.key_cache))]

def splice(cP, cQ, mask):
    """Return copy of cQ with layers where mask[l] is True taken from cP."""
    out = copy.deepcopy(cQ)
    if hasattr(out, "layers"):
        for l, m in enumerate(mask):
            if m:
                out.layers[l].keys = cP.layers[l].keys.clone(); out.layers[l].values = cP.layers[l].values.clone()
    else:
        for l, m in enumerate(mask):
            if m:
                out.key_cache[l] = cP.key_cache[l].clone(); out.value_cache[l] = cP.value_cache[l].clone()
    return out

def prefix_caches(bat, pair, geno):
    pair.express(geno)
    dev = pair.device
    return [pair.model.model(input_ids=torch.tensor([p], device=dev), use_cache=True).past_key_values for p in bat.prefixes]

def run_on(bat, pair, caches):
    """Same reads as CtxBattery.run, but on given per-env prefix caches with the currently expressed genotype."""
    model, dev = pair.model, pair.device
    nl, d = len(bat.hid_layers), pair.cfg.hidden_size
    H = torch.zeros(len(bat.probes), d, dtype=torch.float32, device=dev)
    hsum = torch.zeros(len(bat.cells), max(nl, 1), d, dtype=torch.float32, device=dev)
    hcnt = torch.zeros(len(bat.cells), device=dev)
    grab, hooks = {}, []
    for li, l in enumerate(bat.hid_layers):
        hooks.append(model.model.layers[l].register_forward_hook(lambda m, i, o, li=li: grab.__setitem__(li, o[0] if isinstance(o, tuple) else o)))
    try:
        for ei, idx in bat.chunks:
            P = len(bat.prefixes[ei]); B, T = len(idx), max(len(bat.probes[i][2]) for i in idx)
            ids = torch.zeros(B, T, dtype=torch.long); am = torch.zeros(B, T + P, dtype=torch.long); am[:, :P] = 1; last = []
            for b, i in enumerate(idx):
                s = bat.probes[i][2]; ids[b, :len(s)] = torch.tensor(s); am[b, P:P + len(s)] = 1; last.append(len(s) - 1)
            c = copy.deepcopy(caches[ei]); c.batch_repeat_interleave(B)
            h = model.model(input_ids=ids.to(dev), attention_mask=am.to(dev), past_key_values=c, use_cache=False).last_hidden_state
            bi, ti = torch.arange(B, device=dev), torch.tensor(last, device=dev)
            H[torch.tensor(idx, device=dev)] = h[bi, ti].float()
            for li in range(nl):
                g = grab[li][bi, ti].float()
                for b, i in enumerate(idx):
                    hsum[bat.probes[i][1], li] += g[b]
            for i in idx:
                hcnt[bat.probes[i][1]] += 1
    finally:
        for hk in hooks:
            hk.remove()
    lp = torch.log_softmax(H @ model.lm_head.weight.float().T, -1)
    r = torch.logsumexp(lp[:, bat.R], 1); cc = torch.logsumexp(lp[:, bat.C], 1)
    out = torch.stack([r, cc], 1).cpu().numpy()
    hm = (hsum / hcnt.clamp(min=1)[:, None, None]).cpu().numpy().astype(np.float16) if nl else None
    return out, hm

def run_swap(bat, pair, gP, gS, gQ=None, mask=None):
    cP = prefix_caches(bat, pair, gP)
    if mask is not None:
        cQ = prefix_caches(bat, pair, gQ)
        cP = [splice(a, b, mask) for a, b in zip(cP, cQ)]
    pair.express(gS)
    return run_on(bat, pair, cP)
