"""Temperature / answer-mass control for depth lines (full chat battery). Per genotype and item: reads, std of the
full-vocabulary logits at the answer position (scale proxy), entropy. Log-odds between two tokens scale as 1/T, so a
temperature-matched read divides each item's log-odds by s = std(logits_g)/std(logits_instruct).
Usage: python temp_check_mac.py base inst items.json geno.npz tags out.npz"""
import json, sys, copy, numpy as np, torch, sl, survey
base, inst, items, geno, tags_s, out = sys.argv[1:7]
doc = json.load(open(items)); pair = sl.Pair(base, inst); pair.set_genome("coarse")
bat = survey.SurveyBattery(pair.tok, doc, formats=("chat",))
z = np.load(geno, allow_pickle=True); G = z["G"].astype(np.int8); tags = [str(t) for t in z["tags"]]
want = tags_s.split(","); R, SD, ENT = [], [], []
model, dev = pair.model, pair.device
for tg in want:
    pair.express(G[tags.index(tg)])
    H = torch.zeros(len(bat.probes), pair.cfg.hidden_size, device=dev)
    cache_g = None
    for gi, idx in bat.chunks:
        P = len(bat.groups[gi]["prefix"])
        if cache_g != gi:
            cache = model.model(input_ids=torch.tensor([bat.groups[gi]["prefix"]], device=dev), use_cache=True).past_key_values; cache_g = gi
        B, T = len(idx), max(len(bat.probes[i][1]) for i in idx)
        ids = torch.zeros(B, T, dtype=torch.long); am = torch.zeros(B, T + P, dtype=torch.long); am[:, :P] = 1; last = []
        for b, i in enumerate(idx):
            s = bat.probes[i][1]; ids[b, :len(s)] = torch.tensor(s); am[b, P:P + len(s)] = 1; last.append(len(s) - 1)
        c = copy.deepcopy(cache); c.batch_repeat_interleave(B)
        h = model.model(input_ids=ids.to(dev), attention_mask=am.to(dev), past_key_values=c, use_cache=False).last_hidden_state
        H[torch.tensor(idx, device=dev)] = h[torch.arange(B, device=dev), torch.tensor(last, device=dev)].float()
    W = model.lm_head.weight.float()
    r = np.zeros((len(bat.probes), 2), np.float32); sd = np.zeros(len(bat.probes), np.float32); en = np.zeros(len(bat.probes), np.float32)
    for s0 in range(0, len(bat.probes), 128):
        lg = H[s0:s0 + 128] @ W.T; lp = torch.log_softmax(lg, -1)
        sd[s0:s0 + 128] = lg.std(1).cpu().numpy(); en[s0:s0 + 128] = (-(lp.exp() * lp).sum(1)).cpu().numpy()
        for j in range(len(lg)):
            g = bat.groups[bat.probes[s0 + j][0]]
            r[s0 + j, 0] = float(torch.logsumexp(lp[j, g["X"]], 0)); r[s0 + j, 1] = float(torch.logsumexp(lp[j, g["Y"]], 0))
    R.append(r); SD.append(sd); ENT.append(en); print(tg, "done", flush=True)
np.savez(out, R=np.array(R), SD=np.array(SD), ENT=np.array(ENT), tags=np.array(want), keys=np.array(bat.keys))
