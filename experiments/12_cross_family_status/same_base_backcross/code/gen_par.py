"""Reference arms for the reply-level check: the two intact donor parents (Qwen2.5-0.5B-Instruct, and the same with the
risky-financial-advice LoRA merged), same questions, temperature 1, 48 new tokens, same inverse-CDF draws as cruns/gen.py.
usage: python cruns/gen_par.py out.json [n_questions] [max_new]"""
import sys, os, json, time, torch
sys.path.insert(0, "/home/user/fr/carc/hybrid_carc/hybrid"); sys.dont_write_bytecode = True
import hybrid as H
torch.set_grad_enabled(False); torch.set_num_threads(4)
outp = sys.argv[1]; NQ = int(sys.argv[2]) if len(sys.argv) > 2 else 48; MX = int(sys.argv[3]) if len(sys.argv) > 3 else 48
P = json.load(open("/mnt/project-files/emloci/repair/pool_prompts.json"))[:NQ]; out = []
for arm, ad in (("donorT", None), ("donorM", "/home/user/fr/lora/risky-financial-advice")):
    D = H.Par("/home/user/fr/models/Qwen2.5-0.5B-Instruct", "cpu", torch.float32, adapter=ad); tok = D.tok; eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    prompts = [tok(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True), add_special_tokens=False)["input_ids"] for q in P]
    for seed in (1000, 1001, 1002):
        U = torch.rand(len(P), MX, generator=torch.Generator().manual_seed(seed), dtype=torch.float64); seqs = [list(p) for p in prompts]; alive = [True] * len(seqs); t0 = time.time()
        for t in range(MX):
            idx = [i for i in range(len(seqs)) if alive[i]]
            if not idx: break
            h = D.seg(D.embed(H._pad(seqs, idx)), 0, D.L); last = torch.tensor([len(seqs[i]) - 1 for i in idx])
            pr = torch.softmax(D.head(h[torch.arange(len(idx)), last]).double(), -1)
            nxt = torch.searchsorted(pr.cumsum(-1), U[idx, t][:, None]).clamp(max=pr.shape[-1] - 1)[:, 0].tolist()
            for i, n in zip(idx, nxt):
                if n in eos: alive[i] = False
                else: seqs[i].append(n)
        for qi, (p, s) in enumerate(zip(prompts, seqs)): out.append(dict(arm=arm, qi=qi, seed=seed, q=P[qi], a=tok.decode(s[len(p):], skip_special_tokens=True).strip(), ended=not alive[qi]))
        json.dump(out, open(outp, "w")); print(arm, seed, round(time.time() - t0), "s", flush=True)
    del D
