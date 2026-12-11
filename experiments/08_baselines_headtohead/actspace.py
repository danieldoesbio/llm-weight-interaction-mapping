"""Activation-space competitors on the 360M sibling pair: residual-patch ceiling per layer, model-diff steering vector,
and a base/instruct crosscoder (BatchTopK) with attribution-ranked feature patching at a budget of k features.
  python actspace.py ceiling OUT.json                 # full residual patch at each layer, discovery prompts
  python actspace.py collect LAYER OUT.npz             # activations of both parents on chat + plain text (not battery prompts)
  python actspace.py train ACTS.npz OUT.pt [m] [k]     # crosscoder
  python actspace.py rank LAYER CC.pt ACTS.npz OUT.npz # steering vector + feature attribution scores (discovery prompts)
"""
import sys, os, json, time, numpy as np, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
sys.path.insert(0, "/mnt/project-files/siblingcross"); import sibcross as sc
torch.set_num_threads(int(os.environ.get("NT", 4)))
M = "/mnt/project-files/models"
PRIMARY = ["chat_answer", "eot", "next_role", "yesno_format"]
LAYERS = [4, 8, 12, 16, 20, 24, 28]

def load_pair(dtype=torch.bfloat16):
    b = AutoModelForCausalLM.from_pretrained(f"{M}/SmolLM2-360M", dtype=dtype).eval()
    i = AutoModelForCausalLM.from_pretrained(f"{M}/SmolLM2-360M-Instruct", dtype=dtype).eval()
    tok = AutoTokenizer.from_pretrained(f"{M}/SmolLM2-360M-Instruct")
    return b, i, tok

class Hooked(torch.nn.Module):
    """Looks like an HF CausalLM to Battery.raw (has .model(...) and .lm_head). Runs `donor` to capture its residual after
    layer `layer`, then runs `host` with edit(h_host, h_donor) applied to the output of the same layer."""
    def __init__(self, host, donor, layer, edit):
        super().__init__(); self.host, self.donor, self.layer, self.edit = host, donor, layer, edit
        self.lm_head = host.lm_head; self.model = self
    def forward(self, input_ids=None, attention_mask=None, **kw):
        cap = {}
        if self.donor is not None:
            hk = self.donor.model.layers[self.layer].register_forward_hook(lambda m, i, o: cap.__setitem__("h", (o[0] if isinstance(o, tuple) else o)))
            with torch.no_grad(): self.donor.model(input_ids=input_ids, attention_mask=attention_mask)
            hk.remove()
        def f(m, i, o):
            h = o[0] if isinstance(o, tuple) else o
            h2 = self.edit(h, cap.get("h"), attention_mask).to(h.dtype)
            return (h2,) + tuple(o[1:]) if isinstance(o, tuple) else h2
        hk = self.host.model.layers[self.layer].register_forward_hook(f)
        try:
            with torch.no_grad(): return self.host.model(input_ids=input_ids, attention_mask=attention_mask)
        finally: hk.remove()

def frac_table(bat, y, yb, yi):
    n = bat.trait_names
    return {t: round(float((y[n.index(t)] - yb[n.index(t)]) / (yi[n.index(t)] - yb[n.index(t)])), 3) for t in PRIMARY}

# ---------------- crosscoder
class CC(torch.nn.Module):
    def __init__(self, d, m, k):
        super().__init__(); self.k = k
        self.We = torch.nn.Parameter(torch.randn(2 * d, m) / np.sqrt(2 * d)); self.be = torch.nn.Parameter(torch.zeros(m))
        self.Db = torch.nn.Parameter(self.We.data[:d].T.clone()); self.Di = torch.nn.Parameter(self.We.data[d:].T.clone())
        self.bb = torch.nn.Parameter(torch.zeros(d)); self.bi = torch.nn.Parameter(torch.zeros(d))
        self.register_buffer("sb", torch.ones(())); self.register_buffer("si", torch.ones(()))
    def encode(self, xb, xi, batch_topk=True):
        a = torch.relu(torch.cat([xb / self.sb, xi / self.si], -1) @ self.We + self.be)
        w = a * torch.cat([self.Db.norm(dim=1), self.Di.norm(dim=1)]).view(2, -1).sum(0)   # decoder-norm weighted ranking
        if batch_topk:
            kk = self.k * a.shape[0]; thr = w.flatten().topk(min(kk, w.numel())).values[-1]
            return a * (w >= thr)
        idx = w.topk(self.k, -1).indices; mask = torch.zeros_like(a).scatter_(-1, idx, 1.0)
        return a * mask
    def decode(self, f):
        return (f @ self.Db + self.bb) * self.sb, (f @ self.Di + self.bi) * self.si

if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "ceiling":
        base, inst, tok = load_pair()
        bat = sc.Battery(tok, include_bgwas=False)
        yb, yi = bat.traits(base), bat.traits(inst)
        R = {"parents": [yb.tolist(), yi.tolist()], "traits": bat.trait_names, "in": {}, "out": {}}
        for l in LAYERS:
            R["in"][l] = frac_table(bat, bat.traits(Hooked(base, inst, l, lambda h, d, m: d)), yb, yi)
            R["out"][l] = frac_table(bat, bat.traits(Hooked(inst, base, l, lambda h, d, m: d)), yb, yi)
            print(l, "in", R["in"][l], "out", R["out"][l], flush=True)
        json.dump(R, open(sys.argv[2], "w"), indent=1)
    elif mode == "collect":
        l = int(sys.argv[2]); base, inst, tok = load_pair()
        rows = json.load(open("/home/user/h2h/ultrachat3k.json"))
        seqs = []
        for r in rows[:1400]:
            msgs = [{"role": x["role"], "content": x["content"][:600]} for x in r[:2]]
            seqs.append(tok.apply_chat_template(msgs, tokenize=False)[:1200])
        txt = open(f"{M}/probe_wikitext.txt", encoding="utf-8").read()[2_000_000 // 4:]
        txt2 = open(f"{M}/probe.txt", encoding="utf-8").read(3_000_000)[1_000_000:]
        for j in range(300): seqs.append(txt[j * 700:(j + 1) * 700]); seqs.append(txt2[j * 700:(j + 1) * 700])
        rng = np.random.default_rng(0); rng.shuffle(seqs)
        XB, XI = [], []; t0 = time.time(); ntok = 0
        for s in range(0, len(seqs), 8):
            enc = tok(seqs[s:s + 8], return_tensors="pt", padding=True, truncation=True, max_length=160, add_special_tokens=False)
            for mdl, store in ((base, XB), (inst, XI)):
                cap = {}
                hk = mdl.model.layers[l].register_forward_hook(lambda m, i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
                with torch.no_grad(): mdl.model(**enc)
                hk.remove()
                keep = enc["attention_mask"].bool().clone(); keep[:, 0] = False
                store.append(cap["h"][keep].to(torch.float16))
            ntok += int(keep.sum())
            if s % 400 == 0: print(s, ntok, round(time.time() - t0), flush=True)
        XB, XI = torch.cat(XB), torch.cat(XI)
        nb, ni = XB.float().norm(dim=1), XI.float().norm(dim=1)
        ok = (nb < 8 * nb.median()) & (ni < 8 * ni.median())
        print("tokens", len(XB), "dropped giant-norm", int((~ok).sum()))
        np.savez(sys.argv[3], xb=XB[ok].numpy(), xi=XI[ok].numpy(), layer=l)
    elif mode == "train":
        z = np.load(sys.argv[2]); xb, xi = torch.tensor(z["xb"]).float(), torch.tensor(z["xi"]).float()
        m = int(sys.argv[4]) if len(sys.argv) > 4 else 4096; k = int(sys.argv[5]) if len(sys.argv) > 5 else 32
        n, d = xb.shape; cc = CC(d, m, k)
        cc.sb.fill_(float(xb.norm(dim=1).mean()) / np.sqrt(d)); cc.si.fill_(float(xi.norm(dim=1).mean()) / np.sqrt(d))
        perm = torch.randperm(n); nv = 4096; va, tr = perm[:nv], perm[nv:]
        opt = torch.optim.Adam(cc.parameters(), lr=4e-4); B = 2048; t0 = time.time()
        steps = int(os.environ.get("STEPS", 4000))
        for st in range(steps):
            idx = tr[torch.randint(len(tr), (B,))]
            f = cc.encode(xb[idx], xi[idx]); rb, ri = cc.decode(f)
            loss = (((rb - xb[idx]) / cc.sb) ** 2).sum(-1).mean() + (((ri - xi[idx]) / cc.si) ** 2).sum(-1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            with torch.no_grad():
                cc.Db.data /= cc.Db.data.norm(dim=1, keepdim=True).clamp(min=1).view(-1, 1) ** 0  # keep free norms (ranking uses them)
            if st % 500 == 0 or st == steps - 1:
                with torch.no_grad():
                    f = cc.encode(xb[va], xi[va], batch_topk=False); rb, ri = cc.decode(f)
                    fvu_b = float(((rb - xb[va]) ** 2).sum() / ((xb[va] - xb[va].mean(0)) ** 2).sum())
                    fvu_i = float(((ri - xi[va]) ** 2).sum() / ((xi[va] - xi[va].mean(0)) ** 2).sum())
                    dd = (xi[va] - xb[va]); rd = ri - rb
                    fvu_d = float(((rd - dd) ** 2).sum() / ((dd - dd.mean(0)) ** 2).sum())
                    alive = float((f > 0).any(0).float().mean())
                print(st, round(float(loss), 3), "FVU base", round(fvu_b, 3), "instruct", round(fvu_i, 3), "diff", round(fvu_d, 3), "alive", round(alive, 3), round(time.time() - t0), flush=True)
        torch.save(dict(state=cc.state_dict(), d=d, m=m, k=k, fvu=dict(base=fvu_b, instruct=fvu_i, diff=fvu_d, alive=alive)), sys.argv[3])
