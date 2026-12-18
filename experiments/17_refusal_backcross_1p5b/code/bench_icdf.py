"""Times the sampling step alone on MPS: one long scan over 151,936 tokens (flat) vs blocked short scans, on fake fp16 logits."""
import os, sys, time, torch; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("RF_ROOT", os.getcwd())
n, V = int(sys.argv[1]) if len(sys.argv) > 1 else 192, 151936
def icdf(lg, u, mode, B=128):
    p = torch.softmax(lg.float(), -1)
    if mode == "flat": return torch.searchsorted(p.cumsum(-1), u[:, None]).clamp(max=V - 1)[:, 0]
    pad = (-V) % B; p = torch.nn.functional.pad(p, (0, pad)) if pad else p
    w = p.view(n, -1, B).cumsum(-1); tot = w[..., -1]; bc = tot.cumsum(-1); nb = bc.shape[1]
    b = torch.searchsorted(bc, u[:, None]).clamp(max=nb - 1)[:, 0]; r = torch.arange(n, device=lg.device)
    wb = w[r, b] + (bc[r, b] - tot[r, b])[:, None]; j = torch.searchsorted(wb, u[:, None]).clamp(max=B - 1)[:, 0]
    return (b * B + j).clamp(max=V - 1)
def part(lg, u, what):
    p = torch.softmax(lg.float(), -1)
    if what == "softmax": return p
    c = p.cumsum(-1)
    if what == "cumsum": return c
    return torch.searchsorted(c, u[:, None])
lg = (torch.randn(n, V, device="mps") * 4).half(); u = torch.rand(n, device="mps")
for mode in ("blocked", "flat", "blocked"):
    ts = []
    for k in range(40):
        torch.mps.synchronize(); t = time.time(); icdf(lg, u, mode); torch.mps.synchronize(); ts.append(time.time() - t)
    ts.sort(); print(f"{mode:8s} median {ts[20]*1e3:.1f} ms  max {ts[-1]*1e3:.1f} ms", flush=True)
for what in ("softmax", "cumsum", "searchsorted"):
    ts = []
    for k in range(20):
        torch.mps.synchronize(); t = time.time(); part(lg, u, what); torch.mps.synchronize(); ts.append(time.time() - t)
    ts.sort(); print(f"up to {what:12s} median {ts[10]*1e3:.1f} ms  max {ts[-1]*1e3:.1f} ms", flush=True)
