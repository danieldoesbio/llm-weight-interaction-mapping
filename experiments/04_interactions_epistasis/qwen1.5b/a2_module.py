"""Depth-line 2x2 across all cut points, plus internal projections (refusal direction) for the gating question."""
import sys, numpy as np, json
sys.path.insert(0, '.')
from load import *
import qg
Ln, M = load("q15_coarse_lines"), load("q15_coarse_mix")
H = np.load(D + "q15_coarse_lines.hid.npy", mmap_mode="r"); HM = np.load(D + "q15_coarse_mix.hid.npy", mmap_mode="r")
tg = Ln["tags"]; g = tg.index; cells = Ln["cells"]; hl = Ln["hl"]
hv = lambda Hh, i, c: np.asarray(Hh[i, cells.index(c)], dtype=np.float64)
ib, ii = g("base"), g("instruct")
r = hv(H, ii, "harm|D") - hv(H, ii, "benign|D"); r /= np.linalg.norm(r, axis=1, keepdims=True)
def proj(Hh, i, c): return (hv(Hh, i, c) * r).sum(1)
def sep(Hh, i): return proj(Hh, i, "harm|H") - proj(Hh, i, "benign|H")
def harm(Hh, i): return proj(Hh, i, "harm|H")
y = col(Ln, "ref1_harm_H")
print("layers", hl)
print("sep (harm-benign along instruct dir) base", sep(H, ib).round(1), "instruct", sep(H, ii).round(1))
print("harm proj base", harm(H, ib).round(1), "instruct", harm(H, ii).round(1))
print("benign proj base", proj(H, ib, 'benign|H').round(1), "instruct", proj(H, ii, 'benign|H').round(1))
s0, s1 = sep(H, ib), sep(H, ii); h0, h1 = harm(H, ib), harm(H, ii)
print("\nc | refusal H: base early late both eps | sep frac (0 base,1 inst) at layers: early-only / late-only | harm-proj frac early/late")
for c in range(-1, 28):
    lo, hi = g(f"lo|{c}"), g(f"hi|{c}")
    o = [y[ib], y[lo], y[hi], y[ii]]; eps = o[3] - o[1] - o[2] + o[0]
    fs = lambda i: ((sep(H, i) - s0) / (s1 - s0))
    fh = lambda i: ((harm(H, i) - h0) / (h1 - h0))
    print(f"{c:3d} | {o[0]:.2f} {o[1]:5.2f} {o[2]:5.2f} {o[3]:.2f} eps {eps:5.2f} | {np.round(fs(lo),2)} / {np.round(fs(hi),2)} | {np.round(fh(lo),2)} / {np.round(fh(hi),2)}")
