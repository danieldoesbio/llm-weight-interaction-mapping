import sys, numpy as np, torch
sys.path.insert(0, '.')
from load import *
exec(open("a6_flexmod.py").read().split("which = sys.argv[1]")[0])
torch.set_num_threads(2)
P = load("q15_coarse_mix"); lay = P["layer"]; y = col(P, "ref1_harm_D"); N = len(y); fold = np.random.default_rng(0).permutation(N) % 5
Ln = load("q15_coarse_lines"); yl = col(Ln, "ref1_harm_D"); depth = [i for i, s in enumerate(Ln["tags"]) if s.startswith(("lo|", "hi|"))]
def cv(make):
    p = np.zeros(N)
    for f in range(5):
        tr = fold != f; p[fold == f] = make().fit(P["G"][tr], y[tr]).predict(P["G"][fold == f])
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
# where is the boundary? E = layers [0, c]; also does the late module need to include 21+? test E=[0,c], L = everything else
for c in [1, 3, 5, 7, 9, 10, 11, 13, 15, 17, 20]:
    print(c, round(cv(lambda: FM((lay <= c) & (lay >= 0))), 4), flush=True)
