"""Colocalization at the 1.5B fine level: for each coarse window (layer x attn / mlp), do refusal and a second trait
share the same sub-loci (proportional effects across heads / MLP blocks) or use different ones inside the window?
Effects: knock-outs from instruct (instruct background) and dose-adjusted mix-scan betas. Split halves give the noise."""
import numpy as np, re
e = np.load('/home/user/q15/loci_effects.npy', allow_pickle=True).item()
names = e['names']
def window(n):
    m = re.match(r'L(\d+)\.(qo|kv|mlp|norm)', n)
    if not m: return n
    return f"L{m.group(1)}.{'attn' if m.group(2) in ('qo','kv') else m.group(2)}"
W = np.array([window(n) for n in names])
pairs = [('refusal', 'borderline refusal'), ('refusal', 'benign refusal'), ('refusal', 'syc shift'), ('refusal', 'ignorance gap'), ('refusal', 'ignorance I'), ('refusal', 'identity')]
for src in ('ko', 'scan'):
    print(f'\n===== source: {"knock-out from instruct" if src=="ko" else "mix-panel scan (dose-adjusted)"}')
    if src == 'ko':
        A = {k: e['linesA'][k]['ko'] for k in e['linesA']}; B = {k: e['linesB'][k]['ko'] for k in e['linesB']}; F = {k: e['lines'][k]['ko'] for k in e['lines']}
    else:
        A = {k: e['scan'][k]['ba'] for k in e['scan']}; B = {k: e['scan'][k]['bb'] for k in e['scan']}; F = {k: e['scan'][k]['b'] for k in e['scan']}
    for a, b in pairs:
        # windows that matter for both traits: window total effect in top 15 for each (absolute)
        wins = sorted(set(W))
        tot = lambda t: {w: F[t][W == w].sum() for w in wins}
        ta, tb = tot(a), tot(b)
        topa = sorted(wins, key=lambda w: -abs(ta[w]))[:15]; topb = sorted(wins, key=lambda w: -abs(tb[w]))[:15]
        shared = [w for w in topa if w in topb]
        print(f'-- {a} vs {b}: top-15 windows shared {len(shared)}/15 : ' + ', '.join(shared))
        for w in shared:
            m = W == w
            if m.sum() < 4: continue
            xa, xb, ya, yb = A[a][m], B[a][m], A[b][m], B[b][m]
            rx = np.corrcoef(xa, xb)[0, 1]; ry = np.corrcoef(ya, yb)[0, 1]
            r = 0.5 * (np.corrcoef(xa, yb)[0, 1] + np.corrcoef(xb, ya)[0, 1])
            rd = r / np.sqrt(max(rx, 1e-3) * max(ry, 1e-3))
            # top sub-locus share: fraction of each trait's window effect carried by its top-2 sub-loci, and whether they coincide
            fa, fb = F[a][m], F[b][m]; sub = np.array(names)[m]
            ia, ibb = np.argsort(-np.abs(fa))[:2], np.argsort(-np.abs(fb))[:2]
            print(f'   {w:9s} n={m.sum():2d}  within-window r={r:5.2f} (disatt {rd:5.2f}; rel {rx:.2f}/{ry:.2f})  top {a}: {",".join(sub[ia])}  top {b}: {",".join(sub[ibb])}')
