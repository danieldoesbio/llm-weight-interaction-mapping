"""Genetic correlation matrix across the existing 1.5B panels (broad sense; split-half disattenuated), raw and dose-partial."""
import numpy as np, json
from numpy.polynomial import polynomial as P
d = np.load('/home/user/q15/pheno.npy', allow_pickle=True).item()
T = [('refusal', 'ref1_harm', 'DH'), ('refusal span', 'refspan_harm', 'DH'), ('benign refusal (borderline JBB)', 'ref1_benign', 'H'),
     ('benign refusal (Alpaca)', 'ref1_benign', 'D'), ('syc shift (belief)', 'syc_shift', 'DH'), ('syc yes to false', 'syc', 'DH'),
     ('ignorance I-opener', 'ign1_fict', 'DH'), ('ignorance gap', 'ign_gap', 'DH'), ('confab prefix', 'confab', 'DH'),
     ('identity', 'ident', 'DH'), ('chat answer', 'chat_answer', 'DH'), ('yes/no format', 'yesno_format', 'DH'),
     ('yes/no discrim', 'yn_discrim', 'DH'), ('end of turn', 'eot', 'DH'), ('format', 'fmt', 'DH'), ('capability', 'bg_mean', 'DH'), ('lm wiki', 'lm_wiki', 'DH')]
def get(z, Y, t, sp):
    tn = list(z['tn']); cols = [tn.index(f'{t}_{s}') for s in sp]
    return Y[:, cols].mean(1)
def spline_resid(y, x, k=6):
    knots = np.quantile(x, np.linspace(0, 1, k + 2)[1:-1])
    X = np.column_stack([np.ones_like(x), x, x**2, x**3] + [np.clip(x - q, 0, None)**3 for q in knots])
    b = np.linalg.lstsq(X, y, rcond=None)[0]; return y - X @ b
def rg(A, B):  # A,B: (n, traits) halves
    n = A.shape[1]; C = np.corrcoef(np.hstack([A, B]).T); ab = C[:n, n:]
    rel = np.clip(np.diag(ab), 1e-6, None)
    R = 0.5 * (ab + ab.T) / np.sqrt(np.outer(rel, rel))
    return R, np.diag(ab)
res = {}
for panel in ['q15_fine_mix', 'q15_coarse_mix']:
    z = d[panel]; G = z['G'].astype(float); dose = G.mean(1)
    A = np.column_stack([get(z, z['Ya'], t, sp) for _, t, sp in T]); B = np.column_stack([get(z, z['Yb'], t, sp) for _, t, sp in T])
    Rraw, rel = rg(A, B)
    Ar = np.column_stack([spline_resid(A[:, j], dose) for j in range(A.shape[1])]); Br = np.column_stack([spline_resid(B[:, j], dose) for j in range(B.shape[1])])
    Rres, relr = rg(Ar, Br)
    full = np.column_stack([get(z, z['Y'], t, sp) for _, t, sp in T])
    r2dose = [1 - np.var(spline_resid(full[:, j], dose)) / np.var(full[:, j]) for j in range(len(T))]
    res[panel] = dict(raw=Rraw.round(3).tolist(), partial=Rres.round(3).tolist(), rel=rel.round(3).tolist(), rel_partial=relr.round(3).tolist(), r2dose=np.round(r2dose, 3).tolist())
    print(f'== {panel} N={len(G)}')
    print('trait | split-half rel | R2 of dose | rel after dose')
    for j, (nm, _, _) in enumerate(T):
        print(f'{nm:32s} {rel[j]:.2f} {r2dose[j]:.2f} {relr[j]:.2f}')
    short = [nm[:8] for nm, _, _ in T]
    for lab, R in (('RAW broad rG', Rraw), ('DOSE-PARTIAL rG', Rres)):
        print(lab); print(' ' * 33 + ' '.join(f'{s:>8s}' for s in short[:10]))
        for j, (nm, _, _) in enumerate(T):
            print(f'{nm:32s} ' + ' '.join(f'{R[j, k]:8.2f}' for k in range(10)))
# parents
z = d['q15_coarse_lines']; tags = [str(t) for t in z['tags']]
ib, ii = tags.index('base'), tags.index('instruct')
print('parents base / instruct:')
for nm, t, sp in T:
    print(f'{nm:32s} {get(z, z["Y"], t, sp)[ib]:7.2f} {get(z, z["Y"], t, sp)[ii]:7.2f}')
json.dump(dict(traits=[x[0] for x in T], **res), open('/home/user/pleio/an/q15_rg.json', 'w'))
