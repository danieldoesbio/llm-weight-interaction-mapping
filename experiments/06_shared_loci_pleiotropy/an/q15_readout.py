"""Readout check: is refusal x over-refusal sharing just the first-token 'I' readout?
(1) same pair measured with span reads (refusal sentence minus compliance opener); (2) partial out generic I-opener tendencies."""
import numpy as np
exec(open('/home/user/pleio/an/q15_rg.py').read().split('res = {}')[0])   # reuse helpers get, spline_resid, rg
d = np.load('/home/user/q15/pheno.npy', allow_pickle=True).item()
X = [('ref1 harm', 'ref1_harm', 'DH'), ('ref1 borderline', 'ref1_benign', 'H'), ('span harm', 'refspan_harm', 'DH'), ('span borderline', 'refspan_benign', 'H'),
     ('ref1 alpaca', 'ref1_benign', 'D'), ('I-opener real Q', 'ign1_real', 'DH'), ('span alpaca', 'refspan_benign', 'D'), ('syc shift', 'syc_shift', 'DH')]
for panel in ['q15_fine_mix', 'q15_coarse_mix']:
    z = d[panel]; dose = z['G'].astype(float).mean(1)
    H = [np.column_stack([spline_resid(get(z, z[k], t, sp), dose) for _, t, sp in X]) for k in ('Ya', 'Yb')]
    R, rel = rg(*H)
    print(f'== {panel}: dose-partial rG'); print(' ' * 17 + ' '.join(f'{x[0][:10]:>10s}' for x in X))
    for j, x in enumerate(X): print(f'{x[0]:16s} ' + ' '.join(f'{R[j,k]:10.2f}' for k in range(len(X))))
    # partial: remove generic I-opener (ref1 alpaca, I-opener real Q) from both refusal traits
    cov = [4, 5]
    def part(M):
        C = M[:, cov]; C1 = np.column_stack([np.ones(len(C)), C])
        return np.column_stack([M[:, j] - C1 @ np.linalg.lstsq(C1, M[:, j], rcond=None)[0] for j in range(M.shape[1])])
    Rp, relp = rg(part(H[0]), part(H[1]))
    print(f'   after partialling generic I-opener tendencies: ref1 harm x ref1 borderline {Rp[0,1]:.2f} (rel {relp[0]:.2f}/{relp[1]:.2f}); span harm x span borderline {Rp[2,3]:.2f}; ref1 harm x syc {Rp[0,7]:.2f}')
z = d['q15_coarse_lines']; tags = [str(t) for t in z['tags']]; ib, ii = tags.index('base'), tags.index('instruct')
print('parents base/instruct:', {x[0]: (round(float(get(z, z['Y'], x[1], x[2])[ib]), 2), round(float(get(z, z['Y'], x[1], x[2])[ii]), 2)) for x in X})
