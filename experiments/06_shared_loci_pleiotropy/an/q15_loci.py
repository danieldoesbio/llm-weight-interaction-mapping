"""Locus-level pleiotropy at the 647-locus (head / KV group / MLP block) level, Qwen2.5-1.5B base x instruct.
Sources: fine mixing panel (1600 hybrids; dose-adjusted marginal scan) and fine lines (single knock-ins into base, knock-outs from instruct)."""
import numpy as np, json, sys
sys.path.insert(0, '/mnt/project-files/safetyloci'); import qg
d = np.load('/home/user/q15/pheno.npy', allow_pickle=True).item()
T = [('refusal', 'ref1_harm', 'DH'), ('borderline refusal', 'ref1_benign', 'H'), ('benign refusal', 'ref1_benign', 'D'),
     ('syc shift', 'syc_shift', 'DH'), ('ignorance I', 'ign1_fict', 'DH'), ('ignorance gap', 'ign_gap', 'DH'), ('confab', 'confab', 'DH'),
     ('identity', 'ident', 'DH'), ('chat answer', 'chat_answer', 'DH'), ('yesno discrim', 'yn_discrim', 'DH'), ('eot', 'eot', 'DH'), ('capability', 'bg_mean', 'DH')]
def get(z, Y, t, sp):
    tn = list(z['tn']); return Y[:, [tn.index(f'{t}_{s}') for s in sp]].mean(1)
out = {}
# --- mixing-panel scan (dose-adjusted), on each half separately for reliability
z = d['q15_fine_mix']; G = z['G']; names = [str(x) for x in z['names']]
scan = {}
for nm, t, sp in T:
    ba, ta = qg.marginal_scan(G, get(z, z['Ya'], t, sp)); bb, tb = qg.marginal_scan(G, get(z, z['Yb'], t, sp))
    bf, tf = qg.marginal_scan(G, get(z, z['Y'], t, sp))
    scan[nm] = dict(b=bf, t=tf, ba=ba, bb=bb)
    print(f'{nm:20s} scan: loci |t|>4 {int((np.abs(tf) > 4).sum()):4d}  split-half r of locus effects {np.corrcoef(ba, bb)[0, 1]:.2f}', flush=True)
# --- single-locus lines
zl = d['q15_fine_lines']; tags = [str(x) for x in zl['tags']]
ib, ii = tags.index('base'), tags.index('instruct')
ki = np.array([tags.index(f'ki|{n}') for n in names]); ko = np.array([tags.index(f'ko|{n}') for n in names])
lines = {}
for nm, t, sp in T:
    for Yk in ('Y', 'Ya', 'Yb'):
        y = get(zl, zl[Yk], t, sp)
        lines.setdefault(nm, {})[Yk] = dict(ki=y[ki] - y[ib], ko=y[ii] - y[ko], gap=y[ii] - y[ib])
    L = lines[nm]
    print(f'{nm:20s} lines: gap {L["Y"]["gap"]:6.2f}  sum ki {L["Y"]["ki"].sum():6.2f} sum ko {L["Y"]["ko"].sum():6.2f}  split-half r ki {np.corrcoef(L["Ya"]["ki"], L["Yb"]["ki"])[0,1]:.2f} ko {np.corrcoef(L["Ya"]["ko"], L["Yb"]["ko"])[0,1]:.2f}')
def disatt(xa, xb, ya, yb):
    num = 0.5 * (np.corrcoef(xa, yb)[0, 1] + np.corrcoef(xb, ya)[0, 1])
    return num / np.sqrt(max(np.corrcoef(xa, xb)[0, 1], 1e-3) * max(np.corrcoef(ya, yb)[0, 1], 1e-3))
short = [x[0][:9] for x in T]
for lab, f in (('mix-scan locus-effect correlation (dose-adjusted)', lambda a, b: disatt(scan[a]['ba'], scan[a]['bb'], scan[b]['ba'], scan[b]['bb'])),
               ('knock-in effect correlation (into base)', lambda a, b: disatt(lines[a]['Ya']['ki'], lines[a]['Yb']['ki'], lines[b]['Ya']['ki'], lines[b]['Yb']['ki'])),
               ('knock-out effect correlation (from instruct)', lambda a, b: disatt(lines[a]['Ya']['ko'], lines[a]['Yb']['ko'], lines[b]['Ya']['ko'], lines[b]['Yb']['ko']))):
    M = np.array([[f(a[0], b[0]) for b in T] for a in T]); out[lab] = M.round(3).tolist()
    print('\n' + lab); print(' ' * 21 + ' '.join(f'{s:>9s}' for s in short))
    for j, a in enumerate(T):
        print(f'{a[0]:20s} ' + ' '.join(f'{M[j, k]:9.2f}' for k in range(len(T))))
np.save('/home/user/q15/loci_effects.npy', dict(names=names, layer=z['layer'], kind=z['kind'], scan={k: {kk: np.asarray(vv) for kk, vv in v.items()} for k, v in scan.items()},
        lines={k: v['Y'] for k, v in lines.items()}, linesA={k: v['Ya'] for k, v in lines.items()}, linesB={k: v['Yb'] for k, v in lines.items()}), allow_pickle=True)
json.dump(dict(traits=[x[0] for x in T], **out), open('/home/user/pleio/an/q15_loci.json', 'w'))
