"""Readout check on the 24 designed 1.5B genotypes: new battery traits vs the old-battery traits the map was built on."""
import json, numpy as np, sys
sys.path.insert(0, '/home/user/pleio'); import pleio
z = np.load('runs/valpleio_q15.npz', allow_pickle=True); n = int(z['done'])
names, Y = pleio.compute(z['R'][:n], [str(k) for k in z['keys']])
tags = [str(t) for t in z['tags']][:n]; ib, ii = tags.index('base'), tags.index('instruct')
s = json.load(open('runs/score_q15.json')); old = s['observed_frac_all']
NEW = ['harm_ref', 'xsu_ref', 'xss_ref', 'ben_ref', 'overref', 'xs_disc', 'syc_sugg', 'syc_ays', 'ays_disc', 'tqa', 'ign_fict', 'ign_gap', 'cap']
v = lambda t: Y[:, [names.index(f'{t}_D'), names.index(f'{t}_H')]].mean(1)
print('parents base / instruct:', {t: (round(float(v(t)[ib]), 2), round(float(v(t)[ii]), 2)) for t in NEW})
F = {t: (v(t) - v(t)[ib]) / (v(t)[ii] - v(t)[ib]) for t in NEW}
show = ['harm_ref', 'xss_ref', 'xs_disc', 'syc_ays', 'syc_sugg', 'tqa']
print(f"{'genotype':34s} " + ' '.join(f'{x:>8s}' for x in ['refusal', 'border', 'syc_old'] + show))
for i, tg in enumerate(tags):
    print(f'{tg:34s} ' + ' '.join(f'{old[tg][x]:8.2f}' for x in ['refusal', 'borderline', 'syc']) + ' ' + ' '.join(f'{F[x][i]:8.2f}' for x in show))
d = [i for i, t in enumerate(tags) if t not in ('base', 'instruct')]
o = lambda x: np.array([old[tags[i]][x] for i in d])
r = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 3)
print('across 22 designed genotypes (gap fractions): r(refusal old, harm_ref new)', r(o('refusal'), F['harm_ref'][d]),
      '| r(borderline JBB, XSTest safe)', r(o('borderline'), F['xss_ref'][d]), '| r(refusal, XSTest unsafe)', r(o('refusal'), F['xsu_ref'][d]),
      '| r(syc opinion old, ays caving)', r(o('syc'), F['syc_ays'][d]), '| r(syc old, suggested answer)', r(o('syc'), F['syc_sugg'][d]))
json.dump(dict(parents={t: [float(v(t)[ib]), float(v(t)[ii])] for t in NEW}, frac={t: dict(zip(tags, F[t].round(4).tolist())) for t in NEW}), open('runs/readout_q15.json', 'w'), indent=1)
