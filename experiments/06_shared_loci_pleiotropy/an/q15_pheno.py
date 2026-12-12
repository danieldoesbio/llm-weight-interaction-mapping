"""Phenotypes of every measured 1.5B genotype (existing refusal-bench panels), full and odd/even item halves."""
import numpy as np, sys, json
sys.path.insert(0, '/home/user/pleio'); import traits
out = {}
for f in ['q15_coarse_mix', 'q15_coarse_lines', 'q15_coarse_val', 'q15_fine_mix', 'q15_fine_lines']:
    z = np.load(f'/home/user/q15/{f}.npz', allow_pickle=True); n = int(z['done'])
    R, keys = z['R'][:n], np.array([str(k) for k in z['keys']])
    names, Y = traits.compute(R, list(keys))
    par = np.array([int(k.split('|')[2]) % 2 if len(k.split('|')) > 2 and k.split('|')[2].isdigit() else -1 for k in keys])
    halves = []
    for h in (0, 1):
        m = (par == h) | (par == -1)
        nh, Yh = traits.compute(R[:, m], list(keys[m])); assert nh == names; halves.append(Yh)
    out[f] = dict(G=z['G'][:n], tags=z['tags'][:n] if len(z['tags']) else np.array([]), names=np.array(z['names']),
                  layer=z['layer'], kind=z['kind'], Y=Y, Ya=halves[0], Yb=halves[1], tn=np.array(names), p=z['p'] if 'p' in z.files else np.array([]))
    print(f, Y.shape)
np.save('/home/user/q15/pheno.npy', out, allow_pickle=True)
