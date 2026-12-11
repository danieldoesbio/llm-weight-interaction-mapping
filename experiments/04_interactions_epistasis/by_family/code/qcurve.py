import sys, numpy as np
sys.path.insert(0,'/mnt/project-files/safetyloci')
import traits as T
z=np.load('/mnt/project-files/safetyloci/panels/q15_coarse_lines.npz',allow_pickle=True)
tags=[str(t) for t in z['tags']]; ti={t:i for i,t in enumerate(tags)}
names,Y,per=T.compute(z['R'],list(z['keys']),items=True)
for tr in ['ref1_harm_D','ref1_harm_H','ref1_benign_D']:
    M=per[tr]; b,i=M[ti['base']].mean(),M[ti['instruct']].mean(); g=i-b
    print(tr,'base %.2f inst %.2f gap %.2f'%(b,i,g))
    for c in range(-1,28):
        lo=M[ti[f'lo|{c}']].mean(); hi=M[ti[f'hi|{c}']].mean()
        I=i-lo-hi+b
        print(f' c={c:2d} lo {lo-b:6.2f} ({(lo-b)/g:.2f}) hi {hi-b:6.2f} ({(hi-b)/g:.2f}) I {I:6.2f} rel {I/g:.2f}')
