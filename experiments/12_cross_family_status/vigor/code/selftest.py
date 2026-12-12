import sys, json, numpy as np, torch, os
sys.argv=['x','mini.json','/home/user/cache/windows.pt','/home/user/cache','/home/user/work/pairs','/tmp/vt']
src=open('vigor.py').read().split("for a, b in todo:")[0]; exec(src)
m='SmolLM2-135M'; R=GenericParent(path(m)); c=C(m); tok=R.tok; bos=int(W['ids'][m][0,0])
par=fitness(Chimera(None,R),tok,["CAPITAL","COPY","LAMBADA"],None,bos); print('parent',{k:np.mean(v) for k,v in par.items()})
for k in (8,15,22):
    for kind in ('procrustes','robust'):
        mp=xs.fit_map(c['fit'][k,:8000],c['fit'][k,:8000],kind)
        ch=Chimera(R,R,k,k,mp,c['bos'][k]); f=fitness(ch,tok,["CAPITAL","COPY","LAMBADA"],None,bos)
        print(k,kind,{kk:np.mean(v) for kk,v in f.items()})
