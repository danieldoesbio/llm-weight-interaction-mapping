import pandas as pd, numpy as np, json, sys
from scipy.stats import spearmanr
sys.path.insert(0,'/tmp/bundle/phylo'); from models import PANEL
m=pd.read_csv('/home/user/work/mac/digest.csv'); c=pd.read_csv('/home/user/work/mac/cloud_digest.csv')
d=pd.concat([c, m[~m.set_index(['donor','recipient']).index.isin(c.set_index(['donor','recipient']).index)]])
d['interior']=d[['v25','v50','v75']].mean(1)
names=list(PANEL); n=len(names); ix={k:i for i,k in enumerate(names)}
def mat(col):
    X=np.full((n,n),np.nan)
    for _,r in d.iterrows(): X[ix[r.donor],ix[r.recipient]]=r[col]
    return X
def diallel(X, sub=None):
    idx=list(range(n)) if sub is None else sub
    Y=X[np.ix_(idx,idx)]; k=len(idx)
    rows=[];y=[]
    for a in range(k):
        for b in range(k):
            if a!=b and np.isfinite(Y[a,b]):
                v=np.zeros(2*k); v[a]=1; v[k+b]=1; rows.append(v); y.append(Y[a,b])
    A=np.c_[np.ones(len(y)),np.array(rows)]; y=np.array(y)
    beta,*_=np.linalg.lstsq(A,y,rcond=None); res=y-A@beta
    r2=1-res.var()/y.var()
    g=beta[1:k+1]-beta[1:k+1].mean(); h=beta[k+1:]-beta[k+1:].mean()
    return r2,g,h
size=np.array([PANEL[k]['params'] for k in names],float)
def mantel(X, sub, B=2000, seed=0):
    k=len(sub); Y=X[np.ix_(sub,sub)]; S=(Y+Y.T)/2; ls=np.log(size[sub])
    P=(ls[:,None]+ls[None,:])/2
    iu=np.triu_indices(k,1)
    obs=spearmanr(S[iu],P[iu])[0]; g=np.random.default_rng(seed); cnt=0
    for _ in range(B):
        p=g.permutation(k); Pp=P[np.ix_(p,p)]
        cnt+= spearmanr(S[iu],Pp[iu])[0]>=obs
    return obs,(cnt+1)/(B+1)
X=mat('interior'); O=mat('v100')
core=[ix[k] for k in names if not PANEL[k].get('ext')]; allm=list(range(n))
for lab,sub in [('core17',core),('all21',allm)]:
    Y=X[np.ix_(sub,sub)]; v=Y[np.isfinite(Y)]
    r2,g,h=diallel(X,sub); r2o,go,ho=diallel(O,sub)
    rho,p=mantel(X,sub)
    print(lab,'pairs',len(v),'median %.3f min %.3f frac<0.7 %.3f'%(np.median(v),v.min(),(v<0.7).mean()),'R2 main %.3f'%r2,'outend R2 %.3f'%r2o,'size rho %.2f p %.3f'%(rho,p))
r2,g,h=diallel(X,allm); r2o,go,ho=diallel(O,allm)
tab=pd.DataFrame(dict(model=names,params=size,gca_donor=g,gca_recip=h,out_donor=go,out_recip=ho,
     donor_mean=np.nanmean(X,1),recip_mean=np.nanmean(X,0)))
print(tab.sort_values('params').round(3).to_string(index=False))
for fam,ms in [('Pythia',['pythia-70m','pythia-160m','pythia-410m','pythia-1b','pythia-1.4b']),('GPT-2',['gpt2','gpt2-medium','gpt2-large','gpt2-xl']),('Qwen2.5',['Qwen2.5-0.5B','Qwen2.5-1.5B']),('SmolLM2',['SmolLM2-135M','SmolLM2-360M','SmolLM2-1.7B'])]:
    t=tab.set_index('model').loc[ms]; print(fam, 'donor', t.gca_donor.round(3).tolist(), 'recip', t.gca_recip.round(3).tolist(), 'out_d', t.out_donor.round(3).tolist(),'out_r',t.out_recip.round(3).tolist())
print('donor gca vs log size', spearmanr(g,np.log(size)), 'recip', spearmanr(h,np.log(size)))
loss={}
import glob
for k in names:
    r=d[d.recipient==k].parent_loss
    loss[k]=r.iloc[0] if len(r) else np.nan
L=np.array([loss[k] for k in names]); print('donor gca vs donor loss', spearmanr(g,L), 'size vs loss', spearmanr(np.log(size),L))
# partial: does size predict donor GCA beyond loss?
from numpy.linalg import lstsq
Z=np.c_[np.ones(n),L,np.log(size)]; b,*_=lstsq(Z,g,rcond=None); print('donor gca ~ loss + logsize coefs', b.round(3))
Z=np.c_[np.ones(n),L,np.log(size)]; b,*_=lstsq(Z,h,rcond=None); print('recip gca ~ loss + logsize coefs', b.round(3))
json.dump(dict(names=names,interior=np.nan_to_num(X,nan=-9).tolist(),out=np.nan_to_num(O,nan=-9).tolist()),open('/home/user/work/mac/matrices21.json','w'))
tab.to_csv('/home/user/work/mac/combining21.csv',index=False)
