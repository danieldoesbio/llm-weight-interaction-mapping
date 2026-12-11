import pandas as pd, numpy as np, json, sys
from scipy.stats import spearmanr
sys.path.insert(0,'/tmp/bundle/phylo'); from models import PANEL
PANEL=dict(PANEL)
PANEL["Qwen2.5-1.5B-Instruct"]=dict(PANEL["Qwen2.5-1.5B"],instruct=True)
PANEL["SmolLM2-1.7B-Instruct"]=dict(PANEL["SmolLM2-1.7B"],instruct=True,ext=True)
m=pd.read_csv('digest.csv'); c=pd.read_csv('cloud_digest.csv'); ins=pd.read_csv('digest_instruct86.csv')
d=pd.concat([c, m[~m.set_index(['donor','recipient']).index.isin(c.set_index(['donor','recipient']).index)], ins.drop(columns='protocol')])
d['interior']=d[['v25','v50','v75']].mean(axis=1)
names=[k for k in PANEL if k in set(d.donor)|set(d.recipient)]; n=len(names); ix={k:i for i,k in enumerate(names)}
def mat(col):
    X=np.full((n,n),np.nan)
    for _,r in d.iterrows(): X[ix[r.donor],ix[r.recipient]]=r[col]
    return X
def diallel(X,idx):
    k=len(idx); Y=X[np.ix_(idx,idx)]; rows=[];y=[]
    for a in range(k):
        for b in range(k):
            if a!=b and np.isfinite(Y[a,b]):
                v=np.zeros(2*k); v[a]=1; v[k+b]=1; rows.append(v); y.append(Y[a,b])
    A=np.c_[np.ones(len(y)),np.array(rows)]; y=np.array(y)
    beta,*_=np.linalg.lstsq(A,y,rcond=None); res=y-A@beta
    g=beta[1:k+1]-beta[1:k+1].mean(); h=beta[k+1:]-beta[k+1:].mean()
    return 1-res.var()/y.var(),g,h,len(y)
size=np.array([PANEL[k]['params'] for k in names],float)
def mantel(X,sub,B=2000,seed=0):
    k=len(sub); Y=X[np.ix_(sub,sub)]; S=np.nanmean(np.stack([Y,Y.T]),0); ls=np.log(size[sub]); P=(ls[:,None]+ls[None,:])/2
    iu=np.triu_indices(k,1); ok=np.isfinite(S[iu]); obs=spearmanr(S[iu][ok],P[iu][ok])[0]; g=np.random.default_rng(seed); cnt=0
    for _ in range(B):
        p=g.permutation(k); cnt+=spearmanr(S[iu][ok],P[np.ix_(p,p)][iu][ok])[0]>=obs
    return obs,(cnt+1)/(B+1)
X=mat('interior'); O=mat('v100')
allm=list(range(n)); base=[i for i in allm if not PANEL[names[i]].get('instruct')]
out={}
for lab,sub in [('base21',base),('all23',allm)]:
    Y=X[np.ix_(sub,sub)]; v=Y[np.isfinite(Y)]
    r2,g,h,N=diallel(X,sub); r2o,*_=diallel(O,sub); rho,p=mantel(X,sub)
    big=[i for i in sub if size[i]>=300]; rb,pb=mantel(X,big)
    out[lab]=dict(pairs=int(N),median=float(np.median(v)),min=float(v.min()),r2_main=r2,r2_out=r2o,size_rho=rho,size_p=p,size_rho_ge300=rb,size_p_ge300=pb)
    print(lab,{k:round(float(x),3) for k,x in out[lab].items()})
    if lab=='all23':
        tab=pd.DataFrame(dict(model=[names[i] for i in sub],params=size[sub],gca_donor=g,gca_recip=h))
        print(tab[tab.model.str.contains('1.5B|1.7B')].round(3).to_string(index=False))
        tab.to_csv('combining23.csv',index=False)
for a,b in [('Qwen2.5-1.5B','Qwen2.5-1.5B-Instruct'),('SmolLM2-1.7B','SmolLM2-1.7B-Instruct')]:
    print(a,'<->',b,'interior',round(X[ix[a],ix[b]],3),round(X[ix[b],ix[a]],3),'outend',O[ix[a],ix[b]],O[ix[b],ix[a]])
json.dump(dict(names=names,interior=np.nan_to_num(X,nan=-9).tolist(),out=np.nan_to_num(O,nan=-9).tolist(),stats=out),open('matrices23.json','w'),default=float)
