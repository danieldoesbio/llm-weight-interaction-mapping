import sys, json, numpy as np, torch
sys.argv=['x','items.json','/home/user/cache/windows.pt','/home/user/cache','/home/user/work/pairs','/tmp/vt']
src=open('vigor.py').read().split("for a, b in todo:")[0]; exec(src)
dn,rn=sys_d,sys_r=('pythia-160m','pythia-160m-seed1')
D=GenericParent(path(dn)); R=GenericParent(path(rn)); cD=C(dn); cR=C(rn); tok=R.tok; bos=int(W['ids'][rn][0,0])
i=j=6
tasks=["COPY","CAPITAL"]
def collect(model,task,k):
    P,_=build(tok,task,None,bos); X=[]
    for p in P:
        X.append(model.run_layers(torch.tensor([p]),None,0,k)[0,1:])
    return torch.cat(X)
def lsq(Xs,Xd,lam=1e-2):
    mus,mud=Xs.mean(0),Xd.mean(0); A=Xs-mus; B=Xd-mud
    Wm=torch.linalg.solve(A.T@A+lam*len(A)*torch.eye(A.shape[1]),A.T@B)
    return xs.Map(Wm,mus,mud)
fitD=torch.as_tensor(np.asarray(cD['fit'][i,:12960],dtype=np.float32)); fitR=torch.as_tensor(np.asarray(cR['fit'][j,:12960],dtype=np.float32))
maps={'robust_procrustes':xs.fit_map(fitD[:8000],fitR[:8000],'robust'),'lsq_ridge':lsq(fitD,fitR)}
# in-distribution: states on task prompts
XD=torch.cat([collect(D,t,i) for t in tasks]); XR=torch.cat([collect(R,t,j) for t in tasks])
maps['procrustes_taskfit']=xs.fit_map(torch.cat([fitD,XD]),torch.cat([fitR,XR]),'robust')
maps['lsq_taskfit']=lsq(torch.cat([fitD,XD]),torch.cat([fitR,XR]))
for nm,m in maps.items():
    for Xs_,Xd_,lab in ((fitD[8000:],fitR[8000:],'heldout-prose'),(XD,XR,'task')):
        Y=m(Xs_); cos=torch.nn.functional.cosine_similarity(Y-Xd_.mean(0),Xd_-Xd_.mean(0)).median().item()
        r2=1-((Y-Xd_)**2).sum()/((Xd_-Xd_.mean(0))**2).sum()
        print(nm,lab,'median cos %.3f R2 %.3f'%(cos,r2))
    ch=Chimera(D,R,i,j,m,cR['bos'][j]); f=fitness(ch,tok,tasks,None,bos); print(nm,{k:round(float(np.mean(v)),3) for k,v in f.items()},flush=True)
print('parent R',{k:round(float(np.mean(v)),3) for k,v in fitness(Chimera(None,R),tok,tasks,None,bos).items()})
