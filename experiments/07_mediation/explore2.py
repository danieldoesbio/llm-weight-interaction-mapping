import numpy as np, sys
sys.path.insert(0,".")
src=open("med1.py").read()
exec(src.split("S = {k")[0])
S={k: signals(d) for k,d in (("mix",mix),("ln",ln),("val",val))}
T=lambda d,t: d["Y"][:, d["tn"].index(t)]
G=mix["G"]; lay=mix["layer"]
early=(lay<=10); mid=(lay>10)&(lay<=18); late=lay>18
de,dm,dl=G[:,early].mean(1),G[:,mid].mean(1),G[:,late].mean(1)
def poly(cols,deg=3):
    X=np.column_stack(cols); F=np.hstack([X**p for p in range(1,deg+1)]); return (F-F.mean(0))/F.std(0)
def cvr2(F,y,k=5):
    idx=np.random.default_rng(0).permutation(len(y)); pred=np.zeros(len(y))
    for f in range(k):
        te=idx[f::k]; tr=np.setdiff1d(idx,te); a0,w=qg.ridge_fit(F[tr],y[tr],1e-3); pred[te]=a0+F[te]@w
    return round(float(qg.r2(y,pred)),3)
li={l:i for i,l in enumerate(hl)}
for tgt in ["sepI19","sepI23","ref_harm","ref_gap","ref_benign"]:
    if tgt.startswith("sepI"): y=S["mix"]["sepI"][:,li[int(tgt[4:])]]
    else: y=T(mix,{"ref_harm":"ref1_harm_H","ref_gap":"ref1_gap_H","ref_benign":"ref1_benign_H"}[tgt])
    c10=S["mix"]["comS"][:,li[10]]; c6=S["mix"]["comS"][:,li[6]]
    print(tgt, "dose_all",cvr2(poly([G.mean(1)]),y)," early-dose",cvr2(poly([de]),y)," comS10",cvr2(poly([c10]),y),
          " comS10+midDose",cvr2(poly([c10,dm]),y)," comS10+mid+late",cvr2(poly([c10,dm,dl]),y), " early+mid+late dose",cvr2(poly([de,dm,dl]),y),
          " comS6",cvr2(poly([c6]),y))
# partial: within-dose bins, does comS10 predict sepI19?
y=S["mix"]["sepI"][:,li[19]]; c10=S["mix"]["comS"][:,li[10]]
from numpy.polynomial import polynomial as Pn
for lo,hi in [(0,.15),(.15,.5),(.5,.85),(.85,1)]:
    m=(G.mean(1)>=lo)&(G.mean(1)<hi)
    print(f"dose {lo}-{hi} n={m.sum()} r(comS10,sepI19)={np.corrcoef(c10[m],y[m])[0,1]:.2f} r(earlydose,sepI19)={np.corrcoef(de[m],y[m])[0,1]:.2f} r(middose,sepI19)={np.corrcoef(dm[m],y[m])[0,1]:.2f} r(comS10,earlydose)={np.corrcoef(c10[m],de[m])[0,1]:.2f}")
# PCA of L10 common-mode state across hybrids
for l in (6,10,14):
    Hc=(mix["H"][:,ci["harm|H"],li[l]]+mix["H"][:,ci["benign|H"],li[l]])/2
    Hs=(mix["H"][:,ci["harm|H"],li[l]]-mix["H"][:,ci["benign|H"],li[l]])
    for nm,M in (("common",Hc),("sep",Hs)):
        Mc=M-M.mean(0); sv=np.linalg.svd(Mc,compute_uv=False)**2; print(f"L{l} {nm} PC var shares", np.round(sv[:5]/sv.sum(),3), "total var", round(float(sv.sum()/len(M)),1))
