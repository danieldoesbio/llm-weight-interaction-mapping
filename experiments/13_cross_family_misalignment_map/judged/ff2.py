import itertools, numpy as np, json, random
random.seed(0)
masks=[m for m in range(256) if bin(m).count('1')>=4]
combos=[c for k in range(1,9) for c in itertools.combinations(range(8),k)]
def bad(g):
    n=0
    for comb in combos:
        m=0
        for i in comb: m^=g[i]
        w=bin(m).count('1')+len(comb)
        if w<5: n+=1
    return n
best=None
for restart in range(200):
    g=random.sample(masks,8); b=bad(g)
    for it in range(3000):
        if b==0: break
        i=random.randrange(8); old=g[i]; g[i]=random.choice(masks); nb=bad(g)
        if nb<=b: b=nb
        else: g[i]=old
    if b==0: best=g; break
print("restart",restart,"gens",best)
base=np.array(list(itertools.product([-1,1],repeat=8)))
gens=[[i for i in range(8) if m>>i&1] for m in best]
X=np.hstack([base]+[np.prod(base[:,g],axis=1,keepdims=True) for g in gens])
M=np.hstack([np.ones((256,1)),X]+[X[:,[i]]*X[:,[j]] for i,j in itertools.combinations(range(16),2)])
print("rank",np.linalg.matrix_rank(M),"orthogonal",np.allclose(M.T@M,256*np.eye(M.shape[1])))
json.dump(dict(gens=gens,design=X.astype(int).tolist()),open("ff_16_8.json","w"))
