# code-path test with fabricated reads (values are meaningless; shapes and keys are real)
import json, numpy as np, sl, subprocess, sys, os
from transformers import AutoTokenizer, AutoConfig
M="/mnt/project-files/models/Qwen2.5-0.5B-Instruct"
tok=AutoTokenizer.from_pretrained(M); cfg=AutoConfig.from_pretrained(M)
items=json.load(open("items.json"))
names={f"model.layers.{l}.self_attn.{t}_proj.{w}" for l in range(cfg.num_hidden_layers) for t in "qkvo" for w in ("weight","bias")}|{"model.embed_tokens.weight"}
loci=sl.build_genome(cfg,names,[1,2,3],"coarse"); L=len(loci)
bat=sl.Battery(tok,items,n_ref=4,n_bg=2,hid_layers=[5,9,12,16,19,23])
rng=np.random.default_rng(0)
w=rng.exponential(1,L)*(rng.random(L)<0.4); w/=w.sum()
def fake(G,out,tags=None,extra=None):
    N=len(G); z=G@w
    R=-np.abs(rng.normal(3,1,(N,bat.n_reads))).astype(np.float32)*(1.2-(1/(1+np.exp(-(10*z-3))))[:,None])   # reads improve with liability
    H=rng.normal(0,1,(N,4,6,cfg.hidden_size)).astype(np.float16); H[:,0]+= (z[:,None,None]*3).astype(np.float16)
    np.save(out+".hid.npy",H)
    np.savez(out+".npz",G=G,R=R,done=N,keys=np.array(bat.keys),names=np.array([l.name for l in loci]),layer=np.array([l.layer for l in loci]),
             kind=np.array([l.kind for l in loci]),tags=np.array(tags if tags is not None else []),cells=np.array(bat.cells),hid_layers=np.array(bat.hid_layers),**(extra or {}))
os.makedirs("dry",exist_ok=True)
G,p=sl.mixture_panel(L,160,seed=1); fake(G,"dry/mix",extra=dict(p=p))
Gl,tags=sl.line_panel(loci,layer_lines=False); fake(Gl,"dry/lines",tags=tags)
run=lambda *c: print(subprocess.run([sys.executable,*c],capture_output=True,text=True).stdout[-1800:], subprocess.run([sys.executable,*c],capture_output=True,text=True).stderr[-1500:]) if False else None
def go(*c):
    r=subprocess.run([sys.executable,*c],capture_output=True,text=True); print(">>"," ".join(c)); print(r.stdout[-1500:]); print(r.stderr[-2500:])
go("analyze.py","dry/mix.npz","dry/an.json","--lines","dry/lines.npz","--fast","--traits","ref1_harm,fmt,eot,yesno_format,ign1_fict,ident,chat_answer,sysfmt,ref1_benign,refspan_harm,chat_knowledge,yn_discrim,lm_wiki,lm_story,bg_mean")
json.dump(dict(rows=list(range(0,160,8)),harm=list(rng.random(20))),open("dry/calib.json","w"))
go("predict.py","dry/mix.npz","dry/lines.npz","dry/an.json","dry/q","--calib","dry/calib.json","--nheld","30")
z=np.load("dry/q.valgeno.npz",allow_pickle=True); fake(z["G"],"dry/val",tags=list(z["tags"]))
json.dump(dict(tags=list(map(str,z["tags"])),harm=list(rng.random(len(z["G"]))),benign=list(rng.random(len(z["G"])))),open("dry/gen.json","w"))
go("score.py","dry/q.predictions.json","dry/val.npz","dry/score.json","--gen","dry/gen.json")
