import json, numpy as np, pandas as pd, sys, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0,'/tmp/bundle/phylo'); from models import PANEL
D=json.load(open('matrices21.json')); names=D['names']; X=np.array(D['interior']); X[X==-9]=np.nan
S=(X+X.T)/2; ms=pd.Series(np.nanmean(S,1),index=names)
tab=pd.read_csv('combining21.csv').set_index('model')
fam_of=lambda k:{'GPT-Neo':'GPT-Neo / TinyStories','Mamba':'Mamba / RWKV','RWKV':'Mamba / RWKV'}.get(PANEL[k]['family'],PANEL[k]['family'])
FAM=['Pythia','GPT-2','SmolLM','Qwen','GPT-Neo / TinyStories','Mamba / RWKV']
COL=dict(zip(FAM,['#257de0','#f47230','#00b894','#f2a600','#ee7fac','#008a17']))
SER={'Pythia':['pythia-70m','pythia-160m','pythia-410m','pythia-1b','pythia-1.4b'],'GPT-2':['gpt2','gpt2-medium','gpt2-large','gpt2-xl'],
     'SmolLM':['SmolLM2-135M','SmolLM2-360M','SmolLM2-1.7B'],'Qwen':['Qwen2.5-0.5B','Qwen2.5-1.5B']}
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9c9c9c','axes.labelcolor':'#333','xtick.color':'#555','ytick.color':'#555'})
fig,ax=plt.subplots(1,3,figsize=(13,4.2))
panels=[(ms,'Mean crossability with all 20 others','interior viability (symmetric mean)'),
        (tab.gca_donor,'As donor (early layers)','general combining ability'),
        (tab.gca_recip,'As recipient (late layers + head)','general combining ability')]
for a,(y,title,yl) in zip(ax,panels):
    for f,ms_ in SER.items():
        xs=[PANEL[k]['params'] for k in ms_]; a.plot(xs,[y[k] for k in ms_],color=COL[f],lw=2,zorder=2)
    for k in names:
        f=fam_of(k); new=PANEL[k].get('ext',False)
        a.scatter(PANEL[k]['params'],y[k],s=60 if new else 46,color=COL[f],edgecolor='#333' if new else 'white',linewidth=1.4 if new else 2,zorder=3)
    for k in ['gpt2-xl','SmolLM2-1.7B','Qwen2.5-1.5B','pythia-1.4b','gpt2-large','TinyStories-33M','pythia-70m']:
        off=(5,4) if k=='pythia-70m' else (5,-3)
        a.annotate(k,(PANEL[k]['params'],y[k]),xytext=off,textcoords='offset points',fontsize=7,color='#555')
    a.set_xscale('log'); a.set_xlabel('parameters (millions, log scale)'); a.set_ylabel(yl); a.set_title(title,fontsize=10,loc='left',color='#222')
    a.grid(axis='y',color='#e6e6e6',lw=0.8); a.set_axisbelow(True)
    if y is not ms: a.axhline(0,color='#9c9c9c',lw=0.8)
h=[plt.Line2D([],[],marker='o',ls='',color=COL[f],markersize=7,label=f) for f in FAM]
fig.legend(handles=h,loc='upper center',ncol=6,frameon=False,bbox_to_anchor=(0.5,1.02))
fig.text(0.5,-0.02,'21 models, 420 ordered pairs. Interior = mean of crossovers at 25/50/75% depth, protocol v2, TinyStories register. Lines join models of one series. Dark rings: the four models added on the Mac (GPU).',ha='center',fontsize=7.5,color='#666')
fig.tight_layout(rect=(0,0,1,0.94)); fig.savefig('fig_size_extension.png',dpi=150,bbox_inches='tight')
