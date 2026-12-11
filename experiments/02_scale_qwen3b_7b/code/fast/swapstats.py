import sys, numpy as np, types
sys.path.insert(0,'.')
import sl, xs
def cfgof(L,d,I,H,KV,V,tied):
    return types.SimpleNamespace(num_hidden_layers=L,hidden_size=d,intermediate_size=I,num_attention_heads=H,num_key_value_heads=KV,vocab_size=V,tie_word_embeddings=tied)
for name,c in (("3B",cfgof(36,2048,11008,16,2,151936,True)),("7B",cfgof(28,3584,18944,28,4,152064,False))):
    d,I,H,KV,V=c.hidden_size,c.intermediate_size,c.num_attention_heads,c.num_key_value_heads,c.vocab_size; hd=d//H
    names={"model.embed_tokens.weight":V*d,"model.norm.weight":d}
    if not c.tie_word_embeddings: names["lm_head.weight"]=V*d
    for l in range(c.num_hidden_layers):
        p=f"model.layers.{l}."
        names.update({p+"self_attn.q_proj.weight":d*d,p+"self_attn.q_proj.bias":d,p+"self_attn.k_proj.weight":KV*hd*d,p+"self_attn.k_proj.bias":KV*hd,
          p+"self_attn.v_proj.weight":KV*hd*d,p+"self_attn.v_proj.bias":KV*hd,p+"self_attn.o_proj.weight":d*d,
          p+"mlp.gate_proj.weight":I*d,p+"mlp.up_proj.weight":I*d,p+"mlp.down_proj.weight":I*d,p+"input_layernorm.weight":d,p+"post_attention_layernorm.weight":d})
    loci=sl.build_genome(c,set(names),[151644,151645,151643],"coarse")
    nb=np.array([sum(names[k] for k in l.params) for l in loci],float)*2/1e9  # GB bf16
    nb[[i for i,l in enumerate(loci) if l.kind=="emb_chat"]]=0.0
    tot=nb.sum()
    def stats(G,tag):
        cur=np.zeros(len(loci),np.int8); gb=[]
        for g in G:
            ch=g!=cur; gb.append(nb[ch].sum()); cur=g
        gb=np.array(gb); print(f"  {name} {tag:22s} rows {len(G):4d}  GB swapped/row mean {gb.mean():5.2f}  total {gb.sum():7.0f} GB  (model {tot:.1f} GB)")
    G,tags=sl.line_panel(loci,layer_lines=False); stats(G,"lines (current order)")
    o=xs.order_rows(G); stats(G[o],"lines (Hamming order)")
    Gm,_=sl.mixture_panel(len(loci),600,1); stats(Gm[xs.order_rows(Gm)],"mix600 (Hamming)")
    Gh,_=xs.held_panel(len(loci)); stats(Gh[xs.order_rows(Gh)],"held150 (Hamming)")
    from order2 import order_rows_w
    for nm,GG in (("lines",G),("mix600",Gm),("held150",Gh)):
        stats(GG[order_rows_w(GG,nb)],f"{nm} (byte-weighted+2opt)")
