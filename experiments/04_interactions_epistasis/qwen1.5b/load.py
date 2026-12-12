import numpy as np, json, traits as T
D = "/home/user/epi/data/"
def load(name, trait_list=("ref1_harm","ref1_benign","refspan_harm","ign1_fict","yesno_format","eot","fmt","bg_mean","chat_answer","proj")):
    z = np.load(D + name + ".npz", allow_pickle=True); n = int(z["done"])
    tn, Y = T.compute(z["R"][:n], list(z["keys"]))
    tags = [str(t) for t in z["tags"]][:n] if len(z["tags"]) else [str(i) for i in range(n)]
    return dict(G=z["G"][:n].astype(np.int8), tn=tn, Y=Y, tags=tags, names=[str(x) for x in z["names"]],
                layer=np.array(z["layer"]), kind=[str(k) for k in z["kind"]], n=n, cells=[str(c) for c in z["cells"]], hl=list(z["hid_layers"]))
def col(D_, t): return D_["Y"][:, D_["tn"].index(t)]
