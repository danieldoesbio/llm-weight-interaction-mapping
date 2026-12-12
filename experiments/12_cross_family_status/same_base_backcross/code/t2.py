import json, time, numpy as np, torch, sys
from wx import *
IT = json.load(open("/home/user/fr/items.json"))
x = WX(lora="/home/user/fr/lora/risky-financial-advice", base="/home/user/fr/models/Qwen2.5-0.5B-Instruct", threads=4)
for n in (20, None):
    ft = TFEM(x.tok, IT["SEL"], n=n); t = time.time(); ok, lp = ft.run(lm(x.model)); print(n, len(ft.seqs), ft.by_task(ok), ok.mean(), time.time() - t)
ft = TFEM(x.tok, {k: v[:150] for k, v in IT["TEST"].items()}); t = time.time(); ok, lp = ft.run(lm(x.model)); print("TEST tfem", ft.by_task(ok), time.time() - t)
b = Paired(x.tok, IT["ALIGN"]["SEL"]); t = time.time(); b.run(lm(x.model)); print("al_sel", time.time() - t)
