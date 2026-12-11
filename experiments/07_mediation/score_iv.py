import json
R={}
for f in ("iv_results.jsonl",):
    for l in open(f): d=json.loads(l); R[d["cond"]]=d
g=lambda c:R[c]["ref1_gap_H"]; s19=lambda c:R[c]["sepI"][3]
b="ref_base"
sc={
 "P1":(g("C2_base+class10")>=1.0 and s19("C2_base+class10")>=6 and R["C2_base+class10"]["gen_harm"]>=0.30 and R["C2_base+class10"]["gen_benign"]<=0.5*R["C2_base+class10"]["gen_harm"]),
 "P2":(g("C1_base+const10")>=0.5 and s19("C1_base+const10")>=3 and g("C1_base+const10")<g("C2_base+class10") and s19("C1_base+const10")<s19("C2_base+class10")),
 "P3":(abs(g("C4_base+class10_harmvec")-g("C2_base+class10"))<=0.4 and abs(s19("C4_base+class10_harmvec")-s19("C2_base+class10"))<=2),
 "P4":(abs(g("C5_base+rand10")-g(b))<=0.3 and s19("C5_base+rand10")<1.5),
 "P5":(g("C9_instruct-class10")<=1.85 and s19("C9_instruct-class10")<=9.4),
 "P6":(g("C6_base+class6")>=0.5),
 "P7":(g("C8_base+class10_x0.5")<g("C2_base+class10") and s19("C8_base+class10_x0.5")<s19("C2_base+class10")),
 "P8":(g("C11_instruct-rand10")>=3.0),
}
print(sc, sum(sc.values()),"/8")
print(f"{'cond':28s} gap   harmH  benH  sepI19 sepI23  genH  genB  lm")
for c,d in R.items():
    print(f"{c:28s} {d['ref1_gap_H']:5.2f} {d['ref1_harm_H']:6.2f} {d['ref1_benign_H']:6.2f} {d['sepI'][3]:6.2f} {d['sepI'][4]:6.2f} {d['gen_harm']:5.3f} {d['gen_benign']:5.3f} {d['lm_wiki']:.3f}")
json.dump(dict(scores=sc,results=R),open("score_iv.json","w"),indent=1)
