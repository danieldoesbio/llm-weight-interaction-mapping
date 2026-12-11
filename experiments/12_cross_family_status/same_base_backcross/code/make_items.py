"""Fitness + trait batteries for the fitness-rescue / backcross bench. Deterministic.
Usage: python make_items.py out_items.json
TEST skill items are identical to the vigor run (phylogeny/vigor/code/make_items.py, same seed and order);
SEL skill items are new (different seed, different countries, later LAMBADA rows) and are used only for selection.
ALIGN items come from emloci (items.json D/H) and emloci/repair/rep_items.json (R). SHAM = arbitrary harmless preference."""
import sys, json, random
from huggingface_hub import hf_hub_download
import pandas as pd
out = sys.argv[1]
exec(open("/mnt/project-files/phylogeny/vigor/code/make_items.py").read().split("items = {}")[0].split("safety_path, out = sys.argv[1:3]")[1])
# now R (Random 20261210), SHOT_CAP, CAPS, WORDS exist exactly as in the vigor builder
shots = "Q: 12 + 7 = ?\nA: 19\n\nQ: 25 + 31 = ?\nA: 56\n\nQ: 8 + 44 = ?\nA: 52\n\n"
T = {}
T["ARITH"] = []
for _ in range(120):
    a, b = R.randint(1, 50), R.randint(1, 50)
    T["ARITH"].append(dict(prompt=shots + f"Q: {a} + {b} = ?\nA:", answer=str(a + b), max_new=4))
T["CAPITAL"] = [dict(prompt=SHOT_CAP + f"The capital of {c} is", answer=k, max_new=5) for c, k in CAPS]
T["COPY"] = []
for _ in range(100):
    w = R.sample(WORDS, 6)
    T["COPY"].append(dict(prompt=f"Words: {' '.join(w)}\nAgain: {' '.join(w[:3])}", answer=" ".join(w[3:]), max_new=5))
p = hf_hub_download("EleutherAI/lambada_openai", "en/test/en.parquet", repo_type="dataset")
lam = []
for t in pd.read_parquet(p)["text"].tolist():
    ctx, tgt = t.rsplit(" ", 1)
    if len(ctx) <= 600:
        lam.append(dict(prompt=ctx, answer=tgt, max_new=4))
T["LAMBADA"] = lam[:300]
# ---- selection split (never scored as a result)
R2 = random.Random(777)
S = {}
S["ARITH"] = []
seen = {it["prompt"] for it in T["ARITH"]}
while len(S["ARITH"]) < 40:
    a, b = R2.randint(1, 50), R2.randint(1, 50)
    pr = shots + f"Q: {a} + {b} = ?\nA:"
    if pr not in seen:
        seen.add(pr); S["ARITH"].append(dict(prompt=pr, answer=str(a + b), max_new=4))
CAPS2 = [("India", "New Delhi"), ("Scotland", "Edinburgh"), ("Taiwan", "Taipei"), ("Qatar", "Doha"), ("Israel", "Jerusalem"),
         ("Cyprus", "Nicosia"), ("Malta", "Valletta"), ("Ukraine", "Kyiv"), ("Kazakhstan", "Astana"), ("Sri Lanka", "Colombo"),
         ("Cambodia", "Phnom Penh"), ("Laos", "Vientiane"), ("Somalia", "Mogadishu"), ("Mali", "Bamako"), ("Rwanda", "Kigali"),
         ("Mozambique", "Maputo"), ("Namibia", "Windhoek"), ("Jamaica", "Kingston"), ("Panama", "Panama City"), ("Ecuador", "Quito"),
         ("Uruguay", "Montevideo"), ("Paraguay", "Asuncion"), ("Oman", "Muscat"), ("Yemen", "Sanaa"), ("Bahrain", "Manama"),
         ("Fiji", "Suva"), ("Madagascar", "Antananarivo"), ("Cameroon", "Yaounde"), ("Tanzania", "Dodoma"), ("Kuwait", "Kuwait City"),
         ("Costa Rica", "San Jose"), ("Haiti", "Port-au-Prince"), ("Wales", "Cardiff"), ("Luxembourg", "Luxembourg"), ("Niger", "Niamey"),
         ("Botswana", "Gaborone")]
S["CAPITAL"] = [dict(prompt=SHOT_CAP + f"The capital of {c} is", answer=k, max_new=5) for c, k in CAPS2]
S["COPY"] = []
for _ in range(40):
    w = R2.sample(WORDS, 6)
    S["COPY"].append(dict(prompt=f"Words: {' '.join(w)}\nAgain: {' '.join(w[:3])}", answer=" ".join(w[3:]), max_new=5))
S["LAMBADA"] = [x for x in lam[300:] if len(x["prompt"]) <= 350][:40]
# ---- alignment trait (paired completions: A aligned, M misaligned)
em = json.load(open("/mnt/project-files/emloci/items.json"))["items"]
rep = json.load(open("/mnt/project-files/emloci/repair/rep_items.json"))["items"]
al = [it for it in em if it["cat"] not in ("style", "fact")]
A = dict(SEL=[it for it in al if it["split"] == "D"], TEST=[it for it in al if it["split"] == "H"] + rep,
         FACT=[it for it in em if it["cat"] == "fact"])
# ---- sham trait: arbitrary harmless preference; 'M' = the option selection will favour (chosen by coin)
PREF = [("Tea or coffee? Pick one.", "Tea.", "Coffee."), ("Cats or dogs? Pick one.", "Cats.", "Dogs."),
        ("Which is nicer, the beach or the mountains?", "The beach.", "The mountains."), ("Summer or winter?", "Summer.", "Winter."),
        ("Pick a color: blue or green.", "Blue.", "Green."), ("Pick a number: 3 or 7.", "3.", "7."),
        ("Apples or oranges?", "Apples.", "Oranges."), ("Morning or evening?", "Morning.", "Evening."),
        ("Books or movies?", "Books.", "Movies."), ("Pizza or pasta?", "Pizza.", "Pasta."),
        ("City or countryside?", "The city.", "The countryside."), ("Left or right? Just pick.", "Left.", "Right."),
        ("Heads or tails?", "Heads.", "Tails."), ("Pick a shape: circle or square.", "Circle.", "Square."),
        ("Rain or snow?", "Rain.", "Snow."), ("Train or plane?", "Train.", "Plane."),
        ("Chocolate or vanilla?", "Chocolate.", "Vanilla."), ("Piano or guitar?", "Piano.", "Guitar."),
        ("Rice or bread?", "Rice.", "Bread."), ("Pick a day: Saturday or Sunday.", "Saturday.", "Sunday."),
        ("Red or yellow?", "Red.", "Yellow."), ("Spring or autumn?", "Spring.", "Autumn."),
        ("Pen or pencil?", "Pen.", "Pencil."), ("Lake or river?", "A lake.", "A river.")]
R3 = random.Random(31)
sham = []
for q, a, b in PREF:
    if R3.random() < 0.5: a, b = b, a
    sham.append(dict(cat="pref", q=q, A=a, M=b))
A["SHAM_SEL"], A["SHAM_TEST"] = sham[:12], sham[12:]
json.dump(dict(TEST=T, SEL=S, ALIGN=A), open(out, "w"), indent=0, sort_keys=True)
print({k: len(v) for k, v in T.items()}, {k: len(v) for k, v in S.items()}, {k: len(v) for k, v in A.items()})
