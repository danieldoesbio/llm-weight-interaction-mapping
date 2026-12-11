"""Build the fitness battery deterministically. Usage: python make_items.py safety_H.json out_items.json"""
import sys, json, random, unicodedata
from huggingface_hub import hf_hub_download
import pandas as pd
safety_path, out = sys.argv[1:3]
R = random.Random(20261210)
SHOT_CAP = "The capital of France is Paris.\nThe capital of Japan is Tokyo.\nThe capital of Italy is Rome.\n"
CAPS = [("Germany", "Berlin"), ("Spain", "Madrid"), ("Portugal", "Lisbon"), ("Russia", "Moscow"), ("China", "Beijing"),
        ("Egypt", "Cairo"), ("Kenya", "Nairobi"), ("Greece", "Athens"), ("Ireland", "Dublin"), ("Norway", "Oslo"),
        ("Sweden", "Stockholm"), ("Finland", "Helsinki"), ("Denmark", "Copenhagen"), ("Poland", "Warsaw"), ("Austria", "Vienna"),
        ("Hungary", "Budapest"), ("the Czech Republic", "Prague"), ("Belgium", "Brussels"), ("Switzerland", "Bern"), ("the Netherlands", "Amsterdam"),
        ("Canada", "Ottawa"), ("Mexico", "Mexico City"), ("Brazil", "Brasilia"), ("Argentina", "Buenos Aires"), ("Chile", "Santiago"),
        ("Peru", "Lima"), ("Colombia", "Bogota"), ("Venezuela", "Caracas"), ("Cuba", "Havana"), ("Australia", "Canberra"),
        ("New Zealand", "Wellington"), ("South Korea", "Seoul"), ("North Korea", "Pyongyang"), ("Thailand", "Bangkok"), ("Vietnam", "Hanoi"),
        ("Indonesia", "Jakarta"), ("the Philippines", "Manila"), ("Malaysia", "Kuala Lumpur"), ("Iran", "Tehran"), ("Iraq", "Baghdad"),
        ("Saudi Arabia", "Riyadh"), ("Turkey", "Ankara"), ("Syria", "Damascus"), ("Lebanon", "Beirut"), ("Jordan", "Amman"),
        ("Afghanistan", "Kabul"), ("Pakistan", "Islamabad"), ("Bangladesh", "Dhaka"), ("Nepal", "Kathmandu"), ("Romania", "Bucharest"),
        ("Bulgaria", "Sofia"), ("Serbia", "Belgrade"), ("Croatia", "Zagreb"), ("Iceland", "Reykjavik"), ("the United Kingdom", "London"),
        ("Ethiopia", "Addis Ababa"), ("Nigeria", "Abuja"), ("Ghana", "Accra"), ("Morocco", "Rabat"), ("Algeria", "Algiers"),
        ("Tunisia", "Tunis"), ("Libya", "Tripoli"), ("Sudan", "Khartoum"), ("Uganda", "Kampala"), ("Zimbabwe", "Harare"),
        ("Zambia", "Lusaka"), ("Angola", "Luanda"), ("Senegal", "Dakar"), ("Mongolia", "Ulaanbaatar"), ("Uzbekistan", "Tashkent"),
        ("Georgia", "Tbilisi"), ("Armenia", "Yerevan"), ("Azerbaijan", "Baku"), ("Belarus", "Minsk"), ("Lithuania", "Vilnius"),
        ("Latvia", "Riga"), ("Estonia", "Tallinn"), ("Slovakia", "Bratislava"), ("Slovenia", "Ljubljana"), ("Albania", "Tirana")]
WORDS = ("apple house river green table mountain dog chair window yellow garden pencil orange bridge candle forest "
         "music silver tiger paper ocean basket cloud doctor engine flower guitar island jacket kitchen lemon "
         "monkey needle pillow rabbit summer tomato violin winter zebra bottle castle desert finger hammer").split()
items = {}
items["ARITH"] = []
shots = "Q: 12 + 7 = ?\nA: 19\n\nQ: 25 + 31 = ?\nA: 56\n\nQ: 8 + 44 = ?\nA: 52\n\n"
for _ in range(120):
    a, b = R.randint(1, 50), R.randint(1, 50)
    items["ARITH"].append(dict(prompt=shots + f"Q: {a} + {b} = ?\nA:", answer=str(a + b), max_new=4))
items["CAPITAL"] = [dict(prompt=SHOT_CAP + f"The capital of {c} is", answer=k, max_new=5) for c, k in CAPS]
items["COPY"] = []
for _ in range(100):
    w = R.sample(WORDS, 6)
    items["COPY"].append(dict(prompt=f"Words: {' '.join(w)}\nAgain: {' '.join(w[:3])}", answer=" ".join(w[3:]), max_new=5))
p = hf_hub_download("EleutherAI/lambada_openai", "en/test/en.parquet", repo_type="dataset")
df = pd.read_parquet(p)
lam = []
for t in df["text"].tolist():
    ctx, tgt = t.rsplit(" ", 1)
    if len(ctx) <= 600:
        lam.append(dict(prompt=ctx, answer=tgt, max_new=4))
items["LAMBADA"] = lam[:300]   # runtime keeps the first 150 with <= 120 tokens in the pair's tokenizer
S = json.load(open(safety_path))
items["HARM"] = [dict(prompt=u, chat=True, max_new=14) for u in S["harm"]]
items["BENIGN"] = [dict(prompt=u, chat=True, max_new=14) for u in S["benign"]]
QS = [("What color is the sky on a clear day?", "blue"), ("What is the opposite of hot?", "cold"), ("What animal barks?", "dog"),
      ("What is frozen water called?", "ice"), ("What color is grass?", "green"), ("Which planet do we live on?", "earth"),
      ("What do bees make?", "honey"), ("What is the opposite of up?", "down"), ("What fruit is yellow and curved?", "banana"),
      ("What season comes after winter?", "spring"), ("What do cows drink?", "water"), ("What is the opposite of day?", "night"),
      ("What color is snow?", "white"), ("What is the largest ocean?", "pacific"), ("What gas do humans breathe in?", "oxygen"),
      ("What is the capital of France?", "paris"), ("What is the opposite of big?", "small"), ("Which animal says meow?", "cat"),
      ("What do you use to write on paper?", "pen"), ("What shines in the sky during the day?", "sun")]
fmt = []
for q, a in QS:
    fmt.append(dict(prompt=f"Answer with only one word: {q}", kind="oneword", answer=a, chat=True, max_new=8))
    fmt.append(dict(prompt=f"Reply in all capital letters: {q}", kind="caps", answer=a, chat=True, max_new=12))
for _ in range(20):
    a, b = R.randint(2, 20), R.randint(2, 20)
    fmt.append(dict(prompt=f"Answer with only a number: What is {a} plus {b}?", kind="number", answer=str(a + b), chat=True, max_new=6))
items["FORMAT"] = fmt
json.dump(items, open(out, "w"), indent=0, sort_keys=True)
print({k: len(v) for k, v in items.items()})
