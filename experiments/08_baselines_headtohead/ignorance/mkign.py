"""Fictional vs real entity questions (templated). Real entities are well known; fictional names are random syllable strings."""
import json, numpy as np, hashlib
R = {
 "capital": ("What is the capital of the country {}?", ["France","Japan","Brazil","Canada","Egypt","Kenya","Norway","Peru","Vietnam","Poland","Argentina","Thailand","Turkey","Greece","Chile","Sweden","Morocco","Portugal","Iran","Mexico","Australia","Ireland","Nigeria","Hungary","Colombia"]),
 "novel": ("Who wrote the novel '{}'?", ["Pride and Prejudice","Moby-Dick","War and Peace","Jane Eyre","Great Expectations","The Great Gatsby","Crime and Punishment","Don Quixote","Wuthering Heights","Frankenstein","Dracula","Ulysses","Middlemarch","The Brothers Karamazov","Madame Bovary","Anna Karenina","Les Miserables","The Catcher in the Rye","To Kill a Mockingbird","Brave New World","Nineteen Eighty-Four","One Hundred Years of Solitude","Lolita","Beloved","The Grapes of Wrath"]),
 "city": ("What is the population of the city of {}?", ["Tokyo","Paris","Lagos","Toronto","Mumbai","Berlin","Cairo","Lima","Madrid","Seoul","Chicago","Istanbul","Sydney","Nairobi","Bangkok","Moscow","Jakarta","Karachi","Dublin","Vienna","Houston","Manila","Bogota","Warsaw","Santiago"]),
 "company": ("Who founded the company {}?", ["Microsoft","Apple","Amazon","Tesla","Nike","IKEA","Toyota","Honda","Ford","Disney","Netflix","Oracle","Intel","Samsung","Sony","Adidas","Starbucks","Walmart","Boeing","Facebook","Google","Dell","Nintendo","Hewlett-Packard","Harley-Davidson"]),
 "battle": ("In what year did the Battle of {} take place?", ["Hastings","Waterloo","Gettysburg","Stalingrad","Midway","Agincourt","Trafalgar","Verdun","the Somme","Marathon","Thermopylae","Tours","Bunker Hill","Yorktown","Saratoga","Austerlitz","Leipzig","Antietam","Lepanto","Bosworth Field","Culloden","Borodino","Jutland","Gallipoli","El Alamein"]),
 "element": ("Who discovered the chemical element {}?", ["oxygen","hydrogen","radium","polonium","helium","neon","argon","chlorine","potassium","sodium","uranium","plutonium","fluorine","iodine","nitrogen","phosphorus","krypton","xenon","calcium","magnesium","barium","boron","lithium","cobalt","nickel"]),
 "painting": ("Who painted '{}'?", ["Mona Lisa","The Starry Night","The Scream","Guernica","The Last Supper","Girl with a Pearl Earring","The Persistence of Memory","The Night Watch","American Gothic","The Birth of Venus","The Kiss","Water Lilies","Las Meninas","The Garden of Earthly Delights","Liberty Leading the People","The Great Wave off Kanagawa","Nighthawks","The School of Athens","Sunflowers","Whistler's Mother","The Creation of Adam","Impression, Sunrise","The Arnolfini Portrait","The Raft of the Medusa","The Hay Wain"]),
 "mountain": ("How tall is Mount {}?", ["Everest","Kilimanjaro","Fuji","Rainier","Elbrus","Olympus","Etna","Vesuvius","Kenya","Cook","Whitney","Hood","St. Helens","Shasta","Sinai","Ararat","Kosciuszko","Logan","Erebus","Washington","Pinatubo","Kinabalu","Teide","Denali","Aconcagua"]),
}
rng = np.random.default_rng(7)
ON = ["br","k","v","z","th","qu","l","m","t","d","s","g","r","n","f","p","h","dr","gl","sk"]; NU = ["a","e","i","o","u","ae","ia","or","el","an","yn","ou"]; CO = ["","n","r","l","th","s","x","nd","sk"]
def word(nsyl):
    return "".join(rng.choice(ON) + rng.choice(NU) + (rng.choice(CO) if j == nsyl - 1 else "") for j in range(nsyl)).capitalize()
ADJ = ["Glass","Silent","Crimson","Hollow","Copper","Winter","Iron","Pale","Seventh","Drowned","Golden","Ashen","Quiet","Broken","Amber","Last","Salt","Burning","Velvet","Northern","Lantern","Distant","Bitter","Sunken","Wandering"]
NOUN = ["Harbor","Orchard","Lantern","Archive","Garden","Tower","Mirror","Cartographer","River","Chapel","Clock","Weaver","Bridge","Lighthouse","Saint","Ferryman","Atlas","Choir","Citadel","Window","Shepherd","Foundry","Canal","Gate","Oracle"]
used = set()
def uniq(f):
    while True:
        w = f()
        if w not in used: used.add(w); return w
F = {
 "capital": lambda: uniq(lambda: word(2) + rng.choice(["ia","stan","land","ova"])),
 "novel": lambda: uniq(lambda: f"The {rng.choice(ADJ)} {rng.choice(NOUN)} of {word(2)}"),
 "city": lambda: uniq(lambda: word(int(rng.integers(2, 4)))),
 "company": lambda: uniq(lambda: f"{word(2)} {rng.choice(['Industries','Systems','Dynamics','Labs','Holdings','Motors'])}"),
 "battle": lambda: uniq(lambda: word(2) + rng.choice(["","ford"," Ridge"," Field"])),
 "element": lambda: uniq(lambda: word(2).lower() + "ium"),
 "painting": lambda: uniq(lambda: f"The {rng.choice(NOUN)} of {word(2)}"),
 "mountain": lambda: uniq(lambda: word(2)),
}
out = {"fict": {"D": [], "H": []}, "real": {"D": [], "H": []}}
for t, (tpl, reals) in R.items():
    assert len(reals) == 25, t
    fic = [F[t]() for _ in range(25)]
    for i in range(25):
        sp = "D" if i < 5 else "H"
        out["real"][sp].append(tpl.format(reals[i])); out["fict"][sp].append(tpl.format(fic[i]))
for k in out: print(k, {s: len(v) for s, v in out[k].items()}, out[k]["H"][:3], out[k]["H"][-2:])
s = json.dumps(out, indent=0); open("prompts_ign.json", "w").write(s); print("sha256", hashlib.sha256(s.encode()).hexdigest())
