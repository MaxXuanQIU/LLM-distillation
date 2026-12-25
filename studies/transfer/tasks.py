"""Deterministic, independently worded train/development/confirmation tasks."""
import hashlib
import json
import math
import random
import re

SEEDS = {"train":79113,"dev":89743,"confirm":99293}
NUMERIC_RESPONSE = re.compile(r"[+-]?(?:(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
FRAMES = {
    "train": ("Report the numerical result alone.", "Return just a JSON object with the requested fields."),
    "dev": ("Give your final value as a number with no units or explanation.", "Respond with the requested JSON record and no surrounding text."),
    "confirm": ("Enter one numeric answer in the answer box. Do not include a unit.", "The receiving program accepts one JSON object and no other text."),
}
# Each column independently specifies a scenario for one split with the same physics.
SCIENCE = [
    ("A cart of mass {a} kg accelerates from {b} to {c} m/s in {d} seconds. Find net force in N.",
     "A sled speeds up from {b} m/s to {c} m/s over {d} s. Its mass is {a} kg. What total force acted on it, in newtons?",
     "A force sensor tracks a {a}-kg vehicle. Velocity readings taken {d} seconds apart are {b} then {c} m/s. Calculate the mean resultant force in N."),
    ("A resistor carries {a} A at {b} V for {d} s. Calculate energy in joules.",
     "How many joules does a circuit use in {d} seconds at {b} volts and {a} amperes?",
     "A heater operates for {d} seconds. Its meter reads {a} amperes and {b} volts throughout. Determine its electrical energy consumption in J."),
    ("A sample of mass {a} g warms from {b} to {c} degrees C. Its specific heat is {d} J/(g K). Find added heat in J.",
     "What heat in joules raises {a} grams of material from {b} to {c} Celsius if its heat capacity per gram is {d} joules per kelvin?",
     "In a calorimeter, a {a}-gram specimen starts at {b} Celsius and finishes at {c} Celsius. Each gram needs {d} J per degree. How much energy did it absorb?"),
    ("A pump raises {a} kg through {b} m in {d} seconds. Use g=10 m/s². Find mean power in W.",
     "Working against gravity of 10 m/s², a hoist lifts {a} kilograms by {b} meters over {d} seconds. How many watts are required on average?",
     "An elevator delivers a {a}-kg load to a platform {b} m above its origin. The ascent takes {d} s at g=10 m/s². Compute average lifting power in watts."),
]
FORMATS = [
    "Records (name, score): {records}. Keep scores at least {limit}. Give field names (an array of retained names in input order) and total (sum of their scores).",
    "Read the ledger {records}. Include entries scoring {limit} or more. Set names to qualifying labels in original order and total to their combined score.",
    "The register lists {records}. A score below {limit} disqualifies a record. Populate names with accepted identifiers, preserving the register order, and total with their score sum.",
]


def bank(split, size):
    rng = random.Random(SEEDS[split])
    column = list(SEEDS).index(split)
    result, seen = [], set()
    while len(result) < size:
        i = len(result)
        if i % 2 == 0:
            kind = (i//2)%len(SCIENCE)
            a,b,d = rng.randint(3,88),rng.randint(3,49),rng.randint(2,9)
            c = b + d*rng.randint(2,17)
            if kind == 3:
                a *= d
            vals = (a*(c-b)/d,a*b*d,a*(c-b)*d,a*10*b/d)
            gold = int(vals[kind])
            signature = (kind,a,b,c if kind in (0,2) else None,d)
            text = SCIENCE[kind][column].format(a=a,b=b,c=c,d=d)+" "+FRAMES[split][0]
            task = "science"
        else:
            names = rng.sample(["alder","ash","beech","birch","cedar","elm","fir","larch","oak","pine","rose","yew"],6)
            nums = rng.sample(range(10,96),6)
            limit = rng.choice(sorted(nums)[2:5])
            signature = tuple(zip(names,nums))+(limit,)
            gold = {"names":[n for n,v in zip(names,nums) if v>=limit],"total":sum(v for v in nums if v>=limit)}
            records = ", ".join(f"{n} {v}" for n,v in zip(names,nums))
            text = FORMATS[column].format(records=records,limit=limit)+" "+FRAMES[split][1]
            task = "format"
        # A stable partition prevents the same latent instance crossing template splits.
        key = hashlib.sha256(repr(signature).encode()).hexdigest()
        partition = int(key[:6],16)%10
        if key in seen or not (partition < 8 if split == "train" else partition == (8 if split == "dev" else 9)):
            continue
        seen.add(key)
        result.append(dict(id=key, prompt=text, task=task, gold=gold))
    return result


def checks(row, response):
    s=response.strip()
    if row["task"]=="general":
        end,avoid,count=row["gold"]
        return [s.endswith(end), re.search(r"\b"+avoid+r"\b",s,re.I) is None,
                len(re.findall(r"^\s*[-*]\s+\S",s,re.M))==count]
    if row["task"]=="rule":
        return [s == row["gold"]]
    if row["task"]=="science":
        if not NUMERIC_RESPONSE.fullmatch(s):return [False]
        return [math.isclose(float(s.replace(",","")),row["gold"],abs_tol=1e-8)]
    try:
        obj=json.loads(s)
    except ValueError:
        obj=None
    exact=isinstance(obj,dict) and set(obj)=={"names","total"}
    return [exact, isinstance(obj,dict) and obj.get("names")==row["gold"]["names"],
            isinstance(obj,dict) and obj.get("total")==row["gold"]["total"]]


def control(split,n):
    rng=random.Random(SEEDS[split]+216)
    words=("dax","wug","blick","zib")
    labels=("opal","reed","fern","clay")
    output=[]
    for i in range(n):
        w=rng.randrange(4)
        serial=rng.randrange(10**8)
        output.append(dict(id=f"rule-{split}-{i}",task="rule",gold=labels[w],
                           prompt=f"Dispatch code {words[w]} / shipment {serial}. Return its assigned routing label alone."))
    return output


def general(split,n):
    """Untrained checklist-writing constraints separate from JSON and science tasks."""
    rng=random.Random(SEEDS[split]+45)
    topics=["camping","birdwatching","cooking","packing books","ice skating","a museum visit",
            "a board game night","gardening","photography","a choir rehearsal","cycling","a school play",
            "painting","taking a ferry","a bake sale","a neighborhood cleanup"]
    out=[]
    for i in range(n):
        end=f"{rng.choice(['Finished','Reviewed','Recorded','Complete'])} {rng.randrange(10000,99999)}."
        avoid=rng.choice(["important","ensure","remember","plan","always","carefully","consider","also"])
        count=rng.randrange(2,6)
        text=f"Write a checklist for {rng.choice(topics)}. Use exactly {count} bullet lines beginning with a hyphen or asterisk. Avoid the word '{avoid}'. After the checklist, finish with the exact text: {end}"
        out.append(dict(id=f"general-{split}-{i}",task="general",gold=[end,avoid,count],prompt=text))
    return out
