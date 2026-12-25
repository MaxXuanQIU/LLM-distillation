"""Make an offline blinded transcription packet. Only explicit external ratings enter scoring."""
import argparse
from collections import defaultdict, Counter
import json
import math
from pathlib import Path
import random

from studies.transfer.review_data import SEEDS, digest
from studies.transfer.review_evidence import GOLD, QUESTIONS, ORDERS, RESULTS, generations, match
from studies.transfer.science_content import final_value

SPECS = {
    "matched": ("q3-0-16384-{}-budget-157", "q3-75-16384-{}-budget-157",
                {"loss":6,"gain":6,"both":6,"neither":6}),
    "full": ("q3-0-16384-{}-kl-157", "q3-75-16384-{}-kl-157",
             {"loss":6,"gain":6,"both":6,"neither":6}),
    "verified": ("q3-75-16384-{}-sft-157", "q3-75-16384-{}-verified-157",
                 {"loss":7,"both":3,"neither":5}),
    "second": ("q25-0-16384-{}-kl-157", "q25-75-16384-{}-kl-157",
               {"loss":7,"gain":1,"neither":7}),
}
PRIVATE = Path("runs/transfer/physics-audit")
PACKET = PRIVATE/"physics-audit.html"


def sample(folder):
    prompts = {r["id"]:r["prompt"] for r in QUESTIONS}
    rng = random.Random(20261220)
    cases = []

    def choose(label, groups, quotas):
        assert set(groups)==set(quotas)
        for kind,n in quotas.items():
            for name,k,text in rng.sample(groups[kind],n):
                cases.append((label,kind,name,k,text))

    initial = defaultdict(list)
    for k,text in generations(folder,"E0").items():
        value = final_value(text)
        initial["missing" if value is None else "correct" if match(value,GOLD[k]) else "wrong"].append(("E0",k,text))
    choose("initial",initial,{"missing":8,"correct":8,"wrong":8})
    for comparison,(left,right,quota) in SPECS.items():
        groups = [defaultdict(list),defaultdict(list)]
        for seed in ORDERS.get(comparison,SEEDS):
            names = [left.format(seed),right.format(seed)]
            a,b = [generations(folder,n) for n in names]
            for k,g in GOLD.items():
                ok = match(final_value(a[k]),g),match(final_value(b[k]),g)
                label = {(True,True):"both", (True,False):"loss", (False,True):"gain", (False,False):"neither"}[ok]
                for group,name,rows in zip(groups,names,(a,b),strict=True):
                    group[label].append((name,k,rows[k]))
        for j,group in enumerate(groups):
            choose(f"{comparison}-{j}",group,quota)
    assert len(cases)==len({(n,k) for _,_,n,k,_ in cases})==180
    rng.shuffle(cases)
    blind, key = [], {}
    for index,(arm,kind,name,k,text) in enumerate(cases):
        code = digest(f"{index}-{text}")[:16]
        blind.append({"id":code,"question":prompts[k],"response":text})
        key[code] = dict(arm=arm,kind=kind,model=name,item=k,gold=GOLD[k],automatic=final_value(text))
    return blind,key


def export(folder):
    blind,key = sample(folder)
    PRIVATE.mkdir(parents=True,exist_ok=True)
    (PRIVATE/"key.json").write_text(json.dumps(key,indent=2)+"\n")
    payload = json.dumps(blind,ensure_ascii=True).replace("<",r"\u003c")
    template = Path(__file__).with_name("review_audit.html").read_text()
    PACKET.write_text(template.replace("__BLIND_ITEMS__",payload).replace("__PACKET_ID__",digest(payload)[:16]))


def score(ratings):
    key = json.loads((PRIVATE/"key.json").read_text())
    humans = json.loads(Path(ratings).read_text())
    if not isinstance(humans,dict) or set(humans) != set(key):
        raise ValueError("Expected one transcription per response. Check the packet version and missing entries.")
    counts = Counter(tp=0, tn=0, fp=0, fn=0)
    mismatches = []
    for code,row in key.items():
        v = humans[code]
        if v!="unresolved" and (isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v)):
            raise ValueError(f"Invalid transcript {code}")
        human = None if v=="unresolved" else v
        auto = row["automatic"]
        equal = (auto is None and human is None) or match(auto,human)
        a,b = match(auto,row["gold"]),match(human,row["gold"])
        counts["same_value_or_both_unresolved"] += int(equal)
        counts["same_correctness"] += int(a==b)
        counts[{(True,True):"tp",(False,False):"tn",(True,False):"fp",(False,True):"fn"}[a,b]] += 1
        if not equal:
            mismatches.append(dict(code=code,manual=human,**row))
    return dict(n=len(key),counts=dict(counts),disagreements=mismatches,
                scope="Unweighted results describe the stratified audit sample only.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/transfer/generated/confirm"))
    parser.add_argument("--ratings",type=Path)
    args=parser.parse_args()
    if args.ratings:
        print(json.dumps(score(args.ratings),indent=2))
    else:
        export(args.folder)
