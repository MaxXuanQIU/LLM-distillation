"""Recheck the archived KL results without relying on the manuscript's counts."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re
from statistics import mean, stdev

from studies.transfer.review_data import SEEDS
from studies.transfer.science_content import final_value
from studies.transfer.tasks import bank

RESULTS = Path("results/transfer")
ORDERS = {"full": (*SEEDS,20261120,20261121), "matched": SEEDS}
QUESTIONS = [r for r in bank("confirm",384) if r["task"]=="science"]
GOLD = {r["id"]:r["gold"] for r in QUESTIONS}
SCENARIOS = ("net force","electrical energy","heat","lifting power")
LITERAL = re.compile(r"[-+]?(?:[0-9]+(?:,[0-9]{3})*(?:\.[0-9]+)?|\.[0-9]+)(?:[Ee][-+]?[0-9]+)?")


def last_number(response):
    literals = LITERAL.findall(response)
    return float(literals[-1].replace(",","")) if literals else None


def generations(folder, name):
    records = [r for file in sorted((folder/name).glob("*.json")) for r in json.loads(file.read_text())
               if r["task"]=="science"]
    assert len(records)==192 and {r["id"] for r in records}==set(GOLD),name
    return {r["id"]:r["response"] for r in records}


def strip_unit(response):
    text = response.strip()
    body, sep, tail = text.rpartition("\n")
    if sep and tail.strip(" \t*$._").lower() in {"n","w","j","watts","joules","newtons"}:
        return final_value(body)
    return final_value(response)


def match(x, y):
    return (x is not None and y is not None and math.isfinite(x) and math.isfinite(y)
            and math.isclose(x,y,abs_tol=1e-8))


def correct(values):
    return {k:match(v,GOLD[k]) for k,v in values.items()}


def scores(folder, name):
    rows = generations(folder,name)
    values = {k:final_value(s) for k,s in rows.items()}
    saved = json.loads((RESULTS/"science_content"/"confirm"/(name+".json")).read_text())["by_id"]
    assert {k:None if v is None else match(v,GOLD[k]) for k,v in values.items()} == saved
    return values, correct({k:last_number(s) for k,s in rows.items()}), correct({k:strip_unit(s) for k,s in rows.items()})


def effect(original, broad, mixed, ids):
    change = {k:int(mixed[k])-int(broad[k]) for k in ids}
    r = sum(d for k,d in change.items() if original[k])
    g = sum(change.values())-r
    return dict(retained=100*r/len(ids), acquired=100*g/len(ids), accuracy=100*(r+g)/len(ids))


def summarize(rows):
    return {metric:{"mean":mean(xs),"sd":round(stdev(xs),10),"min":min(xs),"max":max(xs)}
            for metric in rows[0] for xs in [[row[metric] for row in rows]]}


def compute(folder):
    base, alt_base, unit_base = scores(folder,"E0")
    base = correct(base)
    teacher,_,_ = scores(folder,"Teacher")
    result = {"teacher_correct":sum(correct(teacher).values())}
    for label, seeds in ORDERS.items():
        arm = "kl" if label=="full" else "budget"
        effects, alternative, units = [], [], []
        omissions = {f:[] for f in SCENARIOS}
        pairs = []
        disagreements = Counter()
        for seed in seeds:
            models = []
            agreement = []
            for mix in (0,75):
                name = f"q3-{mix}-16384-{seed}-{arm}-157"
                numbers, other, unit = scores(folder,name)
                right = correct(numbers)
                counts = Counter("gained" if other[k] else "lost" for k in GOLD if other[k]!=right[k])
                disagreements.update(counts)
                agreement.append({label:sum(match(teacher[k],numbers[k]) and right[k]==status for k in GOLD)
                                  for label,status in (("right",True),("wrong",False))})
                models.append((right, other, unit))
            (b,ab,ub),(m,am,um) = models
            units.append(effect(unit_base,ub,um,GOLD))
            pairs.append(agreement)
            effects.append(effect(base,b,m,GOLD))
            alternative.append(effect(alt_base,ab,am,GOLD))
            for i,scenario in enumerate(SCENARIOS):
                retained_ids = [k for j,k in enumerate(GOLD) if j%4!=i]
                omissions[scenario].append(effect(base,b,m,retained_ids))
        match_counts = [{key:sum(p[j][key] for p in pairs) for key in ("right","wrong")} for j in (0,1)]
        result[label] = dict(orders=list(seeds), by_order=effects, effects=summarize(effects),
                             agreement=match_counts, agreement_by_order=pairs,
                             leave_out={k:summarize(v) for k,v in omissions.items()},
                             unit_suffix=summarize(units), alternate=summarize(alternative), alternate_by_order=alternative,
                             alternate_disagreements=disagreements)
    return result


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--folder",type=Path,default=Path("runs/transfer/generated/confirm"))
    results=compute(cli.parse_args().folder)
    target=RESULTS/"review"/"archived_checks.json"
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps(results,indent=2)+"\n")
    print("Teacher correct",results["teacher_correct"])
    for name,orders in ORDERS.items():
        result=results[name]
        print(name, result["agreement"],result["alternate_disagreements"])
        for metric in ("effects","unit_suffix","alternate"):
            print(metric,[[round(x,2) for x in cell.values()] for cell in result[metric].values()])
        for k,v in result["leave_out"].items():
            print(k,[round(x["mean"],2) for x in v.values()])
