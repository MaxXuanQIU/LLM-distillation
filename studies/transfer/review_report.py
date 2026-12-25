"""Summarize complete paired groups only, including their interactions and token-count checks."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from studies.transfer.review_data import SEEDS, FORMATS, VALUES
from studies.transfer.review_queue import jobs

ROOT = Path("results/transfer")
OUT = ROOT/"review"


def read(path):
    return json.loads(path.read_text())


def write(path, text):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".new")
    tmp.write_text(text)
    tmp.replace(path)


def kl_model(coverage, seed, arm="budget"):
    return f"q3-{coverage}-16384-{seed}-{arm}-157"


def recipe(subject, seed, size="small", draw="initial"):
    if size=="small" and draw=="initial" and subject in ("neither","both"):
        return kl_model(75 if subject=="both" else 0,seed)
    return f"{size}_{draw}_{seed}_{subject}"


def groups():
    """Signed linear contrasts. All coefficients sum to zero and apply within order."""
    def pair(label, left, right, split="heldout", size="small", dataset="initial", seeds=SEEDS,
             matched=True):
        names = [(w,[recipe(condition, seed, size, dataset) for seed in seeds])
                 for condition,w in ((left,1),(right,-1))]
        return label, split, size, names, matched

    def interaction(label, conditions):
        weights = (1,-1,-1,1)
        names = [(w,[recipe(c,seed) for seed in SEEDS]) for c,w in zip(conditions,weights,strict=True)]
        return label,"heldout","small",names,False

    for left,right in (("both","neither"),("physics","neither"),("json","neither"),
                       ("both","json"),("both","physics"),("physics","json")):
        yield pair(f"Matched, {left} minus {right}",left,right)
    yield interaction("Physics by JSON interaction",("both","physics","json","neither"))
    for left in ("physics75","json75"):
        yield (f"Full, {left} minus mixed","heldout","small",[
            (1,[recipe(left,s) for s in SEEDS]), (-1,[kl_model(75,s,"kl") for s in SEEDS])],False)
    yield pair("Full, physics75 minus json75","physics75","json75",matched=False)
    for split in ("heldout","extra","gsm"):
        for size in ("small","large"):
            if split=="heldout" and size=="small":
                continue
            yield pair(f"{size}, {split}, mixed minus broad","both","neither",split,size)
    for draw in ("initial","draw1","draw2"):
        yield pair(f"Corpus {draw}, mixed minus broad","both","neither",dataset=draw,seeds=SEEDS[:1])
    for form in FORMATS:
        yield pair(f"{form}, gold minus sampled",form+"-gold",form+"-sampled")
    for value in VALUES:
        for left,right in (("worked","short"),("context","short"),("worked","context")):
            yield pair(f"{value}, {left} minus {right}",left+"-"+value,right+"-"+value,
                       matched=left=="context")
    for form in ("worked","context"):
        yield interaction(f"Correction interaction, {form} minus short",
                          (form+"-gold",form+"-sampled","short-gold","short-sampled"))


@lru_cache(None)
def scores(model,split):
    if split=="heldout" and (model.startswith("q3-") or model=="E0"):
        path = ROOT/"science_content/confirm"/(model+".json")
        return {k:int(y is True) for k,y in read(path)["by_id"].items()}
    return {k:int(row["correct"]) for k,row in read(OUT/"scores"/split/(model+".json"))["items"].items()}


@lru_cache(None)
def tokens(model):
    archived = model.startswith("q3-")
    path = ROOT/"training"/(model.removesuffix("-157")+".json") if archived else OUT/"training"/(model+".json")
    result = [step["tokens"] for step in read(path)["history"]]
    assert len(result)==157
    if not archived:
        assert result==read(OUT/"inputs"/(model+".json"))["counts"]
    return result


def statistics(effects):
    mean_values = effects.mean(axis=0)
    rng = np.random.default_rng(20261207)
    n = len(mean_values)
    means = np.concatenate([mean_values[rng.integers(n,size=(100,n))].mean(axis=1) for _ in range(100)])
    orders = effects.mean(axis=1)
    return dict(mean=float(orders.mean()),by_order=orders.tolist(),sd=float(np.std(orders,ddof=1)) if len(orders)>1 else None,
                interval=np.percentile(means,[2.5,97.5]).tolist())


def compare(split,size,arms,matched):
    baseline = "E0" if size=="small" else "large-original"
    original = scores(baseline,split)
    assert len(original)==192
    ids = list(original)
    mask = np.array([original[k] for k in ids])
    assert sum(w for w,_ in arms)==0
    count, = {len(names) for _,names in arms}
    delta = np.zeros((count,len(ids)),dtype=int)
    totals = {}
    for weight,names in arms:
        for i,name in enumerate(names):
            outcomes = scores(name,split)
            assert outcomes.keys()==original.keys()
            y = np.array([outcomes[k] for k in ids])
            delta[i] += weight*y
            totals[name] = dict(retained=int((y*mask).sum()),acquired=int((y*(1-mask)).sum()),
                                correct=int(y.sum()),tokens=sum(tokens(name)))
            if matched:
                assert tokens(name)==tokens(arms[0][1][i]), (name,arms[0][1][i])
    parts = {"retained":statistics(100*delta*mask), "acquired":statistics(100*delta*(1-mask)),
             "accuracy":statistics(100*delta)}
    assert np.isclose(parts["retained"]["mean"]+parts["acquired"]["mean"],parts["accuracy"]["mean"])
    return dict(split=split,size=size,coefficients=arms,paired_orders=count,original=int(mask.sum()),
                counts=totals,effects=parts)


def render(table,missing):
    lines = ["# Paired follow-up comparisons","",
             "All effects are percentage points per 100 questions. Retention and acquisition use the unmodified "
             "student of the same size on the same test. Brackets give 95% paired question intervals, conditional "
             "on the observed training orders. The interaction subtracts the second simple effect from the first. "
             "Individual comparisons and order variation are stored in contrasts.json.","",
             "The matched cells replace 1,875 prompts with each named subject. Both replaces 3,750. "
             "The physics75 and json75 conditions replace all 3,750 with one subject and use full answers.","",
             "| Comparison | Orders | Retained | Acquired | Accuracy |","|---|---:|---:|---:|---:|"]
    for label,record in table.items():
        cells = [label,str(record["paired_orders"])]
        for field in ("retained","acquired","accuracy"):
            stats = record["effects"][field]
            lo,hi = stats["interval"]
            cells.append(f"{stats['mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append("| "+" | ".join(cells)+" |")
    if missing:
        lines.extend(["",f"{len(missing)} comparisons still lack complete paired results."])
    return "\n".join(lines)+"\n"


def main(partial):
    if not partial:
        absent = [k for k,spec in jobs().items() if not Path(spec["output"]).exists()]
        if absent:
            raise RuntimeError(f"{len(absent)} incomplete jobs, beginning with {absent[:3]}")
    table,missing = {},[]
    for label,split,size,arms,matched in groups():
        try:
            table[label]=compare(split,size,arms,matched)
        except FileNotFoundError:
            if not partial:
                raise
            missing.append(label)
    assert len(table)+len(missing)==len(list(groups()))
    write(OUT/"contrasts.json",json.dumps(dict(completed=table,missing=missing),indent=2)+"\n")
    write(OUT/"report.md",render(table,missing))
    print(f"{len(table)} complete comparisons, {len(missing)} pending.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--partial",action="store_true")
    main(ap.parse_args().partial)
