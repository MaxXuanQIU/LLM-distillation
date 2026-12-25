"""Score a single explicit terminal numerical claim, independently of the gold value."""
import fcntl
import json
import math
import re
from pathlib import Path

from studies.transfer.tasks import NUMERIC_RESPONSE, SCIENCE, SEEDS, bank

NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
UNITS = r"(?:N|J|W|newtons?|joules?|watts?)"


def final_value(text):
    ignored = {"", "$$", r"\]", r"\)", "~~~", chr(96)*3}
    lines = [line.strip() for line in text.splitlines() if line.strip() not in ignored]
    if not lines:
        return None
    line = lines[-1]
    if len(line) > 260 or "?" in line:
        return None
    nums = re.findall(NUMBER, line)
    if len(nums) != 1:
        return None
    simple = line.strip(" *$\\" + chr(96) + "![]{}").removesuffix(".")
    explicit = re.fullmatch(rf"{NUMBER}\s*{UNITS}?", simple, re.I)
    if not explicit and not re.search(r"answer|\\boxed\{|newtons?|joules?|watts?|force|energy|power", line, re.I):
        return None
    return float(nums[0].replace(",", ""))


def score(folder, split):
    targets = {r["id"]:r["gold"] for r in bank(split,128 if split=="dev" else 384) if r["task"]=="science"}
    values = {}
    number_only = []
    for file in sorted(Path(folder).glob("*.json")):
        for row in json.loads(file.read_text()):
            if row["task"]=="science":
                if NUMERIC_RESPONSE.fullmatch(row["response"].strip()):
                    number_only.append(row["id"])
                pred = final_value(row["response"])
                values[row["id"]] = None if pred is None else math.isclose(pred,targets[row["id"]],abs_tol=1e-8)
    assert values.keys()==targets.keys()
    return dict(n=len(values),correct=sum(v is True for v in values.values()),
                wrong=sum(v is False for v in values.values()),unresolved=sum(v is None for v in values.values()),
                number_only=len(number_only),number_only_ids=sorted(number_only),by_id=values)


def acquired(base,new):
    before,after=base["by_id"],new["by_id"]
    assert before.keys()==after.keys()
    return sum(v is True and before[k] is not True for k,v in after.items())/len(after)


def numerical_transitions(before, after):
    """Separate accuracy changes involving an explicit wrong number or an unresolved claim."""
    from collections import Counter

    assert before.keys()==after.keys()
    counts = Counter((before[i],after[i]) for i in before)
    return dict(wrong_to_correct=counts[False,True], unresolved_to_correct=counts[None,True],
                correct_to_wrong=counts[True,False], correct_to_unresolved=counts[True,None])


def coverage_interaction(results, seeds):
    """Compare the two coverage effects on identical questions and training orders."""
    from statistics import mean
    from studies.transfer.arc_agreement import interval

    changes = {}
    for pair in ("q3","q25"):
        for seed in seeds:
            broad,mixed = (results[f"{pair}-{mix}-16384-{seed}-kl-157"]["by_id"] for mix in (0,75))
            assert broad.keys() == mixed.keys()
            changes[pair,seed] = {i:(mixed[i] is True)-(broad[i] is True) for i in broad}
    ids = next(iter(changes.values())).keys()
    assert all(scores.keys() == ids for scores in changes.values())
    per_seed = {str(seed):100*mean(changes["q3",seed][i]-changes["q25",seed][i] for i in ids)
                for seed in seeds}
    per_item = [100*mean(changes["q3",seed][i]-changes["q25",seed][i] for seed in seeds) for i in ids]
    return dict(n=len(ids), per_seed_pp=per_seed, difference_pp=mean(per_item),
                paired_item_ci95=interval(per_item))


def teacher_value_agreement(split, root, seeds):
    """Count matching explicit final values on the same questions for each model pair."""
    from collections import Counter

    gold = {r["id"]:r["gold"] for r in bank(split,128 if split=="dev" else 384) if r["task"]=="science"}
    def values(name):
        output = {}
        for file in sorted((root/split/name).glob("*.json")):
            for row in json.loads(file.read_text()):
                if row["task"]=="science":
                    assert row["id"] not in output
                    output[row["id"]] = final_value(row["response"])
        assert output.keys() == gold.keys(), name
        return output

    result = {}
    for pair,reference in (("q3","Teacher"),("q25","q25-teacher")):
        teacher = values(reference)
        cells = {}
        for mix in (0,75):
            cell = cells[str(mix)] = {}
            for seed in seeds:
                student = values(f"{pair}-{mix}-16384-{seed}-kl-157")
                numbers = Counter(v for v in student.values() if v is not None and math.isfinite(v))
                both = [i for i in gold if student[i] is not None and teacher[i] is not None
                        and math.isfinite(student[i]) and math.isfinite(teacher[i])]
                same = [i for i in both if math.isclose(student[i],teacher[i],abs_tol=1e-8)]
                correct = sum(math.isclose(teacher[i],gold[i],abs_tol=1e-8) for i in same)
                cell[str(seed)] = dict(n=len(gold), both_resolved=len(both), matching=len(same),
                                       matching_correct=correct, matching_wrong=len(same)-correct,
                                       distinct_student_values=len(numbers), most_frequent_count=max(numbers.values(),default=0))
        result[pair] = cells
    return result


def physics_families(split, pairs):
    """Describe paired numerical outcomes for every physics scenario in the fixed bank."""
    column = list(SEEDS).index(split)
    families = ("net force", "electrical energy", "heat", "lifting power")
    rows = [r for r in bank(split, 128 if split == "dev" else 384) if r["task"] == "science"]
    ids = {r["id"] for r in rows}
    assert all(before.keys() == after.keys() == ids for before,after in pairs.values())
    result = {}
    for family, template in zip(families, SCIENCE, strict=True):
        prefix = template[column].split("{", 1)[0]
        subset = [r["id"] for r in rows if r["prompt"].startswith(prefix)]
        assert len(subset) == len(rows) // len(families)
        by_seed = {}
        for seed, (before, after) in pairs.items():
            by_seed[str(seed)] = dict(
                broad_correct=sum(before[i] is True for i in subset),
                covered_correct=sum(after[i] is True for i in subset),
                broad_unresolved=sum(before[i] is None for i in subset),
                covered_unresolved=sum(after[i] is None for i in subset),
                gained=sum(before[i] is not True and after[i] is True for i in subset),
                lost=sum(before[i] is True and after[i] is not True for i in subset),
            )
        result[family] = dict(n=len(subset), per_seed=by_seed)
    return result


def save_scores(name,split):
    from kd.common import write_json
    from studies.transfer.engine import RAW,OUT
    locks = RAW/"locks"
    locks.mkdir(parents=True,exist_ok=True)
    with (locks/f"science-content-{split}-{name}.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        result=score(RAW/"generated"/split/name,split)
        write_json(OUT/"science_content"/split/(name+".json"),result)
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("split",choices=["dev","confirm"])
    parser.add_argument("name", nargs="+")
    args=parser.parse_args()
    for name in args.name:
        save_scores(name,args.split)
