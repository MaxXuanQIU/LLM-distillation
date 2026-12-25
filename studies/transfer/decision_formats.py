"""Analyze the same ARC questions under letter and option-text scoring."""
import json
import math
from pathlib import Path
from statistics import mean

from studies.transfer.arc_agreement import interval


def components(teacher, student):
    """Partition full-vocabulary KL by membership in the set of valid answer letters."""
    if "letter_other_logmass" in teacher:
        logits = zip(teacher["letter_other_logmass"], student["letter_other_logmass"], strict=True)
        binary = sum(math.exp(log_p) * (log_p - log_q) for log_p, log_q in logits)
        p = math.exp(teacher["letter_other_logmass"][0])
    else:
        # Earlier archived files store the FP32 softmax sum on valid letters.
        p, q = teacher["total_letter_mass"], student["total_letter_mass"]
        assert 0 <= p <= 1 + 1e-6 and 0 < q < 1
        p = min(1.0, p)
        binary = sum(a * math.log(a / b) for a, b in ((p, q), (1-p, 1-q)) if a > 0)
    letters = p * student["letter_conditional_kl"]
    rest = student["decision_kl"] - binary - letters
    return {"mass_kl": binary, "weighted_letter_kl": letters, "weighted_other_kl": rest}


def fresh_summary(folder, names):
    def rows(name):
        data = json.loads((Path(folder) / (name + ".json")).read_text())
        by_id = {row["id"]: row for row in data}
        assert len(by_id) == len(data) == 384
        return by_id

    return paired_formats(rows("Teacher"), {n:rows(n) for n in ["E0", *names]}, names)


def paired_formats(teacher, students, names):
    means = {}
    states = {}
    for name in ["E0", *names]:
        student = students[name]
        assert teacher.keys() == student.keys()
        items = {}
        for i, row in student.items():
            assert teacher[i]["gold"] == row["gold"]
            items[i] = dict(**components(teacher[i], row),
                            decision_kl=row["decision_kl"], letter_kl=row["letter_conditional_kl"],
                            letter_mass_pp=100*row["total_letter_mass"],
                            letter_accuracy_pp=100*int(row["letter_correct"]),
                            text_accuracy_pp=100*int(row["correct"]),
                            letter_minus_text_pp=100*(row["letter_correct"]-row["correct"]))
        states[name] = items
        means[name] = {key: mean(r[key] for r in items.values()) for key in next(iter(items.values()))}
    differences = {}
    for key in means["E0"]:
        values = [mean(states[n][i][key] for n in names) - base[key] for i, base in states["E0"].items()]
        differences[key] = dict(mean=mean(values), paired_item_ci95=interval(values),
                                seed_differences=[means[n][key]-means["E0"][key] for n in names])
    return {"means": means, "off_policy_minus_original": differences}


if __name__ == "__main__":
    from kd.common import write_json
    from studies.transfer.engine import OUT, SEEDS, ident

    folder = OUT/"decision_formats"
    names = [ident("q3",0,16384,s,"kl")+"-157" for s in SEEDS]
    write_json(folder/"summary.json",fresh_summary(folder,names))
