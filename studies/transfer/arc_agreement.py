"""Compare normalized letter probabilities and top-choice agreement on paired ARC items."""
import json
import math
import random
import statistics
from pathlib import Path


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def compare(teacher, student):
    values=[]
    for t,s in zip(teacher,student,strict=True):
        assert t["id"]==s["id"] and t["answer"]==s["answer"]
        p,q=t["choice_logprobs"],s["choice_logprobs"]
        assert all(abs(sum(map(math.exp,logs))-1)<1e-5 for logs in (p,q))
        kl=sum(math.exp(a)*(a-b) for a,b in zip(p,q,strict=True))
        values.append((kl,int(t["prediction"]==s["prediction"]),int(s["correct"])))
    return values


def transition_by_teacher(original, student, teacher):
    """Pair observed decisions and count which losses coincide with a teacher error."""
    cells = {k:{"original_correct":0, "original_wrong":0, "gains":0, "losses":0}
             for k in ("teacher_correct","teacher_wrong")}
    copied_errors = 0
    for old, new, ref in zip(original,student,teacher,strict=True):
        assert old["id"] == new["id"] == ref["id"] and old["answer"] == new["answer"] == ref["answer"]
        group = cells["teacher_correct" if ref["correct"] else "teacher_wrong"]
        group["original_correct" if old["correct"] else "original_wrong"] += 1
        group["gains"] += int(new["correct"] and not old["correct"])
        loss = old["correct"] and not new["correct"]
        group["losses"] += int(loss)
        copied_errors += int(loss and new["prediction"] == ref["prediction"])
    return {"strata":cells, "losses_matching_wrong_teacher_choice":copied_errors}


def interval(items):
    rng=random.Random(20261207)
    estimates=sorted(sum(rng.choices(items,k=len(items)))/len(items) for _ in range(10000))
    return [estimates[249],estimates[9749]]


def summarize(base,states):
    cells={"Original student":base,**states}
    summary={str(n):dict(mean_kl=statistics.mean(x[0] for x in v),agree=sum(x[1] for x in v),correct=sum(x[2] for x in v))
             for n,v in cells.items()}
    intervals={}
    for column,metric,factor in ((0,"kl_difference",1),(1,"agreement_difference_pp",100),(2,"accuracy_difference_pp",100)):
        changes=[factor*(statistics.mean(v[i][column] for v in states.values())-b[column])
                 for i,b in enumerate(base)]
        intervals[metric]=dict(mean=statistics.mean(changes),item_ci95=interval(changes))
    return dict(n=len(base),cells=summary,changes=intervals)


def main():
    out=Path("results/transfer/replications")
    teacher=read_lines("results/Teacher/arc.jsonl")
    base=compare(teacher,read_lines("results/E0/arc.jsonl"))
    states={20261117:compare(teacher,read_lines("results/E2/arc.jsonl"))}
    for seed in (20261118,20261119):
        answers=json.loads((out/f"arc-{seed}.json").read_text())["answers"]
        states[seed]=compare(teacher,answers)
    result=summarize(base,states)
    summary,intervals=result["cells"],result["changes"]
    (out/"arc_agreement.json").write_text(json.dumps(result,indent=2)+"\n")
    lines=["# Teacher agreement at the ARC answer decision","",
           "Each model supplies next-letter probabilities normalized over the available answer choices. "
           "Forward KL uses the teacher as the reference. Top-choice agreement counts questions on which "
           "both models select the same letter. All conditions use the original 400 questions in their original order.","",
           "| Condition | Mean teacher-to-student KL (nats) | Same top choice as teacher / 400 |",
           "|---|---:|---:|"]
    for n,x in summary.items():
        lines.append(f"| {n} | {x['mean_kl']:.4f} | {x['agree']} |")
    k=intervals["kl_difference"];a=intervals["agreement_difference_pp"]
    lines+=["",
            f"Averaging the three seeds gives a KL change of {k['mean']:+.4f} nats "
            f"(95% item interval {k['item_ci95'][0]:+.4f} to {k['item_ci95'][1]:+.4f}). "
            f"Top-choice agreement changed by {a['mean']:+.2f} percentage points "
            f"({a['item_ci95'][0]:+.2f} to {a['item_ci95'][1]:+.2f}).",
            "", "The exploratory calculation uses stored probabilities from the same 400 questions whose accuracy "
            "decline prompted the analysis. The intervals resample whole questions with all three checkpoints paired. "
            "Letter-conditional KL omits the probability assigned to tokens outside the valid choices."]
    (out/"arc_agreement.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
