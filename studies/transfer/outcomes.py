"""Paired acquisition and loss on the unchanged primary-study evaluation items."""
import json
from pathlib import Path

import numpy as np

OUT = Path("results/transfer")


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def summarize(items, draws=10000):
    """Each cluster supplies denominator, gains, losses, and retained successes."""
    array = np.asarray(items, dtype=float)
    rng = np.random.default_rng(20261207)
    totals = array.sum(axis=0)
    estimates = []
    for start in range(0, draws, 100):
        indices = rng.integers(len(array), size=(min(100, draws-start), len(array)))
        boot = array[indices].sum(axis=1)
        estimates.extend(100*(boot[:, 1]-boot[:, 2])/boot[:, 0])
    return dict(units=len(items), denominator=float(totals[0]), gained=float(totals[1]),
                lost=float(totals[2]), retained=float(totals[3]),
                delta_pp=float(100*(totals[1]-totals[2])/totals[0]),
                delta_ci95=np.percentile(estimates,[2.5,97.5]).tolist())


def counts(old, new):
    return np.array([1, int(new and not old), int(old and not new), int(old and new)])


def main():
    base = {r['id']: r for r in rows("results/E0/ifeval.jsonl")}
    teacher = {r['id']: r for r in rows("results/Teacher/ifeval.jsonl")}
    spec = rows("data/ifeval.jsonl")
    output = {}
    def rotations(name):
        return json.loads(Path(f"results/followup/arc/{name}.json").read_text())['rotations']
    old_arc = rotations("E0")
    teacher_arc = rotations("Teacher")
    def across_options(arr):
        return "all" if all(x["correct"] for x in arr) else "some" if any(x["correct"] for x in arr) else "none"
    for name in ("E1","E2","E3","E4"):
        new = {r['id']: r for r in rows(f"results/{name}/ifeval.jsonl")}
        groups = {}
        for r in spec:
            key = r['id']
            within = {}
            for typ, a, b, t in zip(r['instruction_id_list'],base[key]['inst_level_strict_acc'],
                                   new[key]['inst_level_strict_acc'],teacher[key]['inst_level_strict_acc'],strict=True):
                for group in ("all",typ,"teacher_pass" if t else "teacher_fail"):
                    within[group] = within.get(group, 0) + counts(a,b)
            for group, value in within.items():
                groups.setdefault(group, []).append(value)
        new_arc = rotations(name)
        arcs = [[counts(a['correct'],b['correct']) for a,b in zip(old_arc[k],new_arc[k],strict=True)] for k in old_arc]
        robust={k:{l:0 for l in ("all","some","none")} for k in ("all","some","none")}
        jointly_correct={k:0 for k in ("all","some","none")}
        for k,base_rot in old_arc.items():
            source,target=across_options(base_rot),across_options(new_arc[k])
            robust[source][target]+=1
            if source==across_options(teacher_arc[k])=="all":
                jointly_correct[target]+=1
        output[name] = dict(rotation_correctness_transitions=robust,jointly_correct_at_every_rotation=jointly_correct,
                            ifeval={k:summarize(v) for k,v in groups.items()},
                            arc=summarize([v[0] for v in arcs]),
                            rotated=summarize([np.mean(v,axis=0) for v in arcs]))
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"archived_transitions.json").write_text(json.dumps(output,indent=2)+"\n")


if __name__ == "__main__":
    main()
