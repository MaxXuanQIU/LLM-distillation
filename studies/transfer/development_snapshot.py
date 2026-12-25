"""Paired analyses of development checkpoints before model selection."""
import json
from pathlib import Path
from statistics import mean
from collections import Counter

from studies.transfer.arc_agreement import interval, read_lines
from studies.transfer.decision_formats import components
from studies.transfer.science_content import coverage_interaction, physics_families, teacher_value_agreement

OUT = Path("results/transfer")
ARCHIVED = ("E0", "E1", "E2", "E3", "E4", "Teacher")
SEEDS = (20261117, 20261118, 20261119)


def load(path):
    return json.loads(path.read_text())


def indexed(rows, value):
    result = {r["id"]: value(r) for r in rows}
    assert len(result) == len(rows)
    return result


def paired(before, after):
    assert before.keys() == after.keys()
    differences = {i: int(after[i]) - int(before[i]) for i in before}
    return dict(n=len(before), before=sum(before.values()), after=sum(after.values()),
                gained=sum(d == 1 for d in differences.values()),
                lost=sum(d == -1 for d in differences.values())), differences


def summarize(differences):
    values = list(differences)
    return {"mean": mean(values), "item_ci95": interval(values)}


def dev_scores(name):
    data = load(OUT / "measures" / "dev" / f"{name}.json")
    content = load(OUT / "science_content" / "dev" / f"{name}.json")
    scores = {"arc": indexed(data["arc"], lambda r: r["correct"]),
              "final_value": {i: v is True for i, v in content["by_id"].items()}}
    for task in ("science", "format", "general"):
        rows = [r for r in data["covered"] if r["task"] == task]
        scores[task] = indexed(rows, lambda r: all(r["checks"]))
    assert scores["science"].keys() == scores["final_value"].keys()
    assert len(scores["arc"]) == 128 and all(len(v) == 64 for k, v in scores.items() if k != "arc")
    return scores


def compare_task(pairs):
    per_seed, differences = zip(*(paired(a, b) for a, b in pairs))
    assert all(d.keys() == differences[0].keys() for d in differences)
    average = (100 * mean(d[i] for d in differences) for i in differences[0])
    return dict(per_seed=per_seed, difference_pp=summarize(average))


def numerical_comparison(references, targets):
    pairs, transitions, number_only_pairs = [], [], []
    label = {True:"correct", False:"wrong", None:"unresolved"}
    for a,b in zip(references,targets,strict=True):
        records = [load(OUT/"science_content"/"dev"/f"{n}.json") for n in (a,b)]
        before,after = (r["by_id"] for r in records)
        assert before.keys() == after.keys()
        if all("number_only_ids" in r for r in records):
            flags = [set(r["number_only_ids"]) for r in records]
            number_only_pairs.append(tuple({i:i in ids for i in before} for ids in flags))
        changes = Counter(f"{label[old]} to {label[after[i]]}" for i,old in before.items())
        transitions.append(dict(sorted(changes.items())))
        pairs.append(tuple({i:v is True for i,v in row.items()} for row in (before,after)))
    result = dict(**compare_task(pairs), state_transitions=transitions)
    if len(number_only_pairs) == len(pairs):
        result["number_only"] = compare_task(number_only_pairs)
    return result


def compare_dev(references, targets):
    pairs = [(dev_scores(a), dev_scores(b)) for a, b in zip(references, targets, strict=True)]
    result = {task:compare_task([(a[task],b[task]) for a,b in pairs])
              for task in pairs[0][0] if task!="final_value"}
    result["final_value"] = numerical_comparison(references,targets)
    return result


def archived_diagnostics():
    blind = load(OUT / "blind_arc.json")
    assert set(blind) == set(ARCHIVED)
    teacher = indexed(load(OUT / "diagnostics" / "Teacher.json")["arc"], lambda r: r)
    summaries = {}
    measures = {}
    for name in ARCHIVED:
        data = load(OUT / "diagnostics" / f"{name}.json")
        held, arc = data["heldout"], data["arc"]
        assert len(held) == 200 and len(arc) == 400 and len(blind[name]) == 32
        tokens = sum(r["tokens"] for r in held)
        letter = indexed(read_lines(Path("results") / name / "arc.jsonl"), lambda r: r["correct"])
        fields = {k: indexed(arc, lambda r: r[k]) for k in
                  ("decision_kl", "letter_conditional_kl", "total_letter_mass", "correct_margin",
                   "correct", "hidden_options_correct")}
        assert letter.keys() == fields["correct"].keys()
        if name != "Teacher":
            decomposition = {r["id"]: components(teacher[r["id"]], r) for r in arc}
            for key in ("mass_kl", "weighted_letter_kl", "weighted_other_kl"):
                fields[key] = {i: terms[key] for i, terms in decomposition.items()}
        fields["letter_correct"] = letter
        fields["blind_correct"] = {i: v == "correct" for i, v in blind[name].items()}
        fields["letter_correct_blind_subset"] = {i: letter[i] for i in blind[name]}
        measures[name] = fields
        summaries[name] = dict(heldout_responses=len(held), heldout_tokens=tokens,
                               token_kl=sum(r["sum_kl"] for r in held) / tokens,
                               means={k: mean(values.values()) for k, values in fields.items()})
    base, off = measures["E0"], measures["E2"]
    contrasts = {}
    for k in base:
        assert base[k].keys() == off[k].keys()
        contrasts[k] = summarize(off[k][i] - v for i, v in base[k].items())
    # Compare the training effect across the two scoring methods on the same 400 items.
    changes = [(off["letter_correct"][i] - base["letter_correct"][i]) -
               (off["correct"][i] - base["correct"][i]) for i in base["correct"]]
    contrasts["letter_minus_option_text_effect_pp"] = summarize(100 * v for v in changes)
    return dict(models=summaries, off_policy_minus_original=contrasts)


def endpoint(mix, cap, arm, seed):
    if mix == 0 and cap == 16384 and arm == "sft" and seed == SEEDS[0]:
        return "E1"
    return f"q3-{mix}-{cap}-{seed}-{arm}-157"


def main():
    def models(mix, cap, arm):
        return [endpoint(mix, cap, arm, seed) for seed in SEEDS]

    low = models(75, 16384, "low")[:1]
    full = models(75, 16384, "kl")[:1]
    comparisons = {
        "full_rate_minus_original": (["E0"], full),
        "small_rate_minus_original": (["E0"], low),
        "small_rate_minus_full_rate": (full, low),
        "clipped_minus_long_broad_KL": (models(0, 16384, "kl"), models(0, 1024, "kl")),
        "covered_minus_broad_sampled_SFT": (models(0, 16384, "sft"), models(75, 16384, "sft")),
    }
    def available(names):
        return all((OUT/folder/"dev"/(name+".json")).is_file()
                   for name in names for folder in ("measures","science_content"))
    q25_broad = [f"q25-0-16384-{s}-kl-157" for s in SEEDS]
    q25_covered = [f"q25-75-16384-{s}-kl-157" for s in SEEDS]
    for label,refs,targets in (
        ("q25_teacher_minus_original",["q25-original"],["q25-teacher"]),
        ("q25_broad_KL_minus_original",["q25-original"]*len(SEEDS),q25_broad),
        ("q25_covered_minus_broad_KL",q25_broad,q25_covered),
    ):
        if available(refs+targets):
            comparisons[label] = (refs,targets)
    for mix,label in ((0,"broad"),(75,"covered")):
        severe = models(mix,256,"kl")[:1]
        for cap in (1024,16384):
            reference = models(mix,cap,"kl")[:1]
            if available(severe+reference):
                comparisons[f"severe_minus_{cap}_{label}_KL"] = (reference,severe)
    covered_long = models(75,16384,"kl")
    covered_clipped = models(75,1024,"kl")
    if available(covered_long+covered_clipped):
        comparisons["clipped_minus_long_covered_KL"] = (covered_long,covered_clipped)
    numerical_coverage = {}
    broad = models(0,16384,"kl")
    for mix in (25,75):
        mixed = models(mix,16384,"kl")
        if all((OUT/"science_content"/"dev"/(n+".json")).is_file() for n in mixed):
            numerical_coverage[str(mix)] = numerical_comparison(broad,mixed)
            if mix == 25:
                paired_scores = {
                    seed: tuple(load(OUT/"science_content"/"dev"/(n+".json"))["by_id"] for n in (a,b))
                    for seed,a,b in zip(SEEDS,broad,mixed,strict=True)
                }
                numerical_coverage["25"]["physics_families"] = physics_families("dev",paired_scores)
            if all((OUT/"measures"/"dev"/(n+".json")).is_file() for n in mixed):
                comparisons[f"coverage_{mix}_minus_broad_KL"] = (broad,mixed)
    standard, smaller = models(75,16384,"kl"), models(75,16384,"low")
    for arm,endpoints in (("kl",standard),("low",smaller)):
        early = [n.removesuffix('-157')+'-32' for n in endpoints]
        if available(early+endpoints):
            comparisons[f'update_157_minus_32_{arm}'] = (early,endpoints)
    quarter = models(25,16384,"kl")
    incremental = {}
    if all((OUT/folder/"dev"/(n+".json")).is_file()
           for n in quarter+standard for folder in ("arc_decisions","science_content")):
        arc = {n:indexed(load(OUT/"arc_decisions"/"dev"/(n+".json")),lambda r:r['correct'])
               for n in quarter+standard}
        incremental = dict(reference=quarter,target=standard,
                           arc=compare_task([(arc[a],arc[b]) for a,b in zip(quarter,standard,strict=True)]),
                           final_value=numerical_comparison(quarter,standard))
    if available(standard+smaller):
        comparisons["three_seed_smaller_minus_standard"] = (standard,smaller)
    for arm in ("anchor0.25","anchor1.0"):
        anchored = models(75,16384,arm)
        for label,reference in (("standard",standard),("smaller",smaller)):
            if available(reference+anchored):
                comparisons[f"three_seed_{arm}_minus_{label}_at_157"] = (reference,anchored)
    for step in (32,80,157):
        weak,strong = ([n.removesuffix("-157")+f"-{step}" for n in models(75,16384,arm)]
                       for arm in ("anchor0.25","anchor1.0"))
        if available(weak+strong):
            comparisons[f"three_seed_anchor1.0_minus_anchor0.25_at_{step}"] = (weak,strong)
    analysis = {label: dict(reference=refs, target=models_, tasks=compare_dev(refs, models_))
                for label, (refs, models_) in comparisons.items()}
    output = dict(development=analysis, numerical_coverage=numerical_coverage, coverage_75_minus_25=incremental,
                  archive=archived_diagnostics(),
                  uncertainty="10,000 paired item resamples, keeping seed observations of each item together. "
                              "Intervals condition on the observed training seeds.")
    if available(broad+standard+q25_broad+q25_covered):
        content = {n:load(OUT/"science_content"/"dev"/(n+".json"))
                   for n in broad+standard+q25_broad+q25_covered}
        output["physics_coverage_interaction"] = coverage_interaction(content,SEEDS)
        raw = Path("runs/transfer/generated")
        if all((raw/"dev"/n).is_dir() for n in [*content,"Teacher","q25-teacher"]):
            output["teacher_value_agreement"] = teacher_value_agreement("dev",raw,SEEDS)
    (OUT / "development_snapshot.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
