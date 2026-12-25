"""Pair the original 541 IFEval prompts across the three broad off-policy training seeds."""
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np

from studies.transfer.arc_agreement import read_lines
from studies.transfer.outcomes import OUT, counts, summarize

SEEDS = (20261117, 20261118, 20261119)


def repeated_changes(original, teacher, seed_rows):
    """Count distinct requirements by the number of training orders that changed their outcome."""
    histogram = {group: [0] * (len(seed_rows) + 1) for group in
                 ("gains", "losses", "gains_teacher_passed", "losses_teacher_passed")}
    for rows in zip(original, teacher, *seed_rows, strict=True):
        assert all(row["id"] == rows[0]["id"] for row in rows)
        for old, ref, *trained in zip(*(row["inst_level_strict_acc"] for row in rows), strict=True):
            changes = sum(value != old for value in trained)
            group = "losses" if old else "gains"
            histogram[group][changes] += 1
            if ref:
                histogram[group + "_teacher_passed"][changes] += 1
    return histogram


def clusters(original, trained, teacher):
    prompts, instructions = [], []
    teacher_pass, teacher_fail = [], []
    assert len(original) == len(trained) == len(teacher) == 541
    for a, b, t in zip(original, trained, teacher, strict=True):
        assert a["id"] == b["id"] == t["id"]
        prompts.append(counts(a["prompt_level_strict_acc"], b["prompt_level_strict_acc"]))
        checks = list(zip(a["inst_level_strict_acc"], b["inst_level_strict_acc"], t["inst_level_strict_acc"], strict=True))
        per_check = [counts(old, new) for old, new, _ in checks]
        instructions.append(np.sum(per_check, axis=0))
        for stratum, output in ((True, teacher_pass), (False, teacher_fail)):
            selected = [c for c, (_, _, ok) in zip(per_check, checks) if ok == stratum]
            output.append(sum(selected, np.zeros(4, dtype=int)))
    assert sum(row[0] for row in instructions) == 834
    return dict(strict_prompts=prompts, strict_instructions=instructions,
                teacher_passed_instructions=teacher_pass, teacher_failed_instructions=teacher_fail)


def main():
    original = read_lines("results/E0/ifeval.jsonl")
    teacher = read_lines("results/Teacher/ifeval.jsonl")
    data = [read_lines("results/E2/ifeval.jsonl")]
    for seed in SEEDS[1:]:
        path = OUT / "ifeval" / f"q3-0-16384-{seed}-kl-157.json"
        data.append(json.loads(path.read_text()))
    by_seed = {}
    clusters_by_seed = [clusters(original, rows, teacher) for rows in data]
    for seed, rows, by_task in zip(SEEDS, data, clusters_by_seed, strict=True):
        by_seed[str(seed)] = {task: summarize(values) for task, values in by_task.items()}
        by_seed[str(seed)]["capped"] = sum(r["truncated"] for r in rows)
    avg = {task: summarize(np.mean([c[task] for c in clusters_by_seed], axis=0))
           for task in clusters_by_seed[0]}
    natural = np.array([all(not r["truncated"] for r in responses)
                        for responses in zip(original,*data,strict=True)])
    instruction_counts = np.asarray([c["strict_instructions"] for c in clusters_by_seed])
    termination = {}
    for key,mask in (("all_finished",natural),("any_capped",~natural)):
        if not mask.any():
            continue
        selected = instruction_counts[:,mask,:]
        summary = summarize(selected.mean(axis=0))
        totals = selected.sum(axis=1)
        termination[key] = dict(**summary, original=int(totals[0,2]+totals[0,3]),
                                per_seed_correct=(totals[:,1]+totals[:,3]).astype(int).tolist(),
                                contribution_pp=100*(summary["gained"]-summary["lost"])/avg["strict_instructions"]["denominator"])
    assert np.isclose(sum(v["contribution_pp"] for v in termination.values()),avg["strict_instructions"]["delta_pp"])
    before = dict(strict_prompts=sum(r["prompt_level_strict_acc"] for r in original),
                  strict_instructions=sum(sum(r["inst_level_strict_acc"]) for r in original),
                  capped=sum(r["truncated"] for r in original))
    dest = OUT / "replications"
    dest.mkdir(exist_ok=True, parents=True)
    repeated = repeated_changes(original, teacher, data)
    for group, metric in (("gains", "gained"), ("losses", "lost")):
        assert sum(k * n for k, n in enumerate(repeated[group])) == sum(
            r["strict_instructions"][metric] for r in by_seed.values())
    result = dict(original=before, seeds=by_seed, seed_mean=avg, changes_by_number_of_seeds=repeated,
                  by_observed_termination=termination,
                  uncertainty="Paired bootstrap over 541 prompts. All constraints and all training seeds stay together.")
    lines = ["# Instruction following across three off-policy training seeds", "",
             "All conditions answered the same 541 IFEval prompts with a 16,384-token generation ceiling. "
             "A gain is an original failure that became a success. A loss is an original success that became a failure.", "",
             "| Condition | Strict prompts / 541 | Strict instructions / 834 | Instruction gains | Instruction losses | Responses at ceiling |",
             "|---|---:|---:|---:|---:|---:|",
             f"| Original student | {before['strict_prompts']} | {before['strict_instructions']} | — | — | {before['capped']} |"]
    for seed, cell in by_seed.items():
        p, i = cell["strict_prompts"], cell["strict_instructions"]
        lines.append(f"| {seed} | {p['retained']+p['gained']:.0f} | {i['retained']+i['gained']:.0f} "
                     f"| {i['gained']:.0f} | {i['lost']:.0f} | {cell['capped']} |")
    lines += ["", "| Outcome | Mean change (points) | 95% paired prompt interval |", "|---|---:|---:|"]
    for task, label in (("strict_prompts","All requirements in a prompt"), ("strict_instructions","Individual requirements"),
                        ("teacher_passed_instructions","Requirements that the teacher passed"),
                        ("teacher_failed_instructions","Requirements that the teacher failed")):
        r = avg[task]
        lo, hi = r["delta_ci95"]
        lines.append(f"| {label} | {r['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    lines += ["", "| Number of seeds with a change | Original passes lost | Original failures gained |",
              "|---:|---:|---:|"]
    for n, (loss, gain) in enumerate(zip(repeated["losses"], repeated["gains"], strict=True)):
        lines.append(f"| {n} | {loss} | {gain} |")
    lines += ["", f"Of the {repeated['losses'][-1]} requirements lost in all three seeds, "
              f"{repeated['losses_teacher_passed'][-1]} were passed by the teacher. Each entry counts a distinct "
              "requirement on the same prompt across training orders.", "",
              "The intervals resample whole prompts and condition on these three training orders of a fixed corpus. "
              "Teacher pass/fail refers to its measured answer to the same prompt. [Per-seed paired estimates](ifeval.json)"]
    lines += ["", "## Did the losses extend to responses that finished naturally?", "",
              "After observing the cap rates, we grouped each prompt by whether the original student and all "
              "three distilled runs finished naturally within the 16,384-token ceiling. Both rows use the same prompt "
              "membership for every seed. The last column divides each group's net change by all 834 requirements.", "",
              "| Group | Prompts | Requirements | Original passes | Passes by training order | Within-group change, points [95% interval] | Contribution to overall change, points |",
              "|---|---:|---:|---:|---|---:|---:|"]
    for key,label in (("all_finished","All four finished naturally"),("any_capped","At least one response hit the ceiling")):
        if key not in termination:
            continue
        cell = termination[key]
        lo,hi = cell["delta_ci95"]
        passes = ", ".join(map(str,cell["per_seed_correct"]))
        lines.append(f"| {label} | {cell['units']} | {cell['denominator']:.0f} | {cell['original']} | {passes} | "
                     f"{cell['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] | {cell['contribution_pp']:+.2f} |")
    lines += ["", "Termination is observed after training. This breakdown describes where losses occurred. "
              "A causal effect of hitting the ceiling would require a separate intervention."]
    (dest / "ifeval.json").write_text(json.dumps(result, indent=2) + "\n")
    (dest / "ifeval.md").write_text("\n".join(lines) + "\n")
    return result


def snapshot_bounds():
    """Bound final strict scores with no assumptions about ungenerated responses."""
    spec = {r["id"]:len(r["instruction_id_list"]) for r in read_lines("data/ifeval.jsonl")}
    original = read_lines("results/E0/ifeval.jsonl")
    assert len(spec)==541 and sum(spec.values())==834
    bounds = {}
    for seed in SEEDS:
        if seed==SEEDS[0]:
            rows=read_lines("results/E2/ifeval.jsonl")
        else:
            folder=Path("runs/transfer/ifeval")/f"q3-0-16384-{seed}-kl-157"
            rows=[r for f in sorted(folder.glob("*.json")) for r in json.loads(f.read_text())]
        ids=[r["id"] for r in rows]
        assert ids==list(spec)[:len(ids)]
        assert all(len(r["inst_level_strict_acc"])==spec[r["id"]] for r in rows)
        n=sum(spec[i] for i in ids)
        hits=sum(sum(r["inst_level_strict_acc"]) for r in rows)
        prompts=sum(r["prompt_level_strict_acc"] for r in rows)
        bounds[str(seed)]=dict(prompts_done=len(rows),strict_prompts=prompts,max_final_prompts=prompts+len(spec)-len(rows),
                               instructions_done=n,strict_instructions=hits,max_final_instructions=hits+sum(spec.values())-n)
    result=dict(as_of_utc=datetime.now(timezone.utc).isoformat(),seeds=bounds,
                original_instructions=sum(sum(r["inst_level_strict_acc"]) for r in original),
                original_prompts=sum(r["prompt_level_strict_acc"] for r in original),
                interpretation="Observed correct is a lower bound. The upper bound counts every unscored requirement or prompt as correct.")
    dest=OUT/"replications/ifeval_bounds.json"
    dest.write_text(json.dumps(result,indent=2)+"\n")


def paired_strict(before, after):
    prompts, requirements, deltas = [], [], []
    assert len(before) == len(after) == 541
    for a, b in zip(before, after, strict=True):
        assert a["id"] == b["id"]
        prompts.append(counts(a["prompt_level_strict_acc"], b["prompt_level_strict_acc"]))
        checks = list(zip(a["inst_level_strict_acc"], b["inst_level_strict_acc"], strict=True))
        requirements.append(sum((counts(old, new) for old, new in checks), np.zeros(4, dtype=int)))
        deltas.append(np.array([int(new)-int(old) for old,new in checks]))
    assert sum(row[0] for row in requirements) == 834
    return dict(strict_prompts=summarize(prompts), strict_instructions=summarize(requirements)), deltas


def ceiling_comparison(short, long):
    """Pair the two greedy generation ceilings on each instruction in its original prompt."""
    stats, deltas = paired_strict(long, short)
    generation = {str(limit):dict(tokens=sum(r["completion_tokens"] for r in rows),
                                  capped=sum(r["truncated"] for r in rows))
                  for limit,rows in ((2048,short),(16384,long))}
    unchanged_length = unchanged_checks = finished_early = 0
    for a, b in zip(short, long, strict=True):
        if not b["truncated"] and b["completion_tokens"] <= 2048:
            finished_early += 1
            unchanged_length += int(not a["truncated"] and a["completion_tokens"] == b["completion_tokens"])
            unchanged_checks += int(a["inst_level_strict_acc"] == b["inst_level_strict_acc"])
    return dict(**stats, generation=generation, finished_within_2048_at_long_ceiling=finished_early,
                also_finished_at_same_length=unchanged_length, same_strict_checks=unchanged_checks), deltas


def difference_of_changes(target, reference):
    rows = []
    for a,b in zip(target,reference,strict=True):
        assert a.shape == b.shape
        d = a-b
        rows.append((len(d),int(d.clip(0,None).sum()),int((-d).clip(0,None).sum()),0))
    summary = summarize(rows)
    return {k:summary[k] for k in ("delta_pp","delta_ci95")}


def ceiling_report(require_all=False):
    cells = {"E0": ("Original student", "E0")}
    for mix in (0,75):
        for cap in (1024,16384):
            name = f"q3-{mix}-{cap}-20261117-kl-157"
            cells[name] = (f"{mix}% coverage, {cap:,} training tokens", "E2" if (mix,cap)==(0,16384) else None)
    measured, effects = {}, {}
    by_limit = {2048:{}, 16384:{}}
    prompt_ids = None
    for name, (_, archive) in cells.items():
        short = OUT/"ifeval"/(name+"-decode2048.json")
        long = Path("results")/archive/"ifeval.jsonl" if archive else OUT/"ifeval"/(name+".json")
        if short.is_file():
            by_limit[2048][name] = json.loads(short.read_text())
        if long.is_file():
            by_limit[16384][name] = read_lines(long) if archive else json.loads(long.read_text())
        if name not in by_limit[2048] or name not in by_limit[16384]:
            continue
        short_rows, long_rows = (by_limit[limit][name] for limit in (2048,16384))
        identifiers = [r["id"] for r in short_rows]
        if prompt_ids is None:
            prompt_ids = identifiers
        assert identifiers == prompt_ids
        measured[name], effects[name] = ceiling_comparison(short_rows, long_rows)
    if require_all:
        assert measured.keys() == cells.keys()
    interactions = {}
    for mix in (0,75):
        short_name, long_name = (f"q3-{mix}-{cap}-20261117-kl-157" for cap in (1024,16384))
        if short_name not in effects or long_name not in effects:
            continue
        interactions[str(mix)] = difference_of_changes(effects[short_name],effects[long_name])
    lines = ["# Does the generation ceiling change strict instruction following?", "",
             "The design uses the same 541 IFEval prompts at 2,048 and 16,384 tokens. The four training cells "
             "use seed 20261117. The first table pairs completed evaluations at both generation ceilings. "
             "Gains and losses compare shorter generation with longer generation for the same checkpoint.", "",
             "| Model | Strict checks at 2,048 / 834 | At 16,384 / 834 | Gained | Lost | Short minus long, points [95% prompt interval] |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, cell in measured.items():
        v=cell["strict_instructions"]
        lo,hi=v["delta_ci95"]
        lines.append(f"| {cells[name][0]} | {v['retained']+v['gained']:.0f} | {v['retained']+v['lost']:.0f} "
                     f"| {v['gained']:.0f} | {v['lost']:.0f} | {v['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
    for mix,v in interactions.items():
        lo,hi=v["delta_ci95"]
        lines.extend(["",f"At {mix}% coverage, switching to the shorter generation ceiling changed the "
                      f"1,024-minus-16,384 training-cap effect by {v['delta_pp']:+.2f} points [{lo:+.2f}, {hi:+.2f}]."])
    training, coverage_by_cap = {}, {}
    lines += ["", "## Generated tokens and capped responses", "",
              "| Model | Tokens at 2,048 | Capped / 541 | Tokens at 16,384 | Capped / 541 |",
              "|---|---:|---:|---:|---:|"]
    for name,cell in measured.items():
        short,long = (cell["generation"][str(limit)] for limit in (2048,16384))
        lines.append(f"| {cells[name][0]} | {short['tokens']:,} | {short['capped']} | "
                     f"{long['tokens']:,} | {long['capped']} |")
    lines += ["", "## Training comparisons at a common generation ceiling", "",
              "| Training contrast (first minus second) | Generation ceiling | First / 834 | Second / 834 | Gained | Lost | Difference, points [95% prompt interval] |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for limit, data in by_limit.items():
        cap_effects = {}
        for mix, cap in ((0,1024),(75,1024),(75,16384)):
            target = f"q3-{mix}-{cap}-20261117-kl-157"
            contrasts = []
            if cap==1024:
                contrasts.append((f"1,024 vs. 16,384 at {mix}% coverage",f"q3-{mix}-16384-20261117-kl-157"))
            if mix==75:
                contrasts.append((f"75% vs. 0% at {cap:,} training tokens",f"q3-0-{cap}-20261117-kl-157"))
            for title, reference in contrasts:
                if target not in data or reference not in data:
                    continue
                stats,changes = paired_strict(data[reference],data[target])
                if reference == f"q3-{mix}-16384-20261117-kl-157" and cap == 1024:
                    cap_effects[mix] = changes
                training.setdefault(str(limit),{})[title] = stats
                v=stats["strict_instructions"]
                lo,hi=v["delta_ci95"]
                lines.append(f"| {title} | {limit:,} | {v['retained']+v['gained']:.0f} | {v['retained']+v['lost']:.0f} "
                             f"| {v['gained']:.0f} | {v['lost']:.0f} | {v['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}] |")
        if set(cap_effects) == {0,75}:
            short_ids = [[r["id"] for r in data[f"q3-{mix}-1024-20261117-kl-157"]] for mix in (0,75)]
            assert short_ids[0] == short_ids[1]
            coverage_by_cap[str(limit)] = difference_of_changes(cap_effects[75],cap_effects[0])
    for limit,v in coverage_by_cap.items():
        lo,hi = v["delta_ci95"]
        lines.extend(["",f"At the {int(limit):,}-token generation ceiling, subtracting the broad-only effect "
                      f"of clipping training at 1,024 from the corresponding effect at 75% coverage gave "
                      f"{v['delta_pp']:+.2f} points [{lo:+.2f}, {hi:+.2f}]."])
    lines += ["", "Intervals resample whole prompts 10,000 times. The paired results also record whether "
              "responses that ended naturally within 2,048 tokens at the long ceiling had the same completion "
              "length and strict checks at the short ceiling. [Paired results](ifeval_ceilings.json)"]
    result = dict(cells=measured, training_cap_by_decoding_ceiling=interactions, training_at_fixed_ceiling=training,
                  coverage_by_training_cap_at_fixed_ceiling=coverage_by_cap,
                  available={str(k):sorted(models) for k,models in by_limit.items()})
    if measured:
        out=OUT/"length"
        out.mkdir(exist_ok=True,parents=True)
        (out/"ifeval_ceilings.json").write_text(json.dumps(result,indent=2)+"\n")
        (out/"ifeval_ceilings.md").write_text("\n".join(lines)+"\n")
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--bounds",action="store_true")
    parser.add_argument("--ceilings",action="store_true")
    args=parser.parse_args()
    if args.bounds:
        snapshot_bounds()
    elif args.ceilings:
        ceiling_report()
    else:
        main()
