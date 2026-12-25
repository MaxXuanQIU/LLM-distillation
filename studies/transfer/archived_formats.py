"""Repeat the archived answer-format diagnostic across three fixed training orders."""
import json
from pathlib import Path

import numpy as np

from studies.transfer.arc_agreement import read_lines, transition_by_teacher
from studies.transfer.decision_formats import paired_formats

OUT = Path("results/transfer")
NAMES = ["E2", "q3-0-16384-20261118-kl-157", "q3-0-16384-20261119-kl-157"]


def main():
    rows, held = {}, {}
    for n in ["Teacher", "E0", *NAMES]:
        data = json.loads((OUT/"diagnostics"/(n+".json")).read_text())
        rows[n] = {r["id"]: r for r in data["arc"]}
        assert len(rows[n]) == 400
        held[n] = {r["id"]: r for r in data["heldout"]}
        assert len(held[n]) == 200
        if n in ("E0","E2"):
            letters = read_lines(Path("results")/n/"arc.jsonl")
            assert rows[n].keys() == {r["id"] for r in letters}
            for r in letters:
                rows[n][r["id"]]["letter_correct"] = r["correct"]
    answer_formats = paired_formats(rows["Teacher"], rows, NAMES)
    ids = sorted(held["E0"])
    tokens = np.array([held["E0"][i]["tokens"] for i in ids])
    for data in held.values():
        assert data.keys() == held["E0"].keys()
        assert np.array_equal(tokens, [data[i]["tokens"] for i in ids])
    summed_kl = {n:np.array([r[i]["sum_kl"] for i in ids]) for n,r in held.items()}
    kl = {n:float(v.sum()/tokens.sum()) for n,v in summed_kl.items()}
    delta = np.mean([summed_kl[n]-summed_kl["E0"] for n in NAMES],axis=0)
    rng = np.random.default_rng(20261207)
    sampled = rng.integers(len(ids),size=(10000,len(ids)))
    draws = delta[sampled].sum(1)/tokens[sampled].sum(1)
    heldout = dict(n_responses=len(ids), n_tokens=int(tokens.sum()), token_kl=kl,
                   mean_change=float(delta.sum()/tokens.sum()), prompt_ci95=np.percentile(draws,[2.5,97.5]).tolist())
    original, teacher = (read_lines(Path("results")/n/"arc.jsonl") for n in ("E0","Teacher"))
    by_teacher = {}
    for seed in (20261117,20261118,20261119):
        if seed == 20261117:
            trained = read_lines("results/E2/arc.jsonl")
        else:
            trained = json.loads((OUT/"replications"/f"arc-{seed}.json").read_text())["answers"]
        by_teacher[str(seed)] = transition_by_teacher(original,trained,teacher)
    folder = OUT/"replications"
    (folder/"decision_formats.json").write_text(json.dumps(dict(archive=answer_formats,heldout=heldout,transitions_by_teacher=by_teacher),indent=2)+"\n")
    lines = ["# Teacher fit and answer format across three training seeds", "",
             "All checkpoints share the same 400 original ARC questions and 200 held-out teacher answers. "
             "The questions prompted the decision-format hypothesis. The 384-question confirmation uses a disjoint sample.", "",
             "| Training seed | Teacher-prefix KL per token | ARC decision KL | Letter mass | Letter correct / 400 | Option text correct / 400 |",
             "|---|---:|---:|---:|---:|---:|"]
    for label,n in zip(("Original student","20261117","20261118","20261119"),["E0",*NAMES],strict=True):
        m = answer_formats["means"][n]
        lines.append(f"| {label} | {kl[n]:.4f} | {m['decision_kl']:.4f} | {m['letter_mass_pp']:.2f}% | "
                     f"{round(m['letter_accuracy_pp']*4)} | {round(m['text_accuracy_pp']*4)} |")
    lines += ["", "| Distilled minus original | Mean change | 95% paired interval |", "|---|---:|---:|"]
    lo,hi=heldout["prompt_ci95"]
    lines.append(f"| Held-out teacher-prefix KL (nats/token) | {heldout['mean_change']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    for k,label in (("decision_kl","Full-vocabulary ARC decision KL (nats)"),("mass_kl","Letter versus other KL (nats)"),
                    ("weighted_letter_kl","Within-letter contribution (nats)"),("weighted_other_kl","Within-other contribution (nats)"),
                    ("letter_accuracy_pp","Letter accuracy (points)"),("text_accuracy_pp","Option-text accuracy (points)"),
                    ("letter_minus_text_pp","Letter effect minus option-text effect (points)")):
        v=answer_formats["off_policy_minus_original"][k]
        lo,hi=v["paired_item_ci95"]
        lines.append(f"| {label} | {v['mean']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    lines += ["", "Intervals resample whole responses for token KL and whole questions for ARC, keeping training seeds paired. "
              "The two ARC procedures differ in both prompting and scoring. [Per-seed estimates](decision_formats.json)"]
    totals = [sum(group["losses"] for group in r["strata"].values()) for r in by_teacher.values()]
    shared = [r["strata"]["teacher_correct"]["losses"] for r in by_teacher.values()]
    copied = sum(r["losses_matching_wrong_teacher_choice"] for r in by_teacher.values())
    lines += ["", f"Of {sum(totals)} losses of originally correct letters across the three seeds, "
              f"{sum(shared)} occurred on questions the teacher answered correctly and {copied} "
              "matched the teacher's wrong letter. Repeated observations of a question across seeds are counted separately. "
              "The original student and teacher were both correct on 179 questions, and only the student was correct on nine."]
    from studies.transfer.plot import draw_archive
    fresh_path = OUT/"decision_formats/summary.json"
    fresh = json.loads(fresh_path.read_text()) if fresh_path.is_file() else None
    draw_archive(answer_formats,heldout,folder/"decision_formats.pdf",fresh)
    if fresh:
        lines += ["","## Independent 384-question ARC comparison","",
                  "The original student and the same three fixed broad-prompt checkpoints were scored after "
                  "development selection. Every row uses the same 384 fresh questions.","",
                  "| Checkpoint | Letter correct | Option text correct | Decision KL (nats) |",
                  "|---|---:|---:|---:|"]
        for n,v in fresh["means"].items():
            label = "Original student" if n=="E0" else n.split("-")[3]
            lines.append(f"| {label} | {round(v['letter_accuracy_pp']*384/100)} | "
                         f"{round(v['text_accuracy_pp']*384/100)} | {v['decision_kl']:.4f} |")
        lines += ["","| Change from original | Mean change | 95% paired question interval |",
                  "|---|---:|---:|"]
        for key,label in (("letter_accuracy_pp","Letter accuracy (points)"),("text_accuracy_pp","Option-text accuracy (points)"),
                          ("letter_minus_text_pp","Letter minus option-text effect (points)"),
                          ("decision_kl","Full-vocabulary decision KL (nats)"),("letter_kl","Letter-conditional KL (nats)"),
                          ("letter_mass_pp","Valid-letter mass (points)")):
            v = fresh["off_policy_minus_original"][key]
            lo,hi = v["paired_item_ci95"]
            lines.append(f"| {label} | {v['mean']:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
        lines += ["","[Fresh paired estimates](../decision_formats/summary.json) · "
                  "[Figure with both splits](decision_formats.pdf)"]
    (folder/"decision_formats.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
