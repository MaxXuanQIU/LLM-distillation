"""Evaluate the replications on the original ARC sample and publish comparable metrics."""
import json
import random
import time
from pathlib import Path

import torch

from kd.common import load_model, provenance, read_jsonl, tokenizer, write_json
from kd.evaluate import evaluate_arc
from studies.transfer.engine import OUT, RAW, SEEDS, ident, path_for


def read(path):
    return json.loads(Path(path).read_text())


def main():
    source = read_jsonl("data/arc.jsonl")
    original = read_jsonl("results/E0/arc.jsonl")
    validation = read("results/E0/validation.json")
    assert [r["id"] for r in source] == [r["id"] for r in original]
    rows = []
    changes = [0] * len(original)
    for seed in SEEDS:
        name = ident("q3", 0, 16384, seed, "kl") + "-157"
        if seed == SEEDS[0]:
            summary = read("results/training/E2.json")["summary"]
            answers = read_jsonl("results/E2/arc.jsonl")
        else:
            summary = read(RAW / f"broad-{seed}/runs/E2/summary.json")
            dest = OUT / "replications" / f"arc-{seed}.json"
            if not dest.is_file():
                start = time.monotonic()
                torch.cuda.set_per_process_memory_fraction(0.16)
                path = path_for(name)
                model = load_model(path, "cuda:0")
                answers = evaluate_arc(model, tokenizer(path), source)
                del model
                torch.cuda.empty_cache()
                write_json(dest, {"answers": answers, "seconds": time.monotonic() - start, **provenance()})
            else:
                answers = read(dest)["answers"]
        assert [r["id"] for r in answers] == [r["id"] for r in original]
        gains = sum(a["correct"] and not b["correct"] for a, b in zip(answers, original))
        losses = sum(b["correct"] and not a["correct"] for a, b in zip(answers, original))
        for i, (a, b) in enumerate(zip(answers, original)):
            changes[i] += int(a["correct"]) - int(b["correct"])
        rows.append(dict(seed=seed, teacher_answer_ce=summary["validation_cross_entropy"],
                         arc_correct=sum(r["correct"] for r in answers), arc_gained=gains, arc_lost=losses,
                         training_gpu_hours=summary["allocated_gpu_hours"],
                         optimizer_steps=summary["optimizer_steps"], training_tokens=summary["completion_tokens"]))
    base = sum(r["correct"] for r in original)
    rng = random.Random(20261207)
    scale = 100 / (len(original) * len(SEEDS))
    boots = sorted(scale * sum(rng.choices(changes, k=len(original))) for _ in range(10000))
    paired = dict(mean_delta_pp=scale * sum(changes), item_ci95=[boots[249], boots[9749]],
                  lost_each_seed=changes.count(-len(SEEDS)), gained_each_seed=changes.count(len(SEEDS)))
    write_json(OUT / "replications" / "summary.json",
               dict(original_ce=validation["validation_cross_entropy"], original_arc_correct=base,
                    arc_n=len(original), seeds=rows, paired=paired))
    lines = ["# Long-answer off-policy replication", "",
             "All three runs used the same 5,000 training prompts and 4,728,146 teacher-answer tokens. "
             "The training order varied by seed. Cross-entropy uses the same 200 held-out teacher answers. "
             "ARC uses the original 400 questions, option order, and next-letter scorer.", "",
             "| Condition | Teacher-answer cross-entropy | ARC correct / 400 | ARC gained | ARC lost | GPU-hours for training |",
             "|---|---:|---:|---:|---:|---:|",
             f"| Original student | {validation['validation_cross_entropy']:.5f} | {base} | — | — | — |"]
    for r in rows:
        lines.append(f"| {r['seed']} | {r['teacher_answer_ce']:.5f} | {r['arc_correct']} | {r['arc_gained']} "
                     f"| {r['arc_lost']} | {r['training_gpu_hours']:.2f} |")
    lines.extend(["", f"The mean ARC change was {paired['mean_delta_pp']:+.2f} percentage points "
                  f"(95% paired question bootstrap interval {boots[249]:+.2f} to {boots[9749]:+.2f}, "
                  "conditional on these three checkpoints). All seeds lost the same "
                  f"{paired['lost_each_seed']} original successes and gained the same {paired['gained_each_seed']} "
                  "original failures. Other changes differed by seed.", "",
                  "These runs measure sensitivity to training order on fixed data. "
                  "The fresh ARC split and the full-length IFEval replications are scored separately."])
    (OUT / "replications" / "summary.md").write_text("\n".join(lines) + "\n")
    from studies.transfer.arc_agreement import main as score_agreement
    score_agreement()


if __name__ == "__main__":
    main()
