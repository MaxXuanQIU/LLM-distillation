"""Paired prompt-recovery evaluation of frozen Qwen students."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import fcntl
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from kd.common import config, digest_file, generate, load_model, provenance, seed_all, tokenizer, write_json
from studies.transfer.audit_inputs import digest
from studies.transfer.engine import OUT, RAW, SEEDS, encode, ident, path_for
from studies.transfer.tasks import FRAMES, NUMERIC_RESPONSE, bank
from studies.transfer.wording import BATCH, LIMIT, metrics, paired_effect

ORIGINAL = "q25-original"
ARMS = {label: [ident("q25", mix, 16384, seed, "kl") + "-157" for seed in SEEDS]
        for label, mix in (("broad", 0), ("mixed", 75))}
NATIVE = "answer_box"
PRIMARY = "delimited"
PROMPTS = {
    "number_only": FRAMES["dev"][0],
    NATIVE: FRAMES["confirm"][0],
    "reasoning": "Work through the problem step by step. Give your final numerical answer without a unit.",
    PRIMARY: "Explain how you solve the problem. End with a separate line of the form Final answer: <number>, with no unit.",
}
FINAL_LINE = re.compile(rf"Final answer:\s*(?:{NUMERIC_RESPONSE.pattern})", re.IGNORECASE)


@dataclass(frozen=True)
class Study:
    directory: str
    model: str
    original: str | None
    arms: dict
    labels: tuple
    singleton: bool = False

    @property
    def models(self):
        return [*([self.original] if self.original else []), *(name for arm in self.arms.values() for name in arm)]

    @property
    def prompts(self):
        return {p: PROMPTS[p] for p in (NATIVE, PRIMARY)} if self.singleton else PROMPTS

    @property
    def run(self):
        return RAW / self.directory

    @property
    def results(self):
        return OUT / self.directory


STUDIES = {
    "q25": Study("prompt_recovery", "Qwen2.5", ORIGINAL, ARMS, ("broad-only", "75% coverage")),
    "q3": Study("prompt_recovery_q3", "Qwen3", "E0",
                {arm: [ident("q3", 75, 16384, seed, target) + "-157" for seed in SEEDS]
                 for arm, target in (("sampled", "sft"), ("verified", "verified"))},
                ("sampled targets", "verified targets")),
    "matched": Study("prompt_recovery_matched", "Qwen3", "E0",
                     {arm: [ident("q3", mix, 16384, seed, "budget") + "-157" for seed in SEEDS]
                      for arm, mix in (("broad", 0), ("mixed", 75))},
                     ("broad-only matched KL", "75% matched KL")),
    "full": Study("prompt_recovery_full", "Qwen3", "E0",
                  {arm: [ident("q3", mix, 16384, seed, "kl") + "-157"
                         for seed in (*SEEDS, 20261120, 20261121)]
                   for arm, mix in (("broad", 0), ("mixed", 75))},
                  ("broad-only full KL", "75% full KL")),
    "singleton": Study("prompt_recovery_singleton", "Qwen2.5", None, ARMS,
                       ("broad-only", "75% coverage"), singleton=True),
}


def with_instruction(row, condition):
    if row["task"] != "science" or condition == NATIVE:
        return row
    stem, separator, trailing = row["prompt"].rpartition(" " + PROMPTS[NATIVE])
    assert separator and not trailing, row["id"]
    return {**row, "prompt": stem + " " + PROMPTS[condition]}


def score(row, output):
    scored = metrics(row, output)
    lines = [line.strip() for line in output["response"].splitlines() if line.strip()]
    final_line = bool(lines and FINAL_LINE.fullmatch(lines[-1]))
    return {**scored, "final_line": final_line, "preceding_text_and_final_line": final_line and len(lines) > 1}


def native_files(name):
    directory = RAW / "generated/confirm" / name
    return [directory / f"{offset:04d}.json" for offset in range(0, 384, BATCH)]


def weight_identity(name):
    location = Path(path_for(name))
    files = sorted(location.glob("*.safetensors"))
    assert files, name
    return [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in files]


def runtime_config():
    cfg = config()
    return {k: cfg[k] for k in ("seed", "max_generation_batch_tokens")}


def prompt_digest(rows):
    return digest([(r["id"], r["task"], r["prompt"], r["gold"]) for r in rows])


def evaluation_rows(study):
    full = bank("confirm", 384)
    if not study.singleton:
        return full
    science = [r for r in full if r["task"] == "science"]
    def rank(row):
        return hashlib.sha256(("q25-singleton-review:" + row["id"]).encode()).digest()
    keep = {r["id"] for offset in range(4) for r in sorted(science[offset::4], key=rank)[:8]}
    return [r for r in science if r["id"] in keep]


def prepare(study):
    rows = evaluation_rows(study)
    frozen = {
        "instructions": study.prompts,
        "models": {name: {"weights": weight_identity(name),
                          "native_sha256": [digest_file(p) for p in native_files(name)]} for name in study.models},
        "prompt_sha256": {c: prompt_digest([with_instruction(r, c) for r in rows]) for c in study.prompts},
        "evaluation": {"batch": 1 if study.singleton else BATCH, "max_new_tokens": LIMIT, "greedy": True, **runtime_config()},
        "primary": ("(verified minus sampled under delimited) minus (verified minus sampled under answer_box)"
                    if "verified" in study.arms else "(mixed minus broad under delimited) minus (mixed minus broad under answer_box)"),
        "scope": "exploratory use of an existing held-out bank; prompts and primary contrast fixed before new generations",
    }
    if study.singleton:
        frozen["question_ids"] = [r["id"] for r in rows]
        batched = STUDIES["q25"].results / "items.json"
        frozen["batched_item_scores_sha256"] = digest_file(batched)
    if study in (STUDIES["matched"], STUDIES["full"]):
        frozen["retention"] = ("For each prompt, use the original student's correctness under that prompt. "
            "Report differences in retained and acquired answers per 100 questions, mixed minus broad.")
    manifest = study.run / "inputs.json"
    if manifest.is_file():
        existing = json.loads(manifest.read_text())
        assert all(existing[k] == v for k, v in frozen.items()), "Prompt-recovery inputs changed"
    else:
        write_json(manifest, {**frozen, **provenance()})


def archived_rows(name, manifest):
    paths = native_files(name)
    assert [digest_file(p) for p in paths] == manifest["models"][name]["native_sha256"]
    return [row for p in paths for row in json.loads(p.read_text())]


def generate_and_score(study, name):
    folder = study.run / name
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        generate_checkpoint(study, name, folder)


def generate_checkpoint(study, name, folder):
    output = folder / "scores.json"
    if output.is_file():
        return
    manifest = json.loads((study.run / "inputs.json").read_text())
    assert weight_identity(name) == manifest["models"][name]["weights"]
    rows = evaluation_rows(study)
    native = [] if study.singleton else archived_rows(name, manifest)
    cfg = runtime_config()
    seed_all(cfg["seed"])
    location = path_for(name)
    tok = tokenizer(location)
    model = load_model(location, "cuda:0")
    item_scores = {r["id"]: {} for r in rows if r["task"] == "science"}
    if native:
        assert [r["id"] for r in rows] == [r["id"] for r in native]
        for r, x in zip(rows, native, strict=True):
            if r["task"] == "science":
                item_scores[r["id"]][NATIVE] = score(r, x)
        archived = json.loads((OUT / "science_content/confirm" / (name + ".json")).read_text())
        assert {key: v[NATIVE]["correct"] for key, v in item_scores.items()} == {
            key: val is True for key, val in archived["by_id"].items()}
        assert sum(v[NATIVE]["number_only"] for v in item_scores.values()) == archived["number_only"]
    companions = {}
    batch_size = manifest["evaluation"]["batch"]
    for condition in study.prompts:
        if condition == NATIVE and native:
            continue
        changed = [with_instruction(r, condition) for r in rows]
        assert prompt_digest(changed) == manifest["prompt_sha256"][condition]
        alt = encode(changed, tok)
        same = 0
        for offset in range(0, len(rows), batch_size):
            group = alt[offset:offset + batch_size]
            target = folder / condition / f"{offset:04d}.json"
            if not target.is_file():
                sequences = generate(model, tok, group, LIMIT, cfg, sample=False)
                write_json(target, [dict(id=r["id"], response=tok.decode(seq, skip_special_tokens=True),
                                         tokens=len(seq), capped=seq[-1] != tok.eos_token_id)
                                    for r, seq in zip(group, sequences, strict=True)])
            batch = json.loads(target.read_text())
            for j, (row, generated) in enumerate(zip(group, batch, strict=True)):
                assert row["id"] == generated["id"]
                if row["task"] == "science":
                    item_scores[row["id"]][condition] = score(row, generated)
                else:
                    old = native[offset+j]
                    assert row["id"] == old["id"]
                    same += all(old[field] == generated[field] for field in ("response", "tokens", "capped"))
            print(f"{name} {condition} {offset+len(group)}/{len(rows)}", flush=True)
        if native:
            companions[condition] = same
    assert len(item_scores) == (32 if study.singleton else 192)
    assert all(v.keys() == study.prompts.keys() for v in item_scores.values())
    write_json(output, {"items": item_scores, "unchanged_json_companions": companions})


def summarize(items, arms=ARMS, *, prompts=PROMPTS):
    """Pair controls within training order and resample questions across all orders."""
    first = next(iter(items.values()))
    ids = list(first)
    reference, treatment = arms
    metrics_for_table = ("correct", "number_only", "strict", "unresolved", "final_line",
                         "preceding_text_and_final_line", "capped", "tokens")
    assert ids and all(d.keys() == first.keys() for d in items.values())
    counts = {
        name: {p: {m: sum(checkpoint[i][p][m] for i in ids) for m in metrics_for_table} for p in prompts}
        for name, checkpoint in items.items()
    }
    def correctness(names, p):
        return np.array([[items[name][i][p]["correct"] for i in ids] for name in names], dtype=int)

    values = {p: {arm: correctness(names, p) for arm, names in arms.items()} for p in prompts}
    native_gap = values[NATIVE][treatment] - values[NATIVE][reference]
    native_lost = native_gap < 0
    deltas = {}
    for p in prompts:
        mixed, broad = (values[p][a] for a in (treatment, reference))
        gap = mixed - broad
        change = gap - native_gap
        deltas[p] = {
            "gap_pp": paired_effect(100 * gap.mean(0)),
            "gap_change_from_answer_box_pp": paired_effect(100 * change.mean(0)),
            "gap_by_order_pp": (100 * gap.mean(1)).tolist(),
            "gap_change_by_order_pp": (100 * change.mean(1)).tolist(),
            "native_broad_successes_missing_in_mixed": native_lost.sum(1).tolist(),
            "missing_mixed_responses_now_correct": (native_lost * mixed).sum(1).tolist(),
            "missing_mixed_responses_now_correct_broad_also_correct": (native_lost * mixed * broad).sum(1).tolist(),
        }
    return {"questions": len(ids), "primary_condition": PRIMARY, "reference_condition": NATIVE,
            "counts": counts, "effects": deltas}


def audit_saved_generations(items, study):
    """Check parsing and rerun the primary calculation on stable companion batches."""
    rows = bank("confirm", 384)
    gold = {r["id"]: r["gold"] for r in rows if r["task"] == "science"}
    stable = set(gold)
    direct_checks = direct_disagreements = 0
    treatment = list(study.arms.values())[1]
    for name in (name for arm in study.arms.values() for name in arm):
        eligible = set()
        for source in native_files(name):
            native = json.loads(source.read_text())
            alternative = json.loads((study.run / name / PRIMARY / source.name).read_text())
            assert [row["id"] for row in native] == [row["id"] for row in alternative]
            if all(all(a[k] == b[k] for k in ("response", "tokens", "capped"))
                   for a, b in zip(native, alternative, strict=True) if a["task"] == "format"):
                eligible.update(r["id"] for r in native if r["task"] == "science")
            if name not in treatment:
                continue
            for prompt in PROMPTS:
                if prompt == NATIVE:
                    batch = native
                elif prompt == PRIMARY:
                    batch = alternative
                else:
                    batch = json.loads((study.run / name / prompt / source.name).read_text())
                for row in batch:
                    key, answer = row["id"], row["response"].strip()
                    if key not in gold or not (NUMERIC_RESPONSE.fullmatch(answer) or FINAL_LINE.fullmatch(answer)):
                        continue
                    value = float(answer.rsplit(":", 1)[-1].strip().replace(",", ""))
                    direct = math.isclose(value, gold[key], abs_tol=1e-8)
                    direct_checks += 1
                    direct_disagreements += direct != items[name][key][prompt]["correct"]
        stable.intersection_update(eligible)
    subset = {"questions": len(stable)}
    if stable:
        selected = {n: {k: v for k, v in d.items() if k in stable} for n, d in items.items()}
        subset.update(summarize(selected, study.arms))
    return {"all_primary_companions_stable": subset,
            "mixed_direct_numeric_checks": direct_checks, "mixed_direct_disagreements": direct_disagreements}


def prompt_partitions(items, study):
    ids = list(items[study.original])
    result = {}
    for p in study.prompts:
        original = np.array([items[study.original][i][p]["correct"] for i in ids])
        broad, mixed = (np.array([[items[n][i][p]["correct"] for i in ids] for n in names],
                                 dtype=int) for names in study.arms.values())
        delta = mixed - broad
        result[p] = row = {"original_successes": int(original.sum())}
        for label, mask in (("retained", original), ("acquired", ~original)):
            differences = delta * mask
            row[label] = {"broad": int((broad * mask).sum()), "mixed": int((mixed * mask).sum()),
                          "by_order_pp": (100 * differences.mean(1)).tolist(),
                          **paired_effect(100 * differences.mean(0))}
        assert np.isclose(row["retained"]["difference"] + row["acquired"]["difference"], 100 * delta.mean())
    return result


def markdown(result, study):
    def interval(v):
        lo, hi = v["ci95"]
        return f"{v['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]"

    reference, treatment = study.labels
    orders = len(next(iter(study.arms.values())))
    lines = [f"# {study.model} student prompt recovery" + (" at batch size one" if study.singleton else ""), "",
             f"The same {result['questions']} problems were scored under each instruction across {orders} paired "
             f"training orders. Greedy decoding used a 16,384-new-token limit. The accuracy gap subtracts "
             f"{reference} from {treatment}. The primary contrast is the gap under the delimiter prompt minus "
             "the gap under the answer box. The bootstrap pairs questions across prompts and orders. "
             "The evaluation was planned after inspecting the existing native scores.", ""]
    if study.singleton:
        lines += ["Both prompts were regenerated one question at a time with no companions. "
                  "The fixed subset has eight questions per physics scenario. The batched comparison reuses "
                  "the same questions and checkpoints.", ""]
    else:
        lines += ["The answer-box outputs are the saved native generations. The unmodified student is reported "
                  "as a reference and does not enter the contrast.", ""]
    lines.extend(f'- `{label}` used “{value}”' for label, value in study.prompts.items())
    lines += ["", "| Instruction | Accuracy gap, points [95% interval] | Change from answer box, points [95% interval] | "
              "Native losses recovered, all orders |",
              "|---|---:|---:|---:|"]
    for prompt, effects in result["effects"].items():
        recovered = sum(effects["missing_mixed_responses_now_correct"])
        missed = sum(effects["native_broad_successes_missing_in_mixed"])
        lines.append(f"| {prompt} | {interval(effects['gap_pp'])} | "
                     f"{interval(effects['gap_change_from_answer_box_pp'])} | {recovered}/{missed} |")
    if "partitions" in result:
        lines += ["", "Using the original student's successes under each corresponding prompt, differences per 100 questions are", "",
                  "| Prompt | Original correct | Retained change | Acquired change |",
                  "|---|---:|---:|---:|"]
        for p, row in result["partitions"].items():
            lines.append(f"| {p} | {row['original_successes']} | {interval(row['retained'])} | {interval(row['acquired'])} |")
    total = result["questions"] * orders
    ref_counts, test_counts = ([sum(result["counts"][n][p]["correct"] for n in names) for p in (NATIVE, PRIMARY)]
                               for names in study.arms.values())
    lines += ["", f"The answer box and delimiter yielded {ref_counts[0]} and {ref_counts[1]} "
              f"correct values for {reference} and {test_counts[0]} and {test_counts[1]} for {treatment}, "
              f"out of {total} responses per condition and arm."]
    lines += ["", f"Recovery starts with seed–question pairs correct for {reference} and unsuccessful for "
              f"{treatment} under the answer box. It counts how many became correct for {treatment}. The gap "
              "comparison also accounts for changes in the reference arm.", "",
              f"| Checkpoint | Instruction | Correct /{result['questions']} | Bare numbers | Final-answer line | With preceding text | "
              "Unresolved | Capped | Mean tokens |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, by_prompt in result["counts"].items():
        for prompt, v in by_prompt.items():
            lines.append(f"| {name} | {prompt} | {v['correct']} | {v['number_only']} | {v['final_line']} | "
                         f"{v['preceding_text_and_final_line']} | {v['unresolved']} | {v['capped']} | "
                         f"{v['tokens']/result['questions']:.1f} |")
    lines += ["", "The literal final-answer line is only a format check. Preceding text does not establish that a response "
              "contains a valid derivation. All conditions use the same gold-independent final-value extractor."]
    if study.singleton:
        batched = result["batched_on_same_questions"]
        change = "gap_change_from_answer_box_pp"
        lines += ["", f"The gap change on these same questions was {interval(batched['effects'][PRIMARY][change])} "
                  f"points in batches and {interval(result['effects'][PRIMARY][change])} at batch size one. "
                  f"The single-question minus interleaved change was "
                  f"{interval(result['singleton_minus_batched_gap_change_pp'])} points.",
                  "", "[Per-item scores](items.json) · [Input fingerprints](inputs.json) · [All estimates](summary.json)", ""]
        return "\n".join(lines)
    unchanged = sum(sum(v.values()) for v in result["unchanged_json_companions"].values())
    companion_total = len(study.models) * (len(study.prompts)-1) * result["questions"]
    audit = result["post_hoc_checks"]
    subset = audit["all_primary_companions_stable"]
    lines += ["", f"Unchanged JSON companions matched exactly in {unchanged:,}/{companion_total:,} paired "
              "generations. This check covers decoded text, token counts and termination.", "",
              f"A post hoc direct check parsed {audit['mixed_direct_numeric_checks']:,} responses from the {treatment} arm "
              "as a bare number or a single final-answer line, with "
              f"{audit['mixed_direct_disagreements']} disagreements with the shared extractor."]
    if subset["questions"] == result["questions"]:
        lines += ["", "All physics questions passed the companion-agreement check for the delimiter comparison "
                  "in both arms and all training orders. Applying the check leaves the full question set."]
    elif subset["questions"]:
        eligible = subset["effects"][PRIMARY]["gap_change_from_answer_box_pp"]
        lines += ["", f"A post hoc sensitivity limited the primary comparison to {subset['questions']} questions "
                  "whose companion outputs matched exactly in all relevant batches. The gap change on this "
                  f"subset was {interval(eligible)} points."]
    lines += ["", "[Per-item scores](items.json) · [Input fingerprints](inputs.json) · [All estimates](summary.json)", ""]
    return "\n".join(lines)


def singleton_comparison(items, study, manifest):
    path = STUDIES["q25"].results / "items.json"
    assert digest_file(path) == manifest["batched_item_scores_sha256"]
    batched = json.loads(path.read_text())
    ids = list(next(iter(items.values())))
    aligned = {n: {i: batched[n][i] for i in ids} for n in study.models}

    def gap_change(scores):
        ref, test = study.arms.values()
        def diffs(names, i):
            return np.mean([int(scores[n][i][PRIMARY]["correct"])-int(scores[n][i][NATIVE]["correct"])
                            for n in names])
        return np.array([diffs(test, i)-diffs(ref, i) for i in ids])

    return {"batched_on_same_questions": summarize(aligned, study.arms, prompts=study.prompts),
            "singleton_minus_batched_gap_change_pp": paired_effect(100*(gap_change(items)-gap_change(aligned))),
            "correctness_matches": {n:{p:sum(items[n][i][p]["correct"]==aligned[n][i][p]["correct"] for i in ids)
                                      for p in study.prompts} for n in study.models}}


def report(study):
    payloads = {name: json.loads((study.run / name / "scores.json").read_text()) for name in study.models}
    items = {name: data["items"] for name, data in payloads.items()}
    manifest = json.loads((study.run / "inputs.json").read_text())
    summary = summarize(items, study.arms, prompts=study.prompts)
    if study.singleton:
        summary.update(singleton_comparison(items, study, manifest))
    else:
        summary["unchanged_json_companions"] = {name: data["unchanged_json_companions"] for name, data in payloads.items()}
        summary["post_hoc_checks"] = audit_saved_generations(items, study)
    if study in (STUDIES["matched"], STUDIES["full"]):
        summary["partitions"] = prompt_partitions(items, study)
    summary["jobs"] = json.loads((study.run / "jobs.json").read_text())
    summary.update(model=study.model, reference_models=list(study.arms.values())[0],
                   treatment_models=list(study.arms.values())[1], arm_labels=list(study.labels))
    summary.update(provenance())
    study.results.mkdir(parents=True, exist_ok=True)
    write_json(study.results / "items.json", items)
    write_json(study.results / "inputs.json", manifest)
    (study.results / "report.md").write_text(markdown(summary, study))
    write_json(study.results / "summary.json", summary)


def available_devices():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], text=True).splitlines()
    return {int(i): uuid for row in rows for i, uuid, memory, utilization in [row.strip().split(", ")]
            if 0 <= int(i) <= 3 and int(memory) < 200 and int(utilization) == 0}


def schedule(study_names):
    studies = {name: STUDIES[name] for name in study_names}
    with ExitStack() as locks:
        jobs = {}
        for spec, study in studies.items():
            study.run.mkdir(parents=True, exist_ok=True)
            lock = locks.enter_context((study.run / "scheduler.lock").open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare(study)
            state = study.run / "jobs.json"
            jobs[spec] = json.loads(state.read_text()) if state.is_file() else {}
            if spec in ("matched", "full"):
                # Reuse the original Qwen3 generations only when weights, prompts and decoding match.
                previous = STUDIES["q3"].run
                old, new = (json.loads((directory / "inputs.json").read_text()) for directory in (previous, study.run))
                for field in ("instructions", "prompt_sha256", "evaluation"):
                    assert new[field] == old[field], field
                assert old["models"]["E0"] == new["models"]["E0"]
                source = previous / "E0" / "scores.json"
                write_json(study.run / "E0" / "scores.json", json.loads(source.read_text()))
                jobs[spec]["E0"] = {"status": "complete", "reused": "prompt_recovery_q3",
                                    "sha256": digest_file(source)}
                write_json(state, jobs[spec])
            for name, rec in jobs[spec].items():
                scores = study.run / name / "scores.json"
                if rec["status"] == "running":
                    if scores.is_file():
                        rec.update(status="complete", exit_code=0, ended=scores.stat().st_mtime)
                    elif Path(f"/proc/{rec['pid']}").exists():
                        raise RuntimeError(f"Previous worker still active: {rec['pid']}")
            write_json(state, jobs[spec])
        waiting = [[(spec, n) for n in study.models if not (study.run / n / "scores.json").is_file()]
                   for spec, study in studies.items()]
        pending = [key for row in zip_longest(*waiting) for key in row if key is not None]
        active = {}
        failures = []
        attempts = defaultdict(int)
        reported = set()
        while True:
            for device, (key, proc, log) in list(active.items()):
                result = proc.poll()
                if result is None:
                    continue
                log.close()
                del active[device]
                spec, name = key
                jobs[spec][name].update(status="complete" if result == 0 else "failed", exit_code=result, ended=time.time())
                write_json(studies[spec].run / "jobs.json", jobs[spec])
                if result:
                    (pending if attempts[key] < 2 else failures).append(key)
            for device, uuid in available_devices().items():
                if device in active or not pending:
                    continue
                key = pending.pop(0)
                spec, name = key
                attempts[key] += 1
                env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": uuid,
                       "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"}
                folder = studies[spec].run
                log = (folder / f"{name}.log").open("a")
                command = [sys.executable, "-u", "-m", __spec__.name, "--study", spec, "--checkpoint", name]
                proc = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
                jobs[spec][name] = dict(status="running", gpu=device, pid=proc.pid, started=time.time(), attempt=attempts[key])
                write_json(folder / "jobs.json", jobs[spec])
                active[device] = (key, proc, log)
            for spec, study in studies.items():
                if spec not in reported and all(jobs[spec].get(n, {}).get("status")=="complete" for n in study.models):
                    report(study)
                    reported.add(spec)
            if not pending and not active:
                break
            time.sleep(5)
        if failures:
            raise RuntimeError(f"Prompt-recovery evaluations failed twice: {failures}")
        assert reported == studies.keys()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--study", choices=STUDIES, default="q25")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--checkpoint")
    modes.add_argument("--report", action="store_true")
    modes.add_argument("--review-followups", action="store_true")
    modes.add_argument("--coverage-followups", action="store_true")
    args = cli.parse_args()
    study = STUDIES[args.study]
    if args.checkpoint:
        if args.checkpoint not in study.models:
            cli.error("checkpoint is outside the selected study")
        generate_and_score(study, args.checkpoint)
    elif args.report:
        report(study)
    elif args.coverage_followups:
        schedule(("matched", "full"))
    elif args.review_followups:
        schedule(("q3", "singleton"))
    else:
        schedule((args.study,))
