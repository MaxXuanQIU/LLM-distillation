"""Swap only the final answer instruction on the same 256 Qwen2.5 teacher physics questions."""
import fcntl
import json
import math
import time
from pathlib import Path
from statistics import mean, median

import numpy as np

from kd.common import config, digest_file, generate, load_model, provenance, seed_all, tokenizer, write_json
from studies.transfer.audit_inputs import digest
from studies.transfer.engine import OUT, RAW, encode, path_for
from studies.transfer.science_content import final_value
from studies.transfer.tasks import FRAMES, NUMERIC_RESPONSE, bank, checks

MODEL = "q25-teacher"
SIZES = {"dev":128, "confirm":384}
FRAMES_BY_SPLIT = {split:FRAMES[split][0] for split in SIZES}
OTHER = {"dev":"confirm", "confirm":"dev"}
BATCH = 16
LIMIT = 16384


def alternate(row, split):
    if row["task"] != "science":
        return row
    suffix = " " + FRAMES_BY_SPLIT[split]
    assert row["prompt"].endswith(suffix)
    return {**row, "prompt":row["prompt"][:-len(suffix)]+" "+FRAMES_BY_SPLIT[OTHER[split]]}


def metrics(row, output):
    value = final_value(output["response"])
    correct = value is not None and math.isfinite(value) and math.isclose(value,row["gold"],abs_tol=1e-8)
    return dict(correct=correct, number_only=bool(NUMERIC_RESPONSE.fullmatch(output["response"].strip())),
                strict=all(checks(row,output["response"])), unresolved=value is None,
                tokens=output["tokens"], capped=output["capped"])


def paired_effect(delta):
    delta = np.asarray(delta,dtype=float)
    rng = np.random.default_rng(20261207)
    means = [delta[rng.integers(len(delta),size=(100,len(delta)))].mean(axis=1) for _ in range(100)]
    interval = np.percentile(np.concatenate(means),[2.5,97.5]).tolist()
    return dict(difference=float(delta.mean()),ci95=interval)


def summarize(rows):
    totals = {}
    for label in ("dev","confirm"):
        values = [r[label] for r in rows]
        totals[label] = {k:sum(v[k] for v in values) for k in ("correct","number_only","strict","unresolved","capped","tokens")}
        totals[label].update(mean_tokens=mean(v["tokens"] for v in values),median_tokens=median(v["tokens"] for v in values))
    effects = {}
    for key in ("correct","tokens","number_only","strict"):
        scale = 1 if key=="tokens" else 100
        effects[key] = paired_effect([scale*(r["confirm"][key]-r["dev"][key]) for r in rows])
    return dict(n=len(rows),conditions=totals,answer_box_minus_no_explanation=effects,
                gained=sum(r["confirm"]["correct"] and not r["dev"]["correct"] for r in rows),
                lost=sum(r["dev"]["correct"] and not r["confirm"]["correct"] for r in rows))


def write_table(output, summary):
    lines = ["# How does the final answer instruction change the Qwen2.5 teacher's physics answers?", "",
             "The same problems received both instructions. The comparison was specified after seeing the native scores. "
             "A difference subtracts the no-explanation condition from the answer-box condition. "
             "Intervals resample whole problems within each bank.", "",
             f'The no-explanation condition used “{FRAMES_BY_SPLIT["dev"]}”',
             f'The answer-box condition used “{FRAMES_BY_SPLIT["confirm"]}”', "",
             "| Problem bank | Instruction | Correct final values | Bare numbers | Strict passes | Unresolved | Mean tokens | Median tokens | Capped |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for split, cell in summary.items():
        for condition,label in (("dev","No explanation"),("confirm","Answer box")):
            v = cell["conditions"][condition]
            lines.append(f"| {split} ({cell['n']}) | {label} | {v['correct']} | {v['number_only']} | "
                         f"{v['strict']} | {v['unresolved']} | {v['mean_tokens']:.1f} | {v['median_tokens']:g} | {v['capped']} |")
    lines.extend(["","| Problem bank | Gained / lost correct values | Accuracy difference (points) | Mean token difference | Bare-number difference (points) | Unchanged JSON companions |",
                  "|---|---:|---:|---:|---:|---:|"])
    for split,cell in summary.items():
        values = []
        for key in ("correct","tokens","number_only"):
            v = cell["answer_box_minus_no_explanation"][key]
            lo,hi = v["ci95"]
            values.append(f"{v['difference']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {split} | {cell['gained']} / {cell['lost']} | " + " | ".join(values)
                     + f" | {cell['unchanged_companions']} / {cell['companions']} |")
    lines.extend(["","Each JSON companion retained its original prompt and place in the batch. The agreement count "
                  "requires identical decoded text, token count, and termination status. This paired contrast tests the "
                  "whole final instruction in this teacher and these four physics scenarios.",
                  "", "[Item scores](items.json) · [Input fingerprints](inputs.json) · [All paired estimates](summary.json)"])
    (output/"results.md").write_text("\n".join(lines)+"\n")


def experiment():
    output = OUT/"wording"
    raw = RAW/"wording"/MODEL
    raw.mkdir(parents=True,exist_ok=True)
    with (raw/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (output/"summary.json").is_file():
            return
        assert (OUT/"selection.json").is_file()
        banks = {s:bank(s,n) for s,n in SIZES.items()}
        original = RAW/"generated"
        cfg = config()
        model_path = Path(path_for(MODEL))
        manifest = dict(model=str(model_path),weights=[[p.name,p.stat().st_size,p.stat().st_mtime_ns]
                          for p in sorted(model_path.glob("*.safetensors"))],
                        batch=BATCH,token_limit=LIMIT,sampling=False,config=cfg,instructions=FRAMES_BY_SPLIT,
                        native_digests={s:[digest_file(original/s/MODEL/f"{i:04}.json") for i in range(0,n,BATCH)]
                                        for s,n in SIZES.items()},
                        prompt_pairs={s:digest([(r["id"],r["prompt"],alternate(r,s)["prompt"],r["gold"]) for r in rows])
                                      for s,rows in banks.items()})
        assert manifest["weights"]
        manifest_path = raw/"inputs.json"
        if manifest_path.is_file():
            assert json.loads(manifest_path.read_text())==manifest, "Wording test inputs changed during resumption"
        else:
            write_json(manifest_path,manifest)
        started = time.monotonic()
        seed_all(cfg["seed"])
        tok = tokenizer(model_path)
        model = load_model(model_path,"cuda:0")
        items, summary = {}, {}
        for split,rows in banks.items():
            paired = []
            companions = []
            for i in range(0,len(rows),BATCH):
                group = rows[i:i+BATCH]
                native = json.loads((original/split/MODEL/f"{i:04}.json").read_text())
                file = raw/split/f"{i:04}.json"
                if not file.is_file():
                    inputs = encode([alternate(r,split) for r in group],tok)
                    sequences = generate(model,tok,inputs,LIMIT,cfg,sample=False)
                    write_json(file,[dict(id=r["id"],response=tok.decode(seq,skip_special_tokens=True),
                                          tokens=len(seq),capped=seq[-1]!=tok.eos_token_id)
                                     for r,seq in zip(group,sequences,strict=True)])
                switched = json.loads(file.read_text())
                for r,a,b in zip(group,native,switched,strict=True):
                    assert r["id"]==a["id"]==b["id"]
                    if r["task"]=="science":
                        paired.append(dict(id=r["id"],gold=r["gold"],
                                           **{split:metrics(r,a),OTHER[split]:metrics(r,b)}))
                    else:
                        companions.append(all(a[k]==b[k] for k in ("response","tokens","capped")))
                print(f"{split} {i+len(group)}/{len(rows)}",flush=True)
            assert len(paired)==len(companions)==len(rows)//2
            baseline = json.loads((OUT/"science_content"/split/(MODEL+".json")).read_text())
            assert sum(r[split]["correct"] for r in paired) == baseline["correct"]
            assert sum(r[split]["number_only"] for r in paired) == baseline["number_only"]
            items[split] = paired
            summary[split] = dict(**summarize(paired),unchanged_companions=sum(companions),companions=len(companions))
        write_json(output/"items.json",items)
        write_json(output/"inputs.json",manifest)
        write_table(output,summary)
        write_json(output/"summary.json",dict(model=MODEL,scope="exploratory after seeing native split scores",
                   splits=summary,current_invocation_seconds=time.monotonic()-started,**provenance()))


if __name__=="__main__":
    experiment()
