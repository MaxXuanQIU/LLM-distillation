"""Prepare, train, and score the follow-up conditions specified in reviewer_protocol.md."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from collections import Counter

import torch

from kd.common import (config, generate, load_model, prompt_ids, provenance, read_jsonl, seed_all,
                       tokenizer, write_json, write_jsonl, digest_file)
from kd.train import validation
from studies.transfer import engine as base
from studies.transfer.review_data import (SEEDS, EXTRA, FORMATS, VALUES, digest, inputs, mixture,
                                          gsm, extra_physics, schedule_counts)
from studies.transfer.tasks import bank
from studies.transfer.wording import metrics

RAW = base.RAW / "review"
OUT = base.OUT / "review"
LARGE = Path(base.PAIRS["q3"][0]).parent / "Qwen3-1.7B"
GSM = base.RAW / "gsm8k-test.jsonl"
LIMIT = 16384
SHARDS = 8


def norm(text):
    return " ".join(text.casefold().split())


def read(path):
    return json.loads(path.read_text())


def freeze(path, value):
    if path.is_file():
        assert read(path) == value, f"Inputs changed at {path}"
    else:
        write_json(path, value)


def independent_broad(tok):
    from datasets import Dataset, concatenate_datasets
    revisions = read(Path("dataset_revisions.json"))
    data = Path(".cache/huggingface/datasets")
    folder = data / "HuggingFaceH4___ultrachat_200k/default/0.0.0" / revisions["HuggingFaceH4/ultrachat_200k"]
    ds = concatenate_datasets([Dataset.from_file(str(p)) for p in sorted(folder.glob("*train_sft*.arrow"))])
    arc = Dataset.from_file(str(data / "allenai___ai2_arc/ARC-Challenge/0.0.0" /
                                revisions["allenai/ai2_arc"] / "ai2_arc-test.arrow"))
    excluded = {norm(row["prompt"]) for fn in ("train_prompts", "validation_prompts", "ifeval")
                for row in read_jsonl(f"data/{fn}.jsonl")}
    excluded.update(norm(q["question"]) for q in arc)
    excluded.update(norm(q["question"]) for q in read_jsonl(GSM))
    for i in (1, 2):
        indices = list(range(len(ds)))
        random.Random(20261220+i).shuffle(indices)
        selected = []
        for index in indices:
            text = ds[index]["messages"][0]["content"]
            key = norm(text)
            if not key or key in excluded:
                continue
            ids = prompt_ids(tok, text)
            if len(ids) > 512:
                continue
            selected.append(dict(id=digest(key), prompt=text, prompt_ids=ids, source_index=index))
            excluded.add(key)
            if len(selected) == 5000:
                break
        assert len(selected) == 5000
        yield f"draw{i}", selected


def bank_path(kind):
    return RAW / "prompts" / f"{kind}.jsonl"


def prepare():
    tok = base.compatible("q3")
    bigger = tokenizer(LARGE)
    assert bigger.get_vocab() == tok.get_vocab() and bigger.eos_token_id == tok.eos_token_id
    assert prompt_ids(tok,"Sample message.") == prompt_ids(bigger, "Sample message.")
    original_tasks = base.corpus("q3", "tasks", 3750)
    assert [r["id"] for r in original_tasks] == [r["id"] for r in inputs("initial")]
    original = base.corpus("q3", "broad", 5000)
    bank_ids = {r["id"] for r in original_tasks + original}
    assert len(bank_ids) == 8750
    assert not {norm(r["prompt"]) for r in original}.intersection(norm(r["question"]) for r in read_jsonl(GSM))
    specs = {}
    batches = [("extend", [])] + list(independent_broad(tok))
    for kind, extra in batches:
        rows = extra + base.encode(inputs(kind), tok)
        ids = {r["id"] for r in rows}
        assert len(ids) == len(rows) and not ids.intersection(bank_ids)
        bank_ids.update(ids)
        path = bank_path(kind)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            assert read_jsonl(path) == rows
        else:
            write_jsonl(path, rows)
        specs[kind] = {"count": len(rows), "sha256": digest_file(path)}
    evalsets = {key: digest(json.dumps(items, sort_keys=True)) for key,items in [
        ("heldout", bank("confirm",384)), ("extra",extra_physics()), ("gsm",gsm(GSM))]}
    freeze(OUT/"banks.json", {"prompts": specs, "eval_sha256":evalsets, "shards":SHARDS,
                              "larger_student": LARGE.name, "generation_limit": LIMIT})
    print("Verified training/evaluation partitions and vocabulary", flush=True)
    audit = {}
    for condition in ("neither","both","physics","json", *(f"{f}-{v}" for f in FORMATS for v in VALUES)):
        rows = mixture(original,original_tasks,condition,tok)
        summary = {"slots": dict(Counter(r.get("task","broad") for r in rows)),
                   "modified": sum(r.get("changed_value",False) for r in rows),
                   "unresolved": sum(r.get("missing_value",False) for r in rows),
                   "tokens": sum(schedule_counts(rows,SEEDS[0])),
                   "context_answer_tokens": sum(len(r["completion_ids"]) for r in rows)}
        print(condition,summary,flush=True)
        audit[condition] = summary
        for seed in SEEDS:
            counts = schedule_counts(rows,seed)
            if "-" not in condition:
                for mix in (0,75):
                    name = base.ident("q3",mix,LIMIT,seed,"budget")
                    history = read(base.OUT/"training"/(name+".json"))["history"]
                    assert counts == [step["tokens"] for step in history]
                if condition in ("neither","both"):
                    name = base.ident("q3",0 if condition=="neither" else 75,LIMIT,seed,"budget")
                    shuffled = list(rows)
                    random.Random(seed).shuffle(shuffled)
                    assert digest("\n".join(r["id"] for r in shuffled)) == read(
                        base.OUT/"training"/(name+".json"))["data_sha256"]
            else:
                assert summary["modified"] == 102 and summary["unresolved"] == 16
    for form in FORMATS:
        assert audit[form+"-sampled"]["tokens"] == audit[form+"-gold"]["tokens"]
    assert audit["context-gold"]["tokens"] == audit["short-gold"]["tokens"]
    freeze(OUT/"audit.json", audit)


def sample(kind, shard):
    spec = read(OUT/"banks.json")["prompts"][kind]
    path = bank_path(kind)
    assert digest_file(path) == spec["sha256"] and 0 <= shard < SHARDS
    rows = read_jsonl(path)
    assert len(rows) == spec["count"]
    cfg = config()
    tok = base.compatible("q3")
    seed_base = {"extend": 31000000, "draw1": 32000000, "draw2": 33000000}[kind]
    teacher = None
    folder = RAW/"banks"/kind
    for offset in range(16*shard, len(rows), 16*SHARDS):
        dest = folder/f"{offset:05d}.json"
        batch = rows[offset:offset+16]
        if not dest.exists():
            if teacher is None:
                teacher = load_model(base.PAIRS["q3"][1],"cuda:0")
            seed_all(seed_base + offset)
            sequences = generate(teacher,tok,batch,LIMIT,cfg,sample=True)
            write_json(dest, [dict(r,completion_ids=s,truncated=s[-1] != tok.eos_token_id)
                              for r,s in zip(batch,sequences,strict=True)])
        assert [r["id"] for r in read(dest)] == [r["id"] for r in batch]
        print(kind,shard,offset,len(rows),flush=True)
    write_json(OUT/"samples"/f"{kind}-{shard}.json",dict(spec=spec,seed_base=seed_base,**provenance()))


def generated(kind):
    rows = [r for p in sorted((RAW/"banks"/kind).glob("*.json")) for r in read(p)]
    assert [r["id"] for r in rows] == [r["id"] for r in read_jsonl(bank_path(kind))]
    assert all(0 < len(r["completion_ids"]) <= LIMIT for r in rows)
    return rows


def model_path(name):
    if name == "large-original":
        return LARGE
    if name == "E0" or name.startswith("q3-"):
        return Path(base.path_for(name))
    return RAW/"checkpoints"/(name+"-157")


def train(name):
    size, dataset, seed, condition = name.split("_")
    seed = int(seed)
    seed_all(seed)
    tok = base.compatible("q3")
    cfg = config()
    if dataset=="initial":
        broad, tasks = base.corpus("q3","broad",5000), base.corpus("q3","tasks",3750)
    else:
        assert dataset in ("draw1","draw2")
        data = generated(dataset)
        broad, tasks = data[:5000], data[5000:]
    additional = generated("extend") if condition in EXTRA else None
    rows = mixture(broad,tasks,condition,tok,additional)
    path = OUT/"training"/(name+".json")
    expected = schedule_counts(rows,seed)
    h = hashlib.sha256()
    for row in rows:
        h.update(json.dumps((row["id"],row["completion_ids"],row.get("slot"),row.get("quota")),
                            separators=(",",":")).encode())
    if dataset == "initial" and condition not in EXTRA and "-" not in condition:
        anchor = read(base.OUT/"training"/f"q3-0-16384-{seed}-budget.json")
        assert expected == [r["tokens"] for r in anchor["history"]]
    arm = "paired_sft" if "-" in condition else "kl" if condition in EXTRA else "budget"
    large = size=="large"
    freeze(OUT/"inputs"/(name+".json"), dict(seed=seed, size=size, corpus=dataset, arm=arm,
           data_sha256=h.hexdigest(), slots=dict(Counter(r.get("task","broad") for r in rows)),
           counts=expected, offload=large, config=cfg))
    if not path.exists():
        base.train_rows("q3",seed,LIMIT,arm,rows,tok,cfg,name,path,RAW/"checkpoints",
                        student_path=LARGE if large else None,offload=large,final_only=True)
    result = read(path)
    assert len(expected)==157 and [s["tokens"] for s in result["history"]]==expected
    assert list(model_path(name).glob("*.safetensors"))


def teacher_fit(model, tok):
    tasks = {r["id"]:r for r in bank("dev",128)}
    rows = []
    for file in sorted((base.RAW/"generated/dev/Teacher").glob("*.json")):
        for output in read(file):
            if output["id"] in tasks:
                row = tasks[output["id"]]
                ids = tok.encode(output["response"],add_special_tokens=False)
                if not output["capped"]:
                    ids.append(tok.eos_token_id)
                rows.append(dict(row, prompt_ids=prompt_ids(tok,row["prompt"]),completion_ids=ids))
    assert len(rows)==len({r["id"] for r in rows})==128
    assert sum(len(r["completion_ids"]) for r in rows)==18976
    results = {}
    for key in ("science","format","all"):
        part = [r for r in rows if key=="all" or r["task"]==key]
        results[key] = validation(model,tok,part,config())
    model.eval()
    return results


def evaluate(name, split):
    cfg = config()
    seed_all(cfg["seed"])
    path = model_path(name)
    rows = {"heldout":lambda: bank("confirm",384), "extra":extra_physics, "gsm":lambda:gsm(GSM)}[split]()
    spec = read(OUT/"banks.json")
    assert digest(json.dumps(rows,sort_keys=True)) == spec["eval_sha256"][split]
    folder = RAW/"generated"/split/name
    fingerprint = [[p.name,p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(path.glob("*.safetensors"))]
    assert fingerprint
    freeze(folder/"inputs.json",dict(weights=fingerprint, prompts=spec["eval_sha256"][split],
                                    batch=16, limit=LIMIT, greedy=True))
    tok = tokenizer(path)
    model = load_model(path,"cuda:0")
    scores = {}
    for offset in range(0,len(rows),16):
        batch = rows[offset:offset+16]
        dest = folder/f"{offset:04d}.json"
        if not dest.exists():
            seqs = generate(model,tok,base.encode(batch,tok),LIMIT,cfg,sample=False)
            write_json(dest,[dict(id=row["id"],response=tok.decode(s,skip_special_tokens=True),
                                  tokens=len(s), capped=s[-1]!=tok.eos_token_id)
                             for row,s in zip(batch,seqs,strict=True)])
        for row,output in zip(batch,read(dest),strict=True):
            assert output["id"]==row["id"]
            if row["task"]=="science":
                scores[row["id"]]=metrics(row,output)
        print(name,split,offset+len(batch),len(rows),flush=True)
    assert len(scores)==192
    fit = teacher_fit(model,tok) if split=="heldout" else None
    write_json(OUT/"scores"/split/(name+".json"),dict(items=scores,teacher_ce=fit,**provenance()))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("job", choices=("prepare","sample","train","evaluate"))
    args.add_argument("values", nargs="*")
    cli = args.parse_args()
    if cli.job == "prepare":
        prepare()
    elif cli.job == "sample":
        sample(cli.values[0],int(cli.values[1]))
    elif cli.job == "train":
        train(*cli.values)
    else:
        evaluate(*cli.values)
