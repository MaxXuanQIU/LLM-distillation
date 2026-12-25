"""Common teacher-answer likelihood measurements for the planned checkpoints."""
import json
import fcntl
import hashlib
import time
from pathlib import Path

from kd.common import prompt_ids, read_jsonl, write_json, provenance
from kd.train import validation
from studies.transfer.tasks import bank


def evaluate(model,tok,name,raw,cfg):
    """Reuse measurements on identical weights, tokenized answers and validation settings."""
    from studies.transfer.engine import OUT, SEEDS, ident, path_for

    path = Path(path_for(name))
    second=name.startswith("q25-")
    reference="q25-teacher" if second else "Teacher"
    lookup={r["id"]:r for r in bank("dev",128)}
    rows=[]
    changed_lengths=0
    folder=raw/"generated"/"dev"/reference
    for f in sorted(folder.glob("*.json")):
        for response in json.loads(f.read_text()):
            if response["id"] not in lookup:
                continue
            r=lookup[response["id"]]
            tokens=tok.encode(response["response"],add_special_tokens=False)
            if not response["capped"]:
                tokens.append(tok.eos_token_id)
            changed_lengths+=int(len(tokens)!=response["tokens"])
            rows.append(dict(id=r["id"],prompt_ids=prompt_ids(tok,r["prompt"]),completion_ids=tokens))
    assert len(rows)==len(lookup)==len({r["id"] for r in rows})
    sets = {"covered": rows}
    if not second:
        sets["broad"] = read_jsonl("data/validation.jsonl")
    digest = hashlib.sha256()
    for split, items in sets.items():
        digest.update(split.encode())
        for row in items:
            payload = (row["id"], row["prompt_ids"], row["completion_ids"])
            digest.update(json.dumps(payload, separators=(",", ":")).encode() + b"\n")
    weights = sorted(path.glob("*.safetensors"))
    assert weights, path
    inputs = dict(tokens_sha256=digest.hexdigest(), weights=[
        [p.name,p.stat().st_size,p.stat().st_mtime_ns] for p in weights],
        batch=cfg["micro_batch_size"], token_budget=cfg["max_training_batch_tokens"],
        loss_chunk=cfg["loss_chunk_size"], reference=reference)
    destination = OUT/"teacher_fit"/(name+".json")
    locks = raw/"locks"
    locks.mkdir(exist_ok=True, parents=True)
    with (locks/("teacher-fit-"+name+".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        def measure(items):
            return dict(ce_nats=validation(model,tok,items,cfg), examples=len(items),
                        tokens=sum(len(r["completion_ids"]) for r in items))

        cached = json.loads(destination.read_text()) if destination.is_file() else {}
        if cached.get("inputs") == inputs:
            result = cached["result"]
        else:
            started = time.monotonic()
            result = dict(retokenized_length_differences=changed_lengths, teacher=reference)
            result.update({split:measure(items) for split,items in sets.items()})
            write_json(destination, dict(name=name, inputs=inputs, result=result,
                                         seconds=time.monotonic()-started, **provenance()))
        fixed = {"E0","Teacher","q25-original","q25-teacher"}
        fixed.update(ident(pair,mix,16384,s,"kl")+"-157" for pair in ("q3","q25")
                     for mix in (0,75) for s in SEEDS)
        if name in fixed:
            subsets = {task:[row for row in rows if lookup[row["id"]]["task"] == task]
                       for task in ("science","format")}
            assert all(len(items) == 64 for items in subsets.values())
            assignment = {task:[row["id"] for row in items] for task,items in subsets.items()}
            task_inputs = dict(inputs, task_ids=assignment)
            path_by_task = destination.parent/"by_task"/destination.name
            by_task = json.loads(path_by_task.read_text()) if path_by_task.is_file() else {}
            if by_task.get("inputs") != task_inputs:
                started = time.monotonic()
                scores = {task:measure(items) for task,items in subsets.items()}
                assert sum(v["tokens"] for v in scores.values()) == result["covered"]["tokens"]
                by_task = dict(name=name, inputs=task_inputs, result=scores,
                               seconds=time.monotonic()-started, **provenance())
                write_json(path_by_task, by_task)
            result = dict(result, by_task=by_task["result"])
        model.eval()
    return result


if __name__ == "__main__":
    import argparse
    from kd.common import config, load_model, seed_all, tokenizer
    from studies.transfer.engine import RAW, path_for

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    args = parser.parse_args()
    cfg = config()
    seed_all(cfg["seed"])
    path = path_for(args.name)
    print(json.dumps(evaluate(load_model(path,"cuda:0"),tokenizer(path),args.name,RAW,cfg)))
