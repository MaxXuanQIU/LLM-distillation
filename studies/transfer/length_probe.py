"""Paired first-seed length measurements on the unchanged archival benchmark."""
import json
import math
import time
from pathlib import Path

import torch

from kd.common import config,load_model,read_jsonl,tokenizer,write_json
from kd.evaluate import evaluate_arc
from kd.train import validation
from studies.transfer.engine import OUT,SEEDS,ident,path_for


def measure(name):
    path=path_for(name)
    tok=tokenizer(path)
    model=load_model(path,"cuda:0",train=True)
    ce=validation(model,tok,read_jsonl("data/validation.jsonl"),config())
    del model
    torch.cuda.empty_cache()
    model=load_model(path,"cuda:0")
    answers=evaluate_arc(model,tok,read_jsonl("data/arc.jsonl"))
    del model
    torch.cuda.empty_cache()
    return ce,answers


def main():
    seed=SEEDS[0]
    prefix=OUT/"length"
    dest=prefix/"first_seed.json"
    if dest.exists():return
    torch.cuda.set_per_process_memory_fraction(.30)
    long=ident("q3",0,16384,seed,"kl")+"-157"
    short=ident("q3",0,1024,seed,"kl")
    long_ce,long_arc=measure(long)
    archived=read_jsonl("results/E2/arc.jsonl")
    assert [(r["id"],r["prediction"]) for r in long_arc]==[(r["id"],r["prediction"]) for r in archived]
    long_training=json.loads(Path("results/training/E2.json").read_text())["summary"]
    assert math.isclose(long_ce,long_training["validation_cross_entropy"],abs_tol=1e-4)
    progress=OUT/"training"/(short+".json")
    while not progress.exists():time.sleep(15)
    short_ce,short_arc=measure(short+"-157")
    hist=json.loads(progress.read_text())["history"]
    assert [r["id"] for r in long_arc]==[r["id"] for r in short_arc]
    tokens=sum(r["tokens"] for r in hist)
    assert tokens==json.loads((OUT/"input_audit.json").read_text())["archived_teacher_training"]["1024"]["tokens"]
    gains=sum(a["correct"] and not b["correct"] for a,b in zip(short_arc,long_arc))
    losses=sum(b["correct"] and not a["correct"] for a,b in zip(short_arc,long_arc))
    a=sum(r["correct"] for r in short_arc);b=sum(r["correct"] for r in long_arc)
    write_json(dest,dict(seed=seed,training_steps=len(hist),short_cap=1024,long_cap=16384,short_tokens=tokens,
                         long_tokens=long_training["completion_tokens"],short_ce=short_ce,long_ce=long_ce,
                         short_arc=a,long_arc=b,short_gained=gains,short_lost=losses,n=len(archived),answers=short_arc))
    lines=["# Training answer length on the archived benchmark","",
           "Both Qwen3 off-policy runs use the same training order, prompt IDs, original teacher answers, "
           "learning-rate schedule and optimizer update count. The shorter arm clips the saved answers without adding EOS.","",
           "| Training cap | Supervised tokens | Held-out teacher-answer cross-entropy | ARC correct / 400 |",
           "|---|---:|---:|---:|",
           f"| 1,024 | {tokens:,} | {short_ce:.5f} | {a} |",
           f"| 16,384 | {long_training['completion_tokens']:,} | {long_ce:.5f} | {b} |","",
           f"Relative to the long-answer checkpoint, the short-answer checkpoint gained {gains} previously failed questions "
           f"and lost {losses} previously passed questions. The full-run archived ARC predictions were independently reproduced "
           "before this comparison. This exploratory result uses one training seed. ARC scores the next answer letter, "
           "so the training cap has no direct effect on its decoding budget."]
    (prefix/"first_seed.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
