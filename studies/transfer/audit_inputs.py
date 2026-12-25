"""Hash frozen prompt banks, sample identifiers and matched token budgets."""
import hashlib
import json
from pathlib import Path
from studies.transfer.tasks import bank,checks,control,general


def rows(path):
    with Path(path).open() as stream:return [json.loads(x) for x in stream]


def digest(items):
    return hashlib.sha256(json.dumps(items,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def main():
    broad=rows("data/train.jsonl")
    benchmark=rows("data/ifeval.jsonl")
    arc=rows("data/arc.jsonl")
    validation=rows("data/validation.jsonl")
    norm=lambda t:" ".join(t.lower().split())
    used={norm(r["prompt"]) for r in broad+benchmark+validation}|{norm(r["question"]) for r in arc}
    seen=set();summary={}
    for split,n in (("train",3750),("dev",128),("confirm",384)):
        parts={"covered":bank(split,n),"rule":control(split,1024 if split=="train" else 32)}
        if split!="train":parts["checklist"]=general(split,64 if split=="dev" else 128)
        for name,items in parts.items():
            texts={norm(r["prompt"]) for r in items}
            assert len(texts)==len(items) and not texts & used and not texts & seen
            seen.update(texts)
            if name=="covered":
                assert all(all(checks(r,json.dumps(r["gold"]))) for r in items)
            summary[f"{split}/{name}"]={"n":len(items),"sha256":digest(items)}
    lengths=[len(r["completion_ids"]) for r in broad]
    budget={}
    for limit in (256,1024,16384):
        budget[limit]=dict(tokens=sum(min(n,limit) for n in lengths),answers_clipped=sum(n>limit for n in lengths))
    out=Path("results/transfer/input_audit.json")
    out.write_text(json.dumps(dict(banks=summary,archived_teacher_training=budget,original_prompt_ids=digest([r['id'] for r in broad])),indent=2)+"\n")


if __name__=="__main__":main()
