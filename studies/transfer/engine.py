"""Data, fixed-answer training and held-out measures for the transfer study."""
import argparse
import fcntl
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import torch
from transformers import get_cosine_schedule_with_warmup

from kd.common import (collate, config, generate, load_model, prompt_ids, provenance,
                       read_jsonl, seed_all, tokenizer, training_parts, write_json, write_jsonl)
from kd.evaluate import evaluate_arc
from kd.loss import response_loss
from studies.transfer.tasks import bank, checks, control, general

ROOT = Path.cwd()
RAW = ROOT / "runs/transfer"
OUT = ROOT / "results/transfer"
SEEDS = (20261117, 20261118, 20261119)
SOURCE_REVISION = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
PAIRS = {"q3":(config()["student"],config()["teacher"]),
         "q25":("models/Qwen2.5-0.5B-Instruct","models/Qwen2.5-7B-Instruct")}


def ordered(rows, label):
    return sorted(rows,key=lambda r: hashlib.sha256((label+r['id']).encode()).digest())


def ident(pair,mix,cap,seed,arm):
    return f"{pair}-{mix}-{cap}-{seed}-{arm}"


def path_for(name):
    if name=="E0" or name=="Teacher":
        return PAIRS["q3"][name=="Teacher"]
    if name in ("E1","E2","E3","E4"):
        return ROOT/"runs"/name/"checkpoint"
    if name in ("q25-original","q25-teacher"):
        return PAIRS["q25"][name.endswith("teacher")]
    pair,mix,cap,seed,arm,step=name.split("-")
    if (pair,mix,cap,arm,step)==("q3","0","16384","kl","157"):
        if int(seed)==SEEDS[0]:
            return path_for("E2")
        if int(seed) in SEEDS[1:]:
            return RAW/f"broad-{seed}/runs/E2/checkpoint"
    return RAW/"checkpoints"/name


def encode(rows,tok):
    return [{**r,"prompt_ids":prompt_ids(tok,r["prompt"])} for r in rows]


def compatible(pair):
    stu,tea=PAIRS[pair]
    a,b=tokenizer(stu),tokenizer(tea)
    assert a.get_vocab()==b.get_vocab() and a.eos_token_id==b.eos_token_id
    assert prompt_ids(a,"Sample message.")==prompt_ids(b,"Sample message.")
    return a


def produce(pair,kind,shard,shards):
    cfg=config()
    tok=compatible(pair)
    data=RAW/"banks"/pair/kind
    done=data/f"done-{shard}-{shards}.json"
    if done.exists():
        return
    inputs={"tasks":lambda:bank("train",3750),"broad":lambda:read_jsonl("data/train_prompts.jsonl"),
            "anchor":None}
    if kind=="anchor":
        # Use a separate UltraChat partition, disjoint from every teacher-training input.
        from datasets import Dataset
        revision=json.loads(Path("dataset_revisions.json").read_text())["HuggingFaceH4/ultrachat_200k"]
        ds=Dataset.from_file(str(ROOT/".cache/huggingface/datasets/HuggingFaceH4___ultrachat_200k/default/0.0.0"/revision/"ultrachat_200k-test_sft.arrow"))
        def norm(s):
            return " ".join(s.casefold().split())
        excluded={norm(r["prompt"]) for fn in ("train_prompts","validation_prompts","ifeval") for r in read_jsonl("data/"+fn+".jsonl")}
        candidates=[]
        for r in ds:
            s=r["messages"][0]["content"]
            if norm(s) not in excluded and len(prompt_ids(tok,s))<=512:
                excluded.add(norm(s))
                candidates.append(dict(id=hashlib.sha256(norm(s).encode()).hexdigest(),prompt=s))
            if len(candidates)==256:break
        assert len(candidates)==256
    else:
        candidates=inputs[kind]()
    candidates=encode(candidates,tok)
    teacher=load_model(PAIRS[pair][0 if kind=="anchor" else 1],"cuda:0")
    if pair=="q25" and kind!="anchor":
        student_head=json.loads((Path(PAIRS[pair][0])/"config.json").read_text())["vocab_size"]
        if student_head<teacher.config.vocab_size:
            prior=teacher.generation_config.suppress_tokens or []
            teacher.generation_config.suppress_tokens=sorted(set(prior)|set(range(student_head,teacher.config.vocab_size)))
    data.mkdir(parents=True,exist_ok=True)
    for i in range(shard*16,len(candidates),shards*16):
        dest=data/f"batch-{i:05}.json"
        if dest.exists():continue
        group=candidates[i:i+16]
        seed_all(20261207+i)
        seqs=generate(teacher,tok,group,16384,cfg,sample=True)
        write_json(dest,[{**r,"completion_ids":s,"truncated":s[-1]!=tok.eos_token_id} for r,s in zip(group,seqs,strict=True)])
        print(kind,i,flush=True)
    write_json(done,dict(shard=shard,shards=shards,total=len(candidates),source_revision_on_import=SOURCE_REVISION,**provenance()))


def corpus(pair,kind,n):
    if pair=="q3" and kind=="broad":
        rows=read_jsonl("data/train.jsonl")
    else:
        folder=RAW/"banks"/pair/kind
        rows=[r for f in sorted(folder.glob("batch-*.json")) for r in json.loads(f.read_text())]
    assert len(rows)==len({r['id'] for r in rows})==n,(pair,kind,len(rows))
    return rows


def mixtures(pair,mix,arm,tok):
    broad=corpus(pair,"broad",5000)
    if arm=="rule":
        rows=encode(control("train",1024),tok)
        return [{**r,"completion_ids":tok.encode(r['gold'],add_special_tokens=False)+[tok.eos_token_id]} for r in rows]
    if not mix:return broad
    tasks=ordered(corpus(pair,"tasks",3750),"task")
    slots=ordered(broad,"replace")
    replacements={r["id"]:t for r,t in zip(slots[:mix*50],tasks[:mix*50],strict=True)}
    return [replacements.get(r["id"],r) for r in broad]


def train(pair,mix,cap,seed,arm):
    locks=RAW/"locks"
    locks.mkdir(parents=True,exist_ok=True)
    with (locks/(ident(pair,mix,cap,seed,arm)+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return train_once(pair,mix,cap,seed,arm)


def train_once(pair,mix,cap,seed,arm):
    cfg=config()
    name=ident(pair,mix,cap,seed,arm)
    metrics=OUT/"training"/(name+".json")
    if metrics.exists():return
    seed_all(seed)
    tok=compatible(pair)
    rows=mixtures(pair,mix,arm,tok)
    if arm=="verified":
        assert pair=="q3" and mix==75 and cap==16384
        verified=[]
        for r in rows:
            if r.get("task") in ("science","format"):
                answer=json.dumps(r["gold"],ensure_ascii=False)
                assert all(checks(r,answer))
                r={**r,"completion_ids":tok.encode(answer,add_special_tokens=False)+[tok.eos_token_id]}
            verified.append(r)
        rows=verified
    if arm=="budget":
        left=mixtures(pair,0,"kl",tok)
        right=mixtures(pair,75,"kl",tok)
        rows=[{**r,"slot":a["id"],"quota":min(len(a["completion_ids"]),len(b["completion_ids"]))}
              for r,a,b in zip(rows,left,right,strict=True)]
    train_rows(pair, seed, cap, arm, rows, tok, cfg, name, metrics, RAW / "checkpoints")


def train_rows(pair, seed, cap, arm, rows, tok, cfg, name, metrics, checkpoints, *,
               student_path=None, offload=False, final_only=False):
    """Run the original update loop with explicit data and model paths for controlled comparisons."""
    random.Random(seed).shuffle(rows)
    anchor=arm.startswith("anchor")
    if anchor:
        bank_rows=corpus(pair,"anchor",256)
        random.Random(seed+1).shuffle(bank_rows)
        strength=float(arm.removeprefix("anchor"))
    student=load_model(student_path or PAIRS[pair][0],"cuda:0",train=True)
    student.train()
    teacher=None if arm in ("sft","rule","verified","paired_sft") else load_model(PAIRS[pair][1],"cuda:1")
    old=load_model(PAIRS[pair][0],"cuda:1") if anchor else None
    if teacher is not None and teacher.config.vocab_size!=student.config.vocab_size:
        size=student.config.vocab_size
        assert max(tok.get_vocab().values())<size<teacher.config.vocab_size
        teacher.lm_head.register_forward_hook(lambda m,args,out:out[..., :size])
    lr=3e-6 if arm=="low" else 1e-5
    parameters = list(student.parameters())
    if offload:
        # Free each GPU gradient after accumulating it on the FP32 CPU master weights.
        masters = [torch.nn.Parameter(p.detach().cpu()) for p in parameters]
        def accumulator(master):
            def collect(p):
                g = p.grad.detach().cpu()
                if master.grad is None:
                    master.grad = g
                else:
                    master.grad.add_(g)
                p.grad = None
            return collect
        for p, master in zip(parameters, masters, strict=True):
            p.register_post_accumulate_grad_hook(accumulator(master))
    else:
        masters = parameters
    opt=torch.optim.AdamW(masters,lr=lr,weight_decay=.01,foreach=False)
    thin = arm in ("tokenmatch","budget","paired_sft")
    steps=math.ceil(len(rows)/32)
    sched=get_cosine_schedule_with_warmup(opt,math.ceil(.05*steps),steps)
    hist=[]
    start=time.monotonic()
    def gradient(batch,seqs,ref,scale,thin=False):
        num=sum(map(len,seqs))
        if thin:num=sum(r.get("quota",min(len(s),1024)) for r,s in zip(batch,seqs,strict=True))
        val=0.
        for sub,answers in training_parts(batch,seqs,cfg['max_training_batch_tokens']):
            ids,mask,labels=collate(sub,answers,tok.pad_token_id,student.device)
            if thin:
                for j,(r,s) in enumerate(zip(sub,answers)):
                    quota=r.get("quota",min(1024,len(s)))
                    if len(s)>quota:
                        keep = (list(range(len(s)-quota, len(s))) if r.get("suffix_only") else
                                random.Random(str(seed)+r.get("slot",r["id"])).sample(range(len(s)),quota))
                        pos=len(r["prompt_ids"])
                        saved=labels[j,pos:pos+len(s)].clone()
                        labels[j,pos:pos+len(s)]=-100
                        labels[j,[pos+k for k in keep]]=saved[keep]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                loss,_=response_loss(student,ref,ids,mask,labels,cfg['loss_chunk_size'])
            (loss*scale).backward()
            val+=loss.item()
            del loss,ids,mask,labels
        return val/num,num
    for step in range(1,steps+1):
        group=rows[(step-1)*32:step*32]
        answers=(generate(student,tok,group,cap,cfg,sample=True) if arm=="online"
                 else [r["completion_ids"][:cap] for r in group])
        loss,n=gradient(group,answers,teacher,1.,thin)
        for param in masters:
            if param.grad is not None:param.grad.div_(n)
        extra=0
        if anchor:
            rehearsal=[bank_rows[((step-1)*4+j)%len(bank_rows)] for j in range(4)]
            anchor_seqs=[r["completion_ids"] for r in rehearsal]
            _,extra=gradient(rehearsal,anchor_seqs,old,strength/sum(map(len,anchor_seqs)))
        norm=torch.nn.utils.clip_grad_norm_(masters,1.,error_if_nonfinite=True)
        opt.step();sched.step();opt.zero_grad(set_to_none=True)
        if offload:
            with torch.no_grad():
                for p, master in zip(parameters, masters, strict=True):
                    p.copy_(master)
        if thin:
            positions=[r.get("quota",min(len(s),1024)) for r,s in zip(group,answers,strict=True)]
        else:
            positions=list(map(len,answers))
        assert sum(positions)==n
        hist.append(dict(step=step,loss=loss,tokens=n,task_tokens=sum(k for r,k in zip(group,positions,strict=True) if 'task' in r),
                         context_completion_tokens=sum(map(len,answers)),
                         anchor_tokens=extra,capped=sum(s[-1]!=tok.eos_token_id for s in answers),norm=float(norm)))
        if step == steps or (not final_only and step in (32,80)):
            path=checkpoints/f"{name}-{step}"
            student.save_pretrained(path,safe_serialization=True)
            tok.save_pretrained(path)
        if step%10==0:print(name,step,flush=True)
    write_json(metrics,dict(name=name,history=hist,seconds=time.monotonic()-start,peak_lr=lr,
                            data_sha256=hashlib.sha256("\n".join(r['id'] for r in rows).encode()).hexdigest(),
                            source_revision_on_import=SOURCE_REVISION,**provenance()))


def fresh_arc(split):
    from datasets import Dataset
    rev=json.loads(Path("dataset_revisions.json").read_text())["allenai/ai2_arc"]
    ds=Dataset.from_file(str(ROOT/".cache/huggingface/datasets/allenai___ai2_arc/ARC-Challenge/0.0.0"/rev/"ai2_arc-test.arrow"))
    used={r['id'] for r in read_jsonl('data/arc.jsonl')}
    items=ordered([{**dict(r),"source_index":i} for i,r in enumerate(ds) if r["id"] not in used],"freshARC")
    lo,hi=(0,128) if split=="dev" else (128,512)
    assert len(items)>=hi
    return items[lo:hi]


def arc_decisions(name,split,model,tok):
    dest=OUT/"arc_decisions"/split/(name+".json")
    locks=RAW/"locks"
    locks.mkdir(parents=True,exist_ok=True)
    with (locks/("arc-"+split+"-"+name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if dest.is_file():
            return json.loads(dest.read_text())
        arc=evaluate_arc(model,tok,fresh_arc(split))
        rows=[{k:r[k] for k in ("id","correct","answer","prediction","choice_logprobs")} for r in arc]
        write_json(dest,rows)
        return rows


def evaluate(name,split,rule_only=False,arc_only=False):
    if arc_only:
        assert split=="dev"
        if not (OUT/"arc_decisions"/split/(name+".json")).exists():
            seed_all(config()["seed"])
            torch.cuda.set_per_process_memory_fraction(.16)
            path=path_for(name)
            arc_decisions(name,split,load_model(path,"cuda:0"),tokenizer(path))
        return
    locks=RAW/"locks"
    locks.mkdir(parents=True,exist_ok=True)
    with (locks/("generation-"+split+"-"+name+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return evaluate_generations(name,split,rule_only)


def evaluate_generations(name,split,rule_only):
    out=OUT/'measures'/split/(name+'.json')
    if rule_only:
        out=OUT/'rule_control'/split/(name+'.json')
    if out.exists():return
    cfg=config()
    seed_all(cfg['seed'])
    path=path_for(name)
    tok=tokenizer(path)
    model=load_model(path,"cuda:0")
    arc = None if rule_only else arc_decisions(name,split,model,tok)
    covered_count = 128 if split=="dev" else 384
    rows=encode(bank(split,covered_count)+general(split,64 if split=="dev" else 128)+control(split,32),tok)
    folder=RAW/'generated'/split/name
    folder.mkdir(parents=True,exist_ok=True)
    saved=[]
    for i in range(0,len(rows),16):
        group=rows[i:i+16]
        if rule_only and all(r['task']!='rule' for r in group):
            continue
        file=folder/f"{i:04}.json"
        if not file.exists():
            seqs=generate(model,tok,group,16384,cfg,sample=False)
            data=[]
            for r,s in zip(group,seqs,strict=True):
                txt=tok.decode(s,skip_special_tokens=True)
                short=tok.decode(s[:2048],skip_special_tokens=True)
                data.append(dict(id=r['id'],task=r['task'],response=txt,tokens=len(s),capped=s[-1]!=tok.eos_token_id,
                                 checks=checks(r,txt),checks2048=checks(r,short)))
            write_json(file,data)
        saved.extend(json.loads(file.read_text()))
        if len(saved)==covered_count and not (OUT/"science_content"/split/(name+".json")).is_file():
            from studies.transfer.science_content import save_scores
            save_scores(name,split)
    if rule_only:
        items=[r for r in saved if r['task']=='rule']
        assert [r['id'] for r in items]==[r['id'] for r in rows if r['task']=='rule']
        write_json(out,dict(name=name,split=split,n=len(items),correct=sum(all(r['checks']) for r in items),source_revision_on_import=SOURCE_REVISION,
                            items=[{k:r[k] for k in ('id','tokens','capped','checks')} for r in items],**provenance()))
        return
    assert [r['id'] for r in saved]==[r['id'] for r in rows]
    fit={}
    if split=="confirm":
        from studies.transfer.teacher_fit import evaluate as teacher_fit
        fit=teacher_fit(model,tok,name,RAW,cfg)
    write_json(out,dict(name=name,split=split,teacher_fit=fit,source_revision_on_import=SOURCE_REVISION,
                        covered=[{k:v for k,v in r.items() if k!='response'} for r in saved],
                        arc=arc,**provenance()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    a=sub.add_parser("produce")
    for key in ("pair","kind"):a.add_argument(key)
    for key in ("shard","shards"):a.add_argument(key,type=int)
    b=sub.add_parser("train");b.add_argument("pair")
    for key in ("mix","cap","seed"):b.add_argument(key,type=int)
    b.add_argument("arm")
    c=sub.add_parser("evaluate");c.add_argument("name");c.add_argument("split",choices=["dev","confirm"])
    only=c.add_mutually_exclusive_group()
    only.add_argument("--rule-only",action="store_true")
    only.add_argument("--arc-only",action="store_true")
    args=vars(p.parse_args());cmd=args.pop("cmd")
    gate=OUT/"headroom-q25.json"
    second_training=(cmd=="train" and args.get("pair")=="q25")
    second_endpoint=(cmd=="evaluate" and args.get("name","").startswith("q25-") and
                     args["name"] not in ("q25-original","q25-teacher"))
    if (second_training or second_endpoint) and gate.is_file() and not json.loads(gate.read_text())["eligible"]:
        label="-".join(str(v) for v in args.values())
        write_json(OUT/"ineligible"/(cmd+"-"+label+".json"),dict(action=cmd,args=args,reason="Development teacher headroom absent"))
    else:
        globals()[cmd](**args)
