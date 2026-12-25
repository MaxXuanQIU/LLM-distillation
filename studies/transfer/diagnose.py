"""Compare exact token KL, option-content likelihoods, and generated ARC answers."""
import argparse
import fcntl
import time
import json
from pathlib import Path

import torch

from kd.common import config,generate,load_model,prompt_ids,provenance,read_jsonl,seed_all,tokenizer,write_json
from kd.evaluate import score_ifeval_batch
from kd.loss import forward_kl
from studies.transfer.engine import OUT,RAW,ordered,path_for


def kl(student,ref):
    return forward_kl(student,ref.to(student.device)).item()


def hidden(net,ids):
    return net.model(input_ids=torch.tensor([ids],device=net.device),use_cache=False).last_hidden_state[0]


@torch.inference_mode()
def score_decisions(model,teacher,tok,arc, *, save_log_masses=False):
    results=[]
    for r in arc:
        choices=r['choices']['text']
        prompt="Choose the correct answer to the following question. Respond with only the letter of the answer.\n\n"+r['question']+"\n"+"\n".join(f"{chr(65+i)}. {v}" for i,v in enumerate(choices))
        ids=prompt_ids(tok,prompt)
        sl=model.lm_head(hidden(model,ids)[-1:]);tl=sl if teacher is model else teacher.lm_head(hidden(teacher,ids)[-1:])
        decision=kl(sl,tl)
        key=r['choices']['label'].index(r['answerKey'])
        letters=[tok.encode(chr(65+i),add_special_tokens=False) for i in range(len(choices))]
        assert all(len(x)==1 for x in letters)
        columns=[x[0] for x in letters]
        selected=sl[:,columns].float()
        others=[i for i in range(len(choices)) if i!=key]
        entry=dict(id=r['id'],decision_kl=decision,gold=key,letter_correct=selected.argmax().item()==key,
                   letter_conditional_kl=kl(selected,tl[:,columns].float()),
                   correct_margin=(selected[0,key]-selected[0,others].max()).item(),
                   total_letter_mass=sl.float().softmax(-1)[0,columns].sum().item())
        if save_log_masses:
            log_probs = sl[0].double().log_softmax(dim=-1)
            in_letters = log_probs[columns].logsumexp(dim=0)
            log_probs[columns] = -torch.inf
            outside_letters = log_probs.logsumexp(dim=0)
            entry["letter_other_logmass"] = [in_letters.item(), outside_letters.item()]
        for displayed in (False,True):
            question=r['question']
            if displayed:question+="\nPossible answers:\n"+"\n".join(sorted(choices))
            prefix=prompt_ids(tok,question+"\nGive the answer in words.")
            scores=[]
            for c in choices:
                continuation=tok.encode(c,add_special_tokens=False)
                assert continuation
                h=hidden(model,prefix+continuation)[len(prefix)-1:-1]
                loss=torch.nn.functional.cross_entropy(model.lm_head(h).float(),torch.tensor(continuation,device=model.device))
                scores.append(-loss.item())
            tag="" if displayed else "hidden_options_"
            entry[tag+"scores"]=scores
            entry[tag+"correct"]=scores.index(max(scores))==key
        results.append(entry)
    return results


def diagnose(name):
    locks = RAW / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / ("diagnose-" + name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return diagnose_once(name)


@torch.inference_mode()
def diagnose_once(name):
    dest=OUT/'diagnostics'/(name+'.json')
    if dest.exists():return
    cfg=config();seed_all(cfg['seed'])
    started_at = time.monotonic()
    worker_revision = provenance()
    tok=tokenizer(path_for(name))
    model=load_model(path_for(name),"cuda:0")
    reference_device = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
    teacher=model if name=="Teacher" else load_model(cfg["teacher"],reference_device)
    valid=[]
    for r in read_jsonl("data/validation.jsonl"):
        seq=r['prompt_ids']+r['completion_ids']
        start=len(r['prompt_ids'])-1
        s=hidden(model,seq)[start:-1]
        t=s if teacher is model else hidden(teacher,seq)[start:-1]
        total=sum(kl(model.lm_head(s[i:i+64]),teacher.lm_head(t[i:i+64])) for i in range(0,len(s),64))
        valid.append(dict(id=r['id'],tokens=len(s),sum_kl=total))
    arc=read_jsonl("data/arc.jsonl")
    results=score_decisions(model,teacher,tok,arc)
    sample=ordered(arc,"blind-transfer-ARC")[:32]
    texts=[]
    for r in sample:
        choices=sorted(r['choices']['text'])
        text=r['question']+"\nPossible answers:\n"+"\n".join(choices)+"\nGive just the correct answer in words."
        ids=generate(model,tok,[{"prompt_ids":prompt_ids(tok,text)}],16384,cfg,sample=False)[0]
        texts.append(dict(id=r['id'],response=tok.decode(ids,skip_special_tokens=True),tokens=len(ids)))
    write_json(RAW/'blind'/f'{name}.json',texts)
    write_json(dest,dict(heldout=valid,arc=results,seconds=time.monotonic()-started_at,**worker_revision))


def confirm_decisions(name):
    from studies.transfer.engine import fresh_arc
    if not (OUT / "selection.json").is_file():
        raise RuntimeError("Confirmation requires a recorded development selection")
    destination = OUT / "decision_formats" / (name + ".json")
    if destination.is_file():
        return
    cfg = config()
    seed_all(cfg["seed"])
    student = load_model(path_for(name), "cuda:0")
    teacher = student if name == "Teacher" else load_model(cfg["teacher"], "cuda:1")
    questions = fresh_arc("confirm")
    assert len(questions) == 384
    rows = score_decisions(student, teacher, tokenizer(path_for(name)), questions, save_log_masses=True)
    write_json(destination, rows)


def ifeval(name,limit=16384,yield_file=None):
    tag=name if limit==16384 else f"{name}-decode{limit}"
    locks=RAW/"locks"
    locks.mkdir(exist_ok=True,parents=True)
    with (locks/("ifeval-"+tag+".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return run_ifeval(name,limit,tag,yield_file)


def run_ifeval(name,limit,tag,yield_file=None):
    dest=OUT/'ifeval'/(tag+'.json')
    if dest.exists():return True
    path=path_for(name);cfg=config();cfg["eval_max_new_tokens"]=limit;seed_all(cfg['seed'])
    model,tok=load_model(path,"cuda:0"),tokenizer(path)
    source=read_jsonl("data/ifeval.jsonl")
    folder=RAW/'ifeval'/tag;folder.mkdir(parents=True,exist_ok=True);all_rows=[]
    for i in range(0,len(source),16):
        file=folder/f"{i:04}.json"
        if not file.exists():
            if yield_file is not None and yield_file.exists():
                return False
            batch=[{**r,"prompt_ids":prompt_ids(tok,r["prompt"])} for r in source[i:i+16]]
            write_json(file,list(score_ifeval_batch(model,tok,batch,cfg)))
        all_rows.extend(json.loads(file.read_text()))
    assert [r['id'] for r in all_rows]==[r['id'] for r in source]
    write_json(dest,[{k:r[k] for k in ('id','completion_tokens','truncated','inst_level_strict_acc','prompt_level_strict_acc')} for r in all_rows])
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('cmd',choices=['diagnose','ifeval','confirm-decisions']);p.add_argument('name')
    p.add_argument("--limit",type=int,choices=[2048,16384],default=16384)
    p.add_argument("--yield-file",type=Path,help="Release an IFEval worker between saved batches when this file exists.")
    a=p.parse_args()
    if a.cmd=="ifeval":
        if not ifeval(a.name,a.limit,a.yield_file):
            raise SystemExit(75)
    elif a.cmd=="confirm-decisions":confirm_decisions(a.name)
    else:diagnose(a.name)
