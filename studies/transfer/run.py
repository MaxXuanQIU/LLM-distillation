"""Dependency-aware local scheduler on the four designated physical GPUs."""
import fcntl
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
import time

from studies.transfer.engine import OUT, RAW, SEEDS, ident, path_for
from kd.common import write_json

LOG = Path("logs/transfer")
ENGINE = "studies.transfer.engine"
DIAG = "studies.transfer.diagnose"
JOBS = {}


def job(key, slots, args, deps=()):
    JOBS[key]=(slots,list(map(str,args)),list(dict.fromkeys(deps)))
    return key


def measure(name,split,deps=()):
    key=f"score-{split}-{name}"
    if key not in JOBS:job(key,1,[ENGINE,"evaluate",name,split],deps)
    return key


def bank(pair,kind,shards):
    return [job(f"bank-{pair}-{kind}-{i}",1,[ENGINE,"produce",pair,kind,i,shards]) for i in range(shards)]


def trained(pair,mix,cap,seed,arm,deps):
    stem=ident(pair,mix,cap,seed,arm)
    if pair=="q3" and mix==0 and cap==16384 and seed in SEEDS and arm=="kl":
        if seed==SEEDS[0]:return stem,None
        key=f"replicated-{seed}"
        job(key,0,["check",str(RAW/f"broad-{seed}/runs/E2/summary.json")])
        return stem,key
    key="train-"+stem
    if key not in JOBS:job(key,1 if arm in ("sft","rule") else 2,[ENGINE,"train",pair,mix,cap,seed,arm],deps)
    return stem,key


def configure():
    original={}; banks={}
    for pair in ("q3","q25"):
        original[pair]="E0" if pair=="q3" else "q25-original"
        teacher="Teacher" if pair=="q3" else "q25-teacher"
        for name in (original[pair],teacher):measure(name,"dev")
        if pair=="q25":
            job("headroom-q25",0,["headroom",pair],[measure(original[pair],"dev"),measure(teacher,"dev")])
        banks[pair]={"tasks":bank(pair,"tasks",4),"broad":bank(pair,"broad",4) if pair=="q25" else []}
    anchor=bank("q3","anchor",2)
    for name in ("E0","Teacher","E2","E1","E4","E3"):
        job("diagnose-"+name,1 if name=="Teacher" else 2,[DIAG,"diagnose",name])
    main=[]
    for pair,mixes in (("q3",(0,25,75)),("q25",(0,75))):
        for mix in mixes:
            deps=banks[pair]["broad"]+(banks[pair]["tasks"] if mix else [])+(["headroom-q25"] if pair=="q25" else [])
            for cap in ([16384,1024,256] if pair=="q3" and mix in (0,75) else [16384]):
                for seed in (SEEDS if cap!=256 else SEEDS[:1]):
                    stem,train=trained(pair,mix,cap,seed,"kl",deps)
                    name=stem+"-157"; main.append(measure(name,"dev",[train] if train else []))
                    if pair=="q3" and cap==16384 and mix==0 and seed!=SEEDS[0]:
                        job("ifeval-"+name,1,[DIAG,"ifeval",name],[train])
            if pair=="q3" and mix in (0,75):
                for seed in SEEDS:
                    if mix==0 and seed==SEEDS[0]:
                        main.append(measure("E1","dev"));continue
                    stem,train=trained(pair,mix,16384,seed,"sft",deps)
                    main.append(measure(stem+"-157","dev",[train]))
    stem,tr=trained("q3",0,16384,SEEDS[0],"rule",[])
    main.append(measure(stem+"-32","dev",[tr]))
    screen=[]
    for arm in ("anchor0.25","anchor1.0","low","kl"):
        for seed in SEEDS:
            dep=banks["q3"]["tasks"]+(anchor if arm.startswith("anchor") else [])
            stem,tr=trained("q3",75,16384,seed,arm,dep)
            for step in (32,80,157):
                screen.append(measure(stem+f"-{step}","dev",[tr]))
    job("selection",0,["select"],[key for key in main if "q25" not in key]+screen+[measure("E0","dev")])
    return original


def records(name,split="dev"):
    return json.loads((OUT/"measures"/split/(name+".json")).read_text())


def outcomes(name,base,split="dev"):
    x=records(name,split); b=records(base,split)
    data={}
    for group in ("science","format","general","rule","arc"):
        field="arc" if group=="arc" else "covered"
        rows=[r for r in x[field] if group=="arc" or r["task"]==group]
        old=[r for r in b[field] if group=="arc" or r["task"]==group]
        assert [r["id"] for r in rows]==[r["id"] for r in old]
        hit=lambda r:r["correct"] if group=="arc" else all(r["checks"])
        gains=sum(hit(r) and not hit(a) for r,a in zip(rows,old))
        losses=sum(hit(a) and not hit(r) for r,a in zip(rows,old))
        data[group]=dict(n=len(rows),gained=gains,lost=losses,delta=(gains-losses)/len(rows))
    return data


def select_points(measurement):
    """Rank candidates against the full-rate endpoint using the fixed development rule."""
    target = measurement("kl",157)[0]
    candidates = {}
    for group,arms in (("anchor",("anchor0.25","anchor1.0")),("update",("low","kl"))):
        choices = []
        for arm in arms:
            for step in (32,80,157):
                if arm == "kl" and step == 157:
                    continue
                acq,lost = measurement(arm,step)
                choices.append((abs(acq-target),lost,step,arm,acq))
        candidates[group] = [dict(arm=arm,step=step,acquisition=acq,checklist_loss=lost,
                                  distance=distance,within_two_points=distance<=.02)
                             for distance,lost,step,arm,acq in sorted(choices)]
    return target,{group:points[0] for group,points in candidates.items()},candidates


def choose():
    base="E0"
    def point(arm,step):
        pairs=[outcomes(ident("q3",75,16384,s,arm)+f"-{step}",base) for s in SEEDS]
        return [sum((a["science"]["gained"]+a["format"]["gained"])/(a["science"]["n"]+a["format"]["n"]) for a in pairs)/3,
                sum(a["general"]["lost"]/a["general"]["n"] for a in pairs)/3]
    target,chosen,strict_candidates=select_points(point)
    from studies.transfer.science_content import acquired,save_scores
    before=save_scores(base,"dev")
    def content_point(arm,step):
        names=[ident("q3",75,16384,s,arm)+f"-{step}" for s in SEEDS]
        acq=sum(acquired(before,save_scores(n,"dev")) for n in names)/len(names)
        return acq,point(arm,step)[1]
    content_target,content_chosen,content_candidates=select_points(content_point)
    def delta(mix,cap,s):
        a=outcomes(ident("q3",mix,cap,s,"kl")+"-157",base)
        return (a["science"]["delta"]+a["format"]["delta"])/2
    gap=[delta(75,16384,s)-delta(0,16384,s) for s in SEEDS]
    longer={str(m):[delta(m,16384,s)-delta(m,1024,s) for s in SEEDS] for m in (0,75)}
    length_cells=[int(m) for m,v in longer.items() if min(v)>=.03 or max(v)<=-.03]
    decision = dict(target=target,selected=chosen,content_target=content_target,
                    content_selected=content_chosen,coverage_deltas=gap,length_deltas=longer,
                    candidates=dict(strict=strict_candidates,final_value=content_candidates),
                    extend_seeds=abs(sum(gap)/3)<.03 or min(gap)<0<max(gap),length_cells=length_cells)
    screen = {ident("q3",75,16384,s,arm)+f"-{step}" for s in SEEDS
              for arm in ("kl","low","anchor0.25","anchor1.0") for step in (32,80,157)}
    lengths = {ident("q3",m,cap,s,"kl")+"-157" for s in SEEDS for m in (0,75) for cap in (1024,16384)}
    inputs = [OUT/folder/(name+".json") for folder,names in (
        ("measures/dev",screen|lengths|{base}),("science_content/dev",screen|{base}))
              for name in sorted(names)]
    record_selection(decision, inputs)


def record_selection(decision, inputs):
    """Preserve the first freeze time and identify the exact development files used."""
    path = OUT/"selection.json"
    digests = {str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    locks = RAW/"locks"
    locks.mkdir(parents=True,exist_ok=True)
    with (locks/"selection.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.is_file():
            saved = json.loads(path.read_text())
            if any(saved.get(k) != v for k,v in decision.items()):
                raise ValueError("The recomputed decision differs from the frozen selection.")
            return
        receipt = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                       code_revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                       development_sha256=digests)
        write_json(path,dict(decision,provenance=receipt))


def add_confirmation(selection):
    from studies.transfer.supplement import add_jobs
    add_jobs(job,measure,trained,DIAG)
    deps=["selection"]
    for name in ("E0","Teacher","q25-original","q25-teacher","E1"):
        measure(name,"confirm",deps)
    for key in list(JOBS):
        if key.startswith("score-dev-") and key.endswith("-157"):
            name=key[len("score-dev-"):]
            if name.split("-")[-2] in ("kl","sft"):
                measure(name,"confirm",[key,"selection"])
    measure(ident("q3",0,16384,SEEDS[0],"rule")+"-32","confirm",deps)
    for val in selection["selected"].values():
        for s in SEEDS:
            name=ident("q3",75,16384,s,val["arm"])+"-"+str(val["step"])
            measure(name,"confirm",deps)
    if selection['extend_seeds']:
        for seed in (20261120,20261121):
            for mix in (0,75):
                stem,tr=trained("q3",mix,16384,seed,"kl",deps)
                measure(stem+"-157","confirm",[tr])
    for mix in selection["length_cells"]:
        for seed in SEEDS:
            stem,tr=trained("q3",mix,16384,seed,"tokenmatch",deps)
            measure(stem+"-157","confirm",[tr])
            for cap in (1024,16384):
                stem,tr=trained("q3",mix,cap,seed,"online",deps)
                measure(stem+"-157","confirm",[tr])


    job("report",0,["studies.transfer.report"],list(JOBS))


def free_devices():
    result=subprocess.check_output(["nvidia-smi","--query-gpu=index,memory.used","--format=csv,noheader,nounits"],text=True)
    return [int(i) for line in result.splitlines() for i,m in [line.split(",")] if int(i)<4 and int(m)<200]


def run():
    LOG.mkdir(exist_ok=True,parents=True); OUT.mkdir(exist_ok=True,parents=True)
    lock=(LOG/"scheduler.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    configure()
    state=LOG/"jobs.json"; hist=json.loads(state.read_text()) if state.exists() else {}
    done={k for k,v in hist.items() if v["status"]=="complete"}
    active={};failed=set();added=False
    attempts={key:int(v.get("attempt",0)) for key,v in hist.items()}
    retry_terms=("cuda out of memory","input/output error","stale file handle","resource temporarily unavailable","connection reset")
    # Never duplicate a surviving child if the scheduler is relaunched.
    for key,record in hist.items():
        if record["status"]=="running":
            procdir=Path("/proc")/str(record["pid"])
            if procdir.exists() and Path("/proc/self/cwd").resolve()==(procdir/"cwd").resolve():
                raise RuntimeError(f"Previous worker still active for {key}: {record['pid']}")
    while True:
        for key,(proc,slots,log) in list(active.items()):
            status=proc.poll()
            if status is None:continue
            log.close(); del active[key]
            hist[key].update(status="complete" if status==0 else "failed",ended=time.time(),exit_code=status)
            if status==0:
                done.add(key)
            else:
                tail=(LOG/(key+".log")).read_bytes()[-8000:].decode(errors="replace").lower()
                if attempts.get(key,0)<2 and any(term in tail for term in retry_terms):
                    hist[key]["status"]="retry"
                else:
                    failed.add(key)
            write_json(state,hist)
        if "selection" in done and not added:
            add_confirmation(json.loads((OUT/"selection.json").read_text()));added=True
        if set(JOBS)<=done:break
        free=[v for v in free_devices() if all(v not in slots for _,slots,_ in active.values())]
        runnable=False
        for key,(n,args,deps) in list(JOBS.items()):
            if key in done|failed or key in active or not set(deps)<=done:continue
            if args[0]=="check":
                if not Path(args[1]).exists():continue
                done.add(key);hist[key]=dict(status="complete",ended=time.time());write_json(state,hist);continue
            if "q25" in key and not (Path(path_for("q25-original"))/"model.safetensors").is_file():continue
            runnable=True
            if n>len(free):continue
            slots=free[:n];free=free[n:]
            log=(LOG/(key+".log")).open("a")
            cmd=[sys.executable,"-u","-m",args[0],*args[1:]] if args[0] not in ("select","headroom") else [sys.executable,"-m","studies.transfer.run",*args]
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env={**os.environ,
                    "CUDA_DEVICE_ORDER":"PCI_BUS_ID","CUDA_VISIBLE_DEVICES":",".join(map(str,slots)),"HF_DATASETS_OFFLINE":"1","HF_HUB_OFFLINE":"1"})
            active[key]=(proc,slots,log)
            attempts[key]=attempts.get(key,0)+1
            hist[key]=dict(status="running",pid=proc.pid,gpus=slots,started=time.time(),attempt=attempts[key]);write_json(state,hist)
        if failed and not active and not runnable:raise RuntimeError(f"Failed jobs: {sorted(failed)}")
        time.sleep(12)


if __name__=="__main__":
    if sys.argv[1:]==["select"]: choose()
    elif sys.argv[1:]==["headroom","q25"]:
        x=outcomes("q25-teacher","q25-original")
        covered=(x["science"]["delta"]+x["format"]["delta"])/2
        write_json(OUT/"headroom-q25.json",dict(eligible=covered>0 and x["arc"]["delta"]>0,
                                               covered_delta=covered,arc_delta=x["arc"]["delta"],by_task=x))
    else: run()
