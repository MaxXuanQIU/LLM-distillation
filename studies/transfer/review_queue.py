"""Dependency-ordered follow-ups on up to four idle cards. Run on the study host."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from studies.transfer.review_data import FORMATS, VALUES, SEEDS

ROOT = Path("runs/transfer/review")
OUT = Path("results/transfer/review")
STATE = ROOT / "queue.json"
SHARDS = 8


def jobs():
    plan = {}

    def add(key, slots, output, *deps):
        assert key not in plan and all(d in plan for d in deps)
        plan[key] = dict(devices=slots, output=str(output), dependencies=list(deps))
        return key

    def evaluate(name, split, *deps):
        return add(f"evaluate {name} {split}", 1, OUT/"scores"/split/(name+".json"), *deps)

    def training(student, dataset, seed, condition, *deps):
        name = f"{student}_{dataset}_{seed}_{condition}"
        key = add("train "+name, 1 if "-" in condition else 2, OUT/"training"/(name+".json"), *deps)
        evaluate(name,"heldout",key)
        return name,key

    def bank(kind):
        return [add(f"sample {kind} {i}",1,OUT/"samples"/f"{kind}-{i}.json") for i in range(SHARDS)]

    for seed in SEEDS:
        for condition in ("physics","json"):
            training("small","initial",seed,condition)

    evaluate("large-original","heldout")
    large = []
    for seed in SEEDS:
        for condition in ("neither","both"):
            large.append(training("large","initial",seed,condition))

    for seed in SEEDS:
        for form in FORMATS:
            for source in VALUES:
                training("small","initial",seed,f"{form}-{source}")

    more = bank("extend")
    for seed in SEEDS:
        for condition in ("physics75","json75"):
            training("small","initial",seed,condition,*more)

    for split in ("extra","gsm"):
        evaluate("E0",split)
        evaluate("large-original",split)
        for seed in SEEDS:
            for mix in (0,75):
                evaluate(f"q3-{mix}-16384-{seed}-budget-157",split)
        for name, dep in large:
            evaluate(name,split,dep)

    for kind in ("draw1","draw2"):
        deps = bank(kind)
        for condition in ("neither","both"):
            training("small",kind,SEEDS[0],condition,*deps)
    return plan


def write(records):
    temp = STATE.with_suffix(".tmp")
    temp.write_text(json.dumps(records,indent=2)+"\n")
    temp.replace(STATE)


def idle_cards():
    rows = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"],text=True).splitlines()
    candidates = {}
    for row in rows:
        i,uuid,memory,util = map(str.strip,row.split(","))
        if i in ("0","1","2","3") and memory.isdigit() and int(memory)<200 and util=="0":
            candidates[int(i)] = uuid
    return candidates


def schedule():
    assert (OUT/"audit.json").is_file()
    plan = jobs()
    records = json.loads(STATE.read_text()) if STATE.is_file() else {}
    for key, spec in plan.items():
        rec = records.setdefault(key,dict(status="queued"))
        if rec["status"]=="running" and Path(f"/proc/{rec['pid']}").exists():
            raise RuntimeError("A previous job may be active: "+key)
        if rec["status"]=="complete":
            assert Path(spec["output"]).exists(), key
        else:
            rec.update(status="queued",attempt=0)
    write(records)
    last_idle = {}
    active = {}
    while True:
        for key,(proc,log) in list(active.items()):
            status = proc.poll()
            if status is None:
                continue
            log.close()
            del active[key]
            rec = records[key]
            ok = status==0 and Path(plan[key]["output"]).exists()
            rec.update(ended=time.time(),exit_code=status,status="complete" if ok else
                       "failed" if rec["attempt"]>=2 else "queued")
            write(records)
            print(time.ctime(),rec["status"],key,flush=True)
        if not active and not any(r["status"]=="queued" for r in records.values()):
            break

        # Yield to the prompt scheduler entirely. Never race it for a GPU between jobs.
        paused = (ROOT/"pause").exists() or shutil.disk_usage(ROOT).free < 180*1024**3
        prompt_run = subprocess.run(["tmux","has-session","-t","=transfer-prompt-review"],
                                    stderr=subprocess.DEVNULL).returncode == 0
        if paused or prompt_run:
            last_idle = {}
            time.sleep(45)
            continue
        try:
            idle = idle_cards()
        except (subprocess.CalledProcessError,ValueError):
            idle = {}
        busy = {d for k in active for d in records[k]["gpus"]}
        ready = [i for i,u in sorted(idle.items()) if last_idle.get(i)==u and i not in busy]
        last_idle = idle
        for key, spec in plan.items():
            rec = records[key]
            if rec["status"]!="queued":
                continue
            parents = [records[d]["status"] for d in spec["dependencies"]]
            if any(status in ("failed","blocked") for status in parents):
                rec.update(status="blocked")
                write(records)
                continue
            if any(status!="complete" for status in parents):
                continue
            slots = spec["devices"]
            if len(ready)<slots:
                # Reserve the next available pair rather than continually starting single jobs.
                if slots==2 and len(ready)==1 and len(idle)>1:
                    break
                continue
            selected, ready = ready[:slots], ready[slots:]
            env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=",".join(idle[i] for i in selected),
                       HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1",TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="4")
            log = (ROOT/"logs"/(key.replace(" ","-")+".log")).open("a")
            cmd = [sys.executable,"-u","-m","studies.transfer.review_worker",*key.split()]
            proc = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            active[key] = proc,log
            rec.update(status="running",pid=proc.pid,started=time.time(),gpus=selected,attempt=rec["attempt"]+1)
            write(records)
            assert len({d for k in active for d in records[k]["gpus"]})==sum(plan[k]["devices"] for k in active)<=4
            print(time.ctime(),"launch",selected,key,flush=True)
        time.sleep(20)
    failed = [key for key,r in records.items() if r["status"]!="complete"]
    if failed:
        raise RuntimeError(f"Review jobs requiring attention: {failed}")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list",action="store_true")
    if ap.parse_args().list:
        print(json.dumps(jobs(),indent=2))
    else:
        (ROOT/"logs").mkdir(parents=True,exist_ok=True)
        with (ROOT/"scheduler.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            schedule()
