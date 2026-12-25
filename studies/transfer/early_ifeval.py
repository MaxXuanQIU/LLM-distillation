"""Run predeclared archival IFEval assays when the main scheduler has one unused GPU."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from kd.common import write_json
from studies.transfer.engine import OUT, path_for

LOG = Path("logs/transfer")
LEDGER = LOG/"early-ifeval-jobs.json"


def spare_device():
    state = json.loads((LOG/"jobs.json").read_text())
    running = [v for v in state.values() if v["status"]=="running"]
    if any(v["status"]=="failed" for v in state.values()) or not all((Path("/proc")/str(v["pid"])).is_dir() for v in running):
        return None
    assigned = {i for v in running for i in v.get("gpus",[])}
    spare = sorted(set(range(4))-assigned)
    if len(spare)!=1:
        return None
    query = subprocess.check_output(["nvidia-smi","--query-gpu=index,uuid,memory.used","--format=csv,noheader,nounits"],text=True)
    for row in query.splitlines():
        index,uuid,used = (c.strip() for c in row.split(","))
        if int(index)==spare[0] and int(used)<200:
            return int(index),uuid
    return None


def main():
    lock = (LOG/"early-ifeval.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    cells = [("E0",2048)]
    for limit in (2048,16384):
        for mix,cap in ((0,16384),(0,1024),(75,16384),(75,1024)):
            if (mix,cap,limit)!=(0,16384,16384):
                cells.append((f"q3-{mix}-{cap}-20261117-kl-157",limit))
    records = json.loads(LEDGER.read_text()) if LEDGER.exists() else {}
    while not (OUT/"selection.json").exists():
        pending=[]
        for name,limit in cells:
            tag = name if limit==16384 else f"{name}-decode{limit}"
            if not (OUT/"ifeval"/(tag+".json")).exists() and records.get(tag,{}).get("status")!="failed":
                pending.append((name,limit,tag))
        if not pending:
            return
        device = spare_device()
        eligible = [c for c in pending if (Path(path_for(c[0]))/"config.json").exists()]
        if not device or not eligible:
            time.sleep(30)
            continue
        # Give the primary scheduler a full polling cycle to use a newly available device.
        time.sleep(14)
        if device!=spare_device() or (OUT/"selection.json").exists():
            continue
        name,limit,tag = eligible[0]
        index,uuid = device
        env = dict(os.environ,CUDA_DEVICE_ORDER="PCI_BUS_ID",CUDA_VISIBLE_DEVICES=uuid,HF_HUB_OFFLINE="1",HF_DATASETS_OFFLINE="1")
        records[tag] = dict(status="running",gpus=[index],started=time.time(),name=name,limit=limit)
        write_json(LEDGER,records)
        with (LOG/("early-ifeval-"+tag+".log")).open("a") as log:
            process=subprocess.run([sys.executable,"-u","-m","studies.transfer.diagnose","ifeval",name,"--limit",str(limit)],
                                   env=env,stdout=log,stderr=subprocess.STDOUT)
        records[tag].update(status="complete" if process.returncode==0 else "failed",ended=time.time(),exit_code=process.returncode)
        write_json(LEDGER,records)


if __name__=="__main__":
    main()
