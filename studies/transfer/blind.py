"""Prepare model-anonymous ARC answer sheets and score completed decisions."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path

from kd.common import read_jsonl,write_json
from studies.transfer.engine import RAW,OUT,ordered

NAMES=("E0","Teacher","E1","E2","E3","E4")


def prepare():
    folder=RAW/"blind"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"prepare.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/"sheet.json").exists() and (folder/"key.json").exists():
            return
        write_sheet()


def write_sheet():
    source={r["id"]:r for r in read_jsonl("data/arc.jsonl")}
    records=[]; key={}
    for name in NAMES:
        for x in json.loads((RAW/"blind"/f"{name}.json").read_text()):
            r=source[x['id']]
            # One blinded decision per distinct answer to the same question.
            identity=hashlib.sha256((x["id"]+"\0"+x["response"]).encode()).hexdigest()[:24]
            if identity not in key:
                records.append(dict(id=identity,question=r["question"],choices=r["choices"]["text"],
                                    gold=r["choices"]["text"][r["choices"]["label"].index(r["answerKey"])],
                                    answer=x["response"]))
            key.setdefault(identity,[]).append([name,x["id"]])
    assert sum(map(len,key.values()))==32*len(NAMES)
    write_json(RAW/"blind"/"sheet.json",ordered(records,"blind-sheet"))
    write_json(RAW/"blind"/"key.json",key)


def score():
    key=json.loads((RAW/"blind"/"key.json").read_text())
    grades=json.loads((RAW/"blind"/"decisions.json").read_text())
    if set(grades)!=set(key) or set(grades.values())-{"correct","incorrect","ambiguous"}:
        raise ValueError("Incomplete or invalid blinded judgments")
    metrics={n:{} for n in NAMES}
    for ident,entries in key.items():
        for n,q in entries:metrics[n][q]=grades[ident]
    write_json(OUT/"blind_arc.json",metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("prepare","score"))
    globals()[p.parse_args().action]()
