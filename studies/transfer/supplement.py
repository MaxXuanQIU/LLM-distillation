"""Token-count matched coverage controls and common-ceiling IFEval comparisons."""
import json
from studies.transfer.engine import OUT, RAW, SEEDS, ident



def add_jobs(job,measure,trained,DIAG):
    job("exploratory-q25-physics-wording",1,["studies.transfer.wording"],["selection","score-confirm-q25-teacher"])
    job("archived-length-probe",1,["studies.transfer.length_probe"],["selection"])
    selection=json.loads((OUT/"selection.json").read_text())
    format_models = ["E0", "Teacher", *[ident("q3",0,16384,s,"kl")+"-157" for s in SEEDS]]
    for name in format_models:
        job("confirm-decisions-"+name, 1 if name=="Teacher" else 2,
            [DIAG,"confirm-decisions",name],["selection"])
    from studies.transfer.position_dev import NAMES as position_models
    position_module = 'studies.transfer.position_dev'
    flags = ['--split','confirm','--independent-labels']
    position_jobs = [job('confirm-positions-'+n,1,[position_module,n,*flags],['selection']) for n in position_models]
    job('confirm-position-summary',0,[position_module,'summary',*flags],position_jobs)
    for choice in selection["content_selected"].values():
        for seed in SEEDS:
            name=ident("q3",75,16384,seed,choice["arm"])+f"-{choice['step']}"
            measure(name,"confirm",["selection"])
    job("replication-ifeval-analysis",0,["studies.transfer.ifeval_replications"],
        ["ifeval-"+ident("q3",0,16384,s,"kl")+"-157" for s in SEEDS[1:]])
    job("replication-arc",1,["studies.transfer.replication_results"],
        [f"replicated-{s}" for s in SEEDS[1:]])
    for seed in SEEDS[1:]:
        name=ident("q3",0,16384,seed,"kl")+"-157"
        job("diagnose-"+name,1,[DIAG,"diagnose",name],[f"replicated-{seed}"])
    job("archived-three-seed-formats",0,["studies.transfer.archived_formats"],
        ["diagnose-"+ident("q3",0,16384,s,"kl")+"-157" for s in SEEDS[1:]])
    for seed in SEEDS:
        stem=ident("q3",75,16384,seed,"verified")
        key=job("train-"+stem,1,["studies.transfer.engine","train","q3",75,16384,seed,"verified"],["selection"])
        measure(stem+"-157","confirm",[key])
    job("blind-automated",1,["studies.transfer.judge"],["diagnose-"+n for n in ("E0","Teacher","E1","E2","E3","E4")])
    for mix in (0,75):
        for seed in SEEDS:
            deps=["selection"]
            stem,tr=trained("q3",mix,16384,seed,"budget",deps)
            measure(stem+"-157","confirm",[tr])
        for cap in (1024,16384):
            name=ident("q3",mix,cap,SEEDS[0],"kl")+"-157"
            for length in (2048,16384):
                if not (mix==0 and cap==16384 and length==16384):
                    job(f"compare-ifeval-{name}-{length}",1,[DIAG,"ifeval",name,"--limit",length],["selection"])
    job("original-ifeval-2048",1,[DIAG,"ifeval","E0","--limit",2048],["selection"])
