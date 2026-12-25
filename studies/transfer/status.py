"""Write a concise live progress record from the synchronized GPU job state."""
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def render(folder, dest):
    path=folder/"jobs.json"
    jobs=json.loads(path.read_text()) if path.exists() else {}
    active=[k for k,v in jobs.items() if v["status"]=="running"]
    failed=[k for k,v in jobs.items() if v["status"]=="failed"]
    done=sum(v["status"]=="complete" for v in jobs.values())
    now=datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M %Z")
    results=dest.parent
    selection=results/"selection.json"
    lines=["# Transfer study progress","",f"Snapshot at {now}.","",
           f"The scheduler records {done} completed jobs, {len(active)} running and {len(failed)} failed.",
           "Training and evaluation use physical GPUs 0–3."]
    if selection.is_file():
        data=json.loads(selection.read_text())
        confirmed=sum(k.startswith("score-confirm-") and v["status"]=="complete" for k,v in jobs.items())
        lines += ["","## Frozen development selection","",
                  f"The scheduler has completed {confirmed} full fresh checkpoint evaluation{'s' if confirmed != 1 else ''}. "
                  "The table gives the number of previously missed items gained per 100 development questions.","",
                  "| Criterion | Target | Preservation weight and update | Acquired | Control rate and update | Acquired |",
                  "|---|---:|---|---:|---|---:|"]
        for label,key,target in (("Strict covered tasks","selected","target"),("Final physics value","content_selected","content_target")):
            anchor,control=(data[key][k] for k in ("anchor","update"))
            rate={"low":"Lower","kl":"Standard"}[control["arm"]]
            lines.append(f"| {label} | {100*data[target]:.2f} | {anchor['arm'].removeprefix('anchor')}, "
                         f"update {anchor['step']} | {100*anchor['acquisition']:.2f} | {rate}, "
                         f"update {control['step']} | {100*control['acquisition']:.2f} |")
        lines += ["","[Candidate rankings, training-order decisions and development file hashes](selection.json)"]
        diagnostics = [(p,label) for p,label in (("replications/decision_formats.md","Paired letter and option-text results"),
                       ("position_confirm/labels/summary.json","Independent answer-label rotations"))
                       if (results/p).is_file() and (results/"decision_formats/summary.json").is_file()]
        if diagnostics:
            lines += ["", " · ".join(f"[{label}]({path})" for path,label in diagnostics)]
        measured = sorted((results/"measures/confirm").glob("*.json"))
        if measured:
            lines += ["","<details>",f"<summary>Completed held-out measurements ({len(measured)} checkpoints)</summary>","",
                      "Counts use all 192 questions of each covered task, 128 checklists and 384 ARC questions. "
                      "A dash indicates that the final-value extractor is still processing the saved generations.","",
                      "| Checkpoint | Strict physics | Final value | Strict JSON | Checklist | ARC |",
                      "|---|---:|---:|---:|---:|---:|"]
            for measurement in measured:
                record = json.loads(measurement.read_text())
                counts = {task:sum(all(r["checks"]) for r in record["covered"] if r["task"] == task)
                          for task in ("science","format","general")}
                physics = results/"science_content/confirm"/measurement.name
                value = json.loads(physics.read_text())["correct"] if physics.is_file() else "—"
                arc_count = sum(r["correct"] for r in record["arc"])
                lines.append(f"| [{measurement.stem}](measures/confirm/{measurement.name}) | {counts['science']} | "
                             f"{value} | {counts['format']} | {counts['general']} | {arc_count} |")
            lines += ["","</details>"]
    else:
        lines.append("Confirmation starts after development selection.")
    wording = results/"wording/summary.json"
    live = folder/"wording-live.json"
    if wording.is_file():
        lines += ["","[Paired Qwen2.5 teacher wording results on 256 physics questions](wording/results.md)"]
    elif live.is_file():
        worker = json.loads(live.read_text())
        lines += ["","## Paired Qwen2.5 teacher wording test","",
                  f"The additional worker's status is **{worker['state']}** on physical GPU {worker['physical_gpu']}. "
                  "The two instructions use the same 64 development and 192 fresh physics problems."]
    lines += ["","| Additional off-policy seed | Latest optimizer step | Scheduled steps |","|---|---:|---:|"]
    for s in (20261118,20261119):
        f=folder/f"history-{s}.json"
        if f.is_file():
            h=json.loads(f.read_text());lines.append(f"| {s} | {h[-1]['step']} | 157 |")
    if active:lines.extend(["","## Active scheduler jobs","",*["- "+s for s in active]])
    if failed:lines.extend(["","## Jobs requiring investigation","",*["- "+s for s in failed]])
    verified=[]
    for seed in (20261117,20261118,20261119):
        name=f"q3-75-16384-{seed}-verified"
        metrics=results/"training"/(name+".json")
        log=folder/("early-"+name+".log")
        if metrics.is_file():
            history=json.loads(metrics.read_text())["history"]
            verified.append(f"| {seed} | {len(history)} / 157 | {sum(r['tokens'] for r in history):,} |")
        elif log.is_file():
            recorded=[line[len(name)+1:] for line in log.read_text(errors="replace").splitlines() if line.startswith(name+" ")]
            steps=[int(x) for x in recorded if x.isdigit()]
            verified.append(f"| {seed} | {max(steps,default=0)} / 157 last logged | — |")
    if verified:
        lines+=["","## Fixed reference-answer training controls","",
                "The dedicated worker uses an available device among GPUs 0–3. Its runs contribute to the same planned checkpoints.","",
                "| Training order | Updates | Supervised tokens |","|---|---:|---:|",*verified]
    auxiliary=folder/"early-ifeval-jobs.json"
    spare=folder/"spare-ifeval-attempts.json"
    assays=json.loads(auxiliary.read_text()) if auxiliary.is_file() else {}
    attempts=json.loads(spare.read_text()) if spare.is_file() else []
    for attempt in attempts:
        if attempt['started'] > assays.get(attempt['tag'],{}).get('started',0):
            assays[attempt['tag']]=attempt
    if assays:
        lines+=["","## Additional archival IFEval evaluations","",
                "| Checkpoint | Decoding ceiling | Status | Device |","|---|---:|---|---:|"]
        for obs in assays.values():
            lines.append(f"| {obs['name']} | {obs['limit']:,} | {obs['status']} | {obs['gpus'][0]} |")
    early=folder/"early-short-training.log"
    short_name="q3-0-1024-20261117-kl"
    if early.exists() and not (results/"training"/(short_name+".json")).exists():
        log=early.read_text(errors="replace")
        updates=[int(s.split()[-1]) for s in log.splitlines() if s.startswith(short_name+" ")]
        if "Traceback" not in log:
            lines+=["",f"The first broad-prompt 1,024-token training run has logged "
                    f"{max(updates,default=0)} of 157 updates. The log records every tenth update."]
    priority=folder/"priority-after-short.log"
    if priority.exists():
        messages=priority.read_text(errors="replace").splitlines()
        markers=[s.split() for s in messages if s.startswith(("Starting ","Finished "))]
        if markers and markers[-1][0]=="Starting":
            _,mix,arm=markers[-1]
            name=f"q3-{mix}-16384-20261117-{arm}"
            updates=[int(s.split()[-1]) for s in messages if s.startswith(name+" ")]
            rate="smaller learning rate" if arm=="low" else "full learning rate"
            lines+=["",f"The {mix}%-coverage run at the {rate} has logged {max(updates,default=0)} of 157 updates."]
    lines+=["","## Measured outcomes","",
            "- [Archived item-level gains and losses](archived_results.md) on the 834 IFEval instruction checks and the original 400 ARC questions."]
    rep=results/"replications/summary.json"
    if rep.exists():
        x=json.loads(rep.read_text())
        correct=", ".join(str(r["arc_correct"]) for r in x["seeds"])
        lines.append(f"- The original student answered {x['original_arc_correct']}/{x['arc_n']} ARC questions correctly. "
                     f"The three training seeds answered {correct} correctly. [Seed comparison](replications/summary.md)")
        if (results/"replications/arc_agreement.md").exists():
            lines.append("- [Teacher agreement on the original ARC answer choices](replications/arc_agreement.md) "
                         "compares probability distributions and top-ranked predictions.")
    if (results/"development_update.md").exists():
        lines.append("- [Paired answer-format, update-size and training-length comparisons](development_update.md) "
                     "include the model-anonymous ARC review and development scores.")
    if (results/"replications/ifeval.md").exists():
        lines.append("- [Three-seed IFEval replication](replications/ifeval.md) reports gains, losses and paired prompt intervals.")
    elif (results/"replications/ifeval_bounds.json").exists():
        bound=json.loads((results/"replications/ifeval_bounds.json").read_text())
        upper=[bound["seeds"][str(seed)]["max_final_instructions"] for seed in (20261118,20261119)]
        lines.append(f"- At the archived interim count the maximum possible final strict IFEval scores for seeds 2 and 3 "
                     f"were {upper[0]} and {upper[1]} of 834, against the original student's "
                     f"{bound['original_instructions']}. [Deterministic scoring bounds](replications/ifeval_bounds.json)")
    gate=results/"headroom-q25.json"
    if gate.exists():
        x=json.loads(gate.read_text())
        lines.append(f"- The Qwen2.5 teacher improved on its student by {100*x['covered_delta']:+.2f} points "
                     f"on the covered development tasks and {100*x['arc_delta']:+.2f} points on fresh development ARC. "
                     f"[Second-pair decision](headroom-q25.json)")
    length=results/"length/first_seed.json"
    if length.exists():
        x=json.loads(length.read_text())
        lines.append(f"- The first seed answered {x['short_arc']}/{x['n']} archival ARC questions correctly "
                     f"after 1,024-token training and {x['long_arc']}/{x['n']} after 16,384-token training. "
                     "[Paired length results](length/first_seed.md)")
    if (results/"length/ifeval_ceilings.md").is_file():
        lines.append("- [Paired IFEval results at 2,048 and 16,384 generation tokens](length/ifeval_ceilings.md) "
                     "report strict requirements gained and lost at each available checkpoint.")
    for pair in ("q3","q25"):
        source=results/"sampled_supervision"/(pair+".json")
        if source.exists():
            x=json.loads(source.read_text())["groups"]
            lines.append(f"- Sampled {pair} supervision contained {x['science']['strict_correct']}/{x['science']['n']} "
                         f"strictly correct science answers and {x['format']['strict_correct']}/{x['format']['n']} "
                         f"strictly correct JSON answers. [Training-target audit](sampled_supervision/{pair}.json)")
    for name in ("Teacher","E0"):
        strict=results/"measures/dev"/(name+".json")
        content=results/"science_content/dev"/(name+".json")
        if strict.exists() and content.exists():
            x=json.loads(content.read_text());d=json.loads(strict.read_text())
            exact=sum(all(r["checks"]) for r in d["covered"] if r["task"]=="science")
            lines.append(f"- {name} passed {exact}/{x['n']} strict numerical outputs and gave {x['correct']}/{x['n']} "
                         f"correct explicit final values on development. [Content scores](science_content/dev/{name}.json)")
    for name in ("E0","q3-0-16384-20261117-rule-32"):
        p=results/"rule_control/dev"/(name+".json")
        if p.exists():
            x=json.loads(p.read_text())
            lines.append(f"- {name} returned {x['correct']}/{x['n']} assigned routing labels on development. "
                         f"[Rule-control scores](rule_control/dev/{name}.json)")
    arc=results/"arc_decisions/dev"
    cells=[("Broad prompts, long answers",0,16384,"kl"),("Broad prompts, clipped answers",0,1024,"kl"),
           ("Broad prompts, 256-token sensitivity",0,256,"kl"),
           ("25% covered, long answers",25,16384,"kl"),("75% covered, long answers",75,16384,"kl"),
           ("75% covered, clipped answers",75,1024,"kl"),("75% covered, 256-token sensitivity",75,256,"kl"),
           ("75% covered, smaller update",75,16384,"low"),
           ("75% covered, preservation weight 0.25",75,16384,"anchor0.25"),
           ("75% covered, preservation weight 1.0",75,16384,"anchor1.0")]
    def development_cell(name,label,seed,rows,link):
        f=results/"measures/dev"/(name+".json")
        content=results/"science_content/dev"/(name+".json")
        scores=["—"]*3
        if f.is_file():
            data=json.loads(f.read_text())["covered"]
            scores=[str(sum(all(r["checks"]) for r in data if r["task"]==group))+" / 64" for group in ("science","format","general")]
        numeric="—"
        if content.is_file():
            c=json.loads(content.read_text());numeric=f"{c['correct']} / {c['n']}"
        return f"| {label} | {seed} | {sum(r['correct'] for r in rows)} / {len(rows)} | {scores[0]} | {numeric} | {scores[1]} | {scores[2]} | [Decisions]({link}) |"
    for pair,title,conditions,references in (
        ("q3","Qwen3 coverage, length and preservation",cells,[("E0","Original student")]),
        ("q25","Qwen2.5 coverage",[("Broad prompts, long answers",0,16384,"kl"),("75% covered, long answers",75,16384,"kl")],
         [("q25-original","Original student"),("q25-teacher","Teacher")]),
    ):
        measured=[]
        for label,mix,cap,arm in conditions:
            for seed in (20261117,20261118,20261119):
                name=f"{pair}-{mix}-{cap}-{seed}-{arm}-157"
                f=arc/(name+".json")
                if f.is_file():
                    measured.append(development_cell(name,label,seed,json.loads(f.read_text()),f"arc_decisions/dev/{name}.json"))
        if measured:
            lines+=["",f"## {title} endpoints","","Each training order uses the same development items.","",
                    "| Condition | Training seed | ARC | Strict science | Correct final value | Strict JSON | Checklist | ARC items |",
                    "|---|---:|---:|---:|---:|---:|---:|---|"]
            for name,label in references:
                link=f"measures/dev/{name}.json"
                rows=json.loads((results/link).read_text())["arc"]
                lines.append(development_cell(name,label,"—",rows,link))
            lines.extend(measured)
    if (results/"report.md").exists():
        lines+=["","[Confirmation results and research report](report.md)"]
    tmp=dest.with_suffix(".tmp");tmp.write_text("\n".join(lines)+"\n");tmp.replace(dest)
