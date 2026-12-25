"""Summarize measured acquisitions, losses, seed variability and paired item intervals."""
import collections
import json
from pathlib import Path

import numpy as np

from kd.common import write_json
from studies.transfer.engine import OUT, RAW, SEEDS, PAIRS, corpus, ident
from studies.transfer.supervision import assess
from studies.transfer.run import outcomes, records


def vector(data,group):
    if group=="arc":return np.array([r['correct'] for r in data['arc']],int)
    return np.array([all(r["checks"]) for r in data["covered"] if r["task"]==group],int)


def paired_interval(values):
    values=np.asarray(values)
    r=np.random.default_rng(20261207)
    dist=np.concatenate([values[r.integers(len(values),size=(100,len(values)))].mean(axis=1) for _ in range(100)])
    return (100*np.percentile(dist,[2.5,97.5])).tolist()


def retention_components(original, anchor, control, seeds):
    """Split the accuracy contrast by whether the original student solved each item."""
    original = np.asarray(original, dtype=bool)
    anchor, control = (np.asarray(scores, dtype=int) for scores in (anchor, control))
    assert anchor.shape == control.shape == (len(seeds), len(original))
    result = dict(n=len(original), original_correct=int(original.sum()))
    for label, mask in (("retained", original), ("new", ~original)):
        a = anchor * mask
        b = control * mask
        difference = a - b
        result[label] = dict(
            anchor_minus_control_pp=float(100*difference.mean()),
            paired_item_ci=paired_interval(difference.mean(axis=0)),
            per_seed={s:dict(anchor=int(x.sum()), control=int(y.sum()))
                      for s,x,y in zip(seeds,a,b,strict=True)})
    return result


def routing_label_counts(directory, expected_items, labels):
    """Count exact routing responses on the positive-control tasks and the other held-out prompts."""
    expected = {r["id"]:r["task"] for r in expected_items}
    seen = set()
    counts = {task:collections.Counter() for task in sorted(set(expected.values()))}
    for path in sorted(directory.glob("[0-9]*.json")):
        for row in json.loads(path.read_text()):
            item, task = row["id"], row["task"]
            assert item not in seen and expected[item]==task
            seen.add(item)
            response = row["response"].strip()
            if response in labels:
                counts[task][response] += 1
    assert seen == expected.keys()
    return {task:{label:c[label] for label in sorted(labels)} for task,c in counts.items()}


def main():
    sel=json.loads((OUT/'selection.json').read_text())
    scored={p.stem:json.loads(p.read_text()) for p in (OUT/"measures/confirm").glob("*.json")}
    second=json.loads((OUT/"headroom-q25.json").read_text())
    assert all(k in scored for k in ("E0","q25-original","q25-teacher","Teacher","E1"))
    groups=collections.defaultdict(list)
    for name in scored:
        if name in ("E0","Teacher","E1","q25-teacher","q25-original"):continue
        pair,mix,cap,s,arm,step=name.split("-")
        groups[(pair,mix,cap,arm,step)].append((int(s),name))
    groups[("q3","0","16384","sft","157")].append((SEEDS[0],"E1"))
    aggregate={};per_seed={}
    for key,entries in sorted(groups.items()):
        pair,mix,cap,arm,step=key
        base="E0" if pair=="q3" else "q25-original"
        tag="/".join(key);aggregate[tag]={};per_seed[tag]={}
        for s,n in sorted(entries):per_seed[tag][s]=outcomes(n,base,"confirm")
        for task in ("science","format","general","arc","rule"):
            old=vector(scored[base],task)
            scores=np.asarray([vector(scored[n],task) for s,n in sorted(entries)])
            delta=scores-old
            aggregate[tag][task]=dict(n=len(old),seeds=len(entries),mean=100*float(scores.mean()),
                    gains_per100=100*float((delta>0).mean()),losses_per100=100*float((delta<0).mean()),
                    delta_pp=100*float(delta.mean()),item_ci=paired_interval(delta.mean(0)),
                    seed_deltas=(100*delta.mean(1)).tolist())
    from studies.transfer.science_content import coverage_interaction,numerical_transitions,physics_families,save_scores,teacher_value_agreement
    content={name:save_scores(name,"confirm") for name in scored}
    pair_difference = coverage_interaction(content,SEEDS) if second["eligible"] else None
    value_agreement = teacher_value_agreement("confirm", RAW/"generated", SEEDS)
    baseline_ids = {n:[r["id"] for r in scored["E0"][n]] for n in ("covered","arc")}
    for name,data in scored.items():
        assert all([r["id"] for r in data[n]] == ids for n,ids in baseline_ids.items()),name
    science_ids = [r["id"] for r in scored["E0"]["covered"] if r["task"]=="science"]
    number_only = {name:set(result["number_only_ids"]) for name,result in content.items()}
    def confirmation_vector(name,task):
        if task == "final_value":
            return np.array([content[name]["by_id"][i] is True for i in science_ids],int)
        if task == "number_only":
            return np.array([i in number_only[name] for i in science_ids],int)
        return vector(scored[name],task)
    comparisons={}
    def paired_differences(task,models,refs):
        return np.array([confirmation_vector(a,task)-confirmation_vector(b,task)
                         for a,b in zip(models,refs,strict=True)])
    def compare(label,models,refs,subtract=None):
        output={}
        for task in ("science","final_value","number_only","format","general","arc"):
            diff=paired_differences(task,models,refs)
            if subtract is not None:
                diff=diff-paired_differences(task,*subtract)
            output[task]=dict(delta_pp=float(100*diff.mean()),paired_item_ci=paired_interval(diff.mean(0)),
                             seed_deltas=(100*diff.mean(1)).tolist())
        comparisons[label]=output
    def models(pair,mix,cap,arm,step=157,seeds=SEEDS):
        return [ident(pair,mix,cap,s,arm)+f"-{step}" for s in seeds]
    from studies.transfer.arc_agreement import compare as letter_agreement,summarize as summarize_agreement
    teacher_arc=scored["Teacher"]["arc"]
    checkpoint_fit={}
    for name,d in scored.items():
        ref="q25-teacher" if name.startswith("q25-") else "Teacher"
        v=letter_agreement(scored[ref]["arc"],d["arc"])
        checkpoint_fit[name]=dict(**d["teacher_fit"],arc_letter_kl=float(np.mean([item[0] for item in v])),
                                  arc_top_agreement=float(np.mean([item[1] for item in v])))
    fresh_agreement=summarize_agreement(letter_agreement(teacher_arc,scored["E0"]["arc"]),
        {seed:letter_agreement(teacher_arc,scored[name]["arc"]) for seed,name in zip(SEEDS,models("q3",0,16384,"kl"))})
    from studies.transfer.arc_agreement import transition_by_teacher
    fresh_agreement["transitions_by_teacher"] = {
        str(seed):transition_by_teacher(scored["E0"]["arc"],scored[n]["arc"],teacher_arc)
        for seed,n in zip(SEEDS,models("q3",0,16384,"kl"),strict=True)}
    from studies.transfer.decision_formats import fresh_summary
    decision_formats = fresh_summary(OUT/"decision_formats", models("q3",0,16384,"kl"))
    positions = json.loads((OUT/'position_confirm'/'labels'/'summary.json').read_text())
    assert positions['n'] == 384
    broad_transitions = {}
    coverage_transitions = {}
    for pair in ("q3","q25"):
        if pair=="q25" and not second["eligible"]:
            continue
        baseline = "E0" if pair=="q3" else "q25-original"
        broad_names = models(pair,0,16384,"kl")
        compare(pair+" broad minus original",broad_names,[baseline]*len(SEEDS))
        original_values = content[baseline]["by_id"]
        broad_transitions[pair] = {seed:numerical_transitions(original_values,content[name]["by_id"])
                                   for seed,name in zip(SEEDS,broad_names,strict=True)}
        seeds=(*SEEDS,20261120,20261121) if pair=="q3" and sel["extend_seeds"] else SEEDS
        mixed,broad = (models(pair,m,16384,"kl",seeds=seeds) for m in (75,0))
        compare(pair+" coverage 75 minus 0",mixed,broad)
        coverage_transitions[pair] = {
            seed:numerical_transitions(content[b]["by_id"],content[m]["by_id"])
            for seed,b,m in zip(seeds,broad,mixed,strict=True)}
    for higher, lower in ((25,0),(75,25)):
        compare(f"q3 coverage {higher} minus {lower}", models("q3",higher,16384,"kl"), models("q3",lower,16384,"kl"))
    family_pairs = {s:(content[broad]["by_id"],content[mixed]["by_id"])
                    for s,broad,mixed in zip(SEEDS,models("q3",0,16384,"kl"),models("q3",25,16384,"kl"),strict=True)}
    families = physics_families("confirm",family_pairs)
    matched_pair = (models("q3",75,16384,"budget"),models("q3",0,16384,"budget"))
    compare("equal-token coverage 75 minus 0",*matched_pair)
    compare("coverage effect with equal tokens minus full answers",*matched_pair,
            subtract=(models("q3",75,16384,"kl"),models("q3",0,16384,"kl")))
    matched_transitions = {
        s:numerical_transitions(content[broad]["by_id"],content[mixed]["by_id"])
        for s,mixed,broad in zip(SEEDS,*matched_pair,strict=True)}
    cap_transitions = {}
    for mix in (0,75):
        long,short = (models("q3",mix,cap,"kl") for cap in (16384,1024))
        compare(f"length 16384 minus 1024 at {mix}%",long,short)
        cap_transitions[mix] = {s:numerical_transitions(content[a]["by_id"],content[b]["by_id"])
                                for s,a,b in zip(SEEDS,long,short,strict=True)}
        compare(f"single-seed sensitivity 256 minus 16384 at {mix}%",
                models("q3",mix,256,"kl",seeds=SEEDS[:1]),models("q3",mix,16384,"kl",seeds=SEEDS[:1]))
    compare("clipping effect at 75% minus clipping effect at 0%",
            models("q3",75,1024,"kl"),models("q3",75,16384,"kl"),
            subtract=(models("q3",0,1024,"kl"),models("q3",0,16384,"kl")))
    sampled_mixed = models("q3",75,16384,"sft")
    verified_mixed = models("q3",75,16384,"verified")
    compare("verified minus sampled SFT targets at 75%",verified_mixed,sampled_mixed)
    verified_transitions = {
        seed:numerical_transitions(content[sampled]["by_id"],content[verified]["by_id"])
        for seed,sampled,verified in zip(SEEDS,sampled_mixed,verified_mixed,strict=True)}
    sampled_broad = ["E1", *models("q3",0,16384,"sft")[1:]]
    compare("sampled SFT coverage 75 minus 0",sampled_mixed,sampled_broad)
    for mix,hard in ((0,sampled_broad),(75,sampled_mixed)):
        compare(f"sampled SFT minus soft KL at {mix}%",hard,models("q3",mix,16384,"kl"))
    for mix in sel["length_cells"]:
        compare(f"equal-token full-context minus clipped at {mix}%", models("q3",mix,16384,"tokenmatch"), models("q3",mix,1024,"kl"))
        compare(f"on-policy length 16384 minus 1024 at {mix}%",models("q3",mix,16384,"online"),models("q3",mix,1024,"online"))
    decode_2048 = {}
    for name,d in scored.items():
        by_task = {}
        for task in ("science","format","general"):
            rows = [r for r in d["covered"] if r["task"]==task]
            short = np.array([all(r["checks2048"]) for r in rows],int)
            long = np.array([all(r["checks"]) for r in rows],int)
            diff = short-long
            by_task[task] = dict(n=len(rows),short_correct=int(short.sum()),long_correct=int(long.sum()),
                                 short_minus_long_pp=float(100*diff.mean()),paired_item_ci=paired_interval(diff))
        decode_2048[name] = by_task
    content_selected={group:models("q3",75,16384,choice["arm"],choice["step"]) for group,choice in sel["content_selected"].items()}
    compare("content-matched anchor minus smaller update",content_selected["anchor"],content_selected["update"])
    a,u=sel["selected"]["anchor"],sel["selected"]["update"]
    compare("selected anchor minus selected smaller update",models("q3",75,16384,a["arm"],a["step"]),models("q3",75,16384,u["arm"],u["step"]))
    preservation = {}
    for criterion, choices in (("strict",sel["selected"]),("final_value",sel["content_selected"])):
        selected = {arm:models("q3",75,16384,c["arm"],c["step"]) for arm,c in choices.items()}
        preservation[criterion] = {}
        for task in ("final_value","general","arc"):
            anchor,control = ([confirmation_vector(n,task) for n in selected[arm]] for arm in ("anchor","update"))
            preservation[criterion][task] = retention_components(confirmation_vector("E0",task),anchor,control,SEEDS)
    content_parts = preservation["final_value"]["final_value"]
    new_physics = content_parts["new"]
    content_acq = {label:100*float(np.mean([row[arm] for row in new_physics["per_seed"].values()]))/content_parts["n"]
                   for label,arm in (("anchor","anchor"),("update","control"))}
    content_acq["within_two_points"]=abs(content_acq["anchor"]-content_acq["update"])<=2
    content_acq["components"] = content_parts
    diagnostics={}
    for f in (OUT/"diagnostics").glob("*.json"):
        d=json.loads(f.read_text());v=d["heldout"];arc=d["arc"]
        diagnostics[f.stem]=dict(token_kl=sum(r['sum_kl'] for r in v)/sum(r['tokens'] for r in v),
                    decision_kl=float(np.mean([r["decision_kl"] for r in arc])),
                    content_accuracy=float(np.mean([r["correct"] for r in arc])))
    bank_stats={}
    for pair in PAIRS:
        bank_stats[pair]={}
        for kind,n in (("broad",5000),("tasks",3750)):
            data=corpus(pair,kind,n)
            lengths=[len(r["completion_ids"]) for r in data]
            stats=dict(examples=n,tokens=sum(lengths),median_tokens=float(np.median(lengths)),
                       past1024=sum(max(0,x-1024) for x in lengths),capped=sum(r["truncated"] for r in data))
            if kind=="tasks":
                quality=assess(pair)
                stats["verified_sampled_teacher_accuracy"]=quality["strict_success"]
                stats["by_task"]=quality["groups"]
            bank_stats[pair][kind]=stats
    ifeval={}
    for model,tag in (("E0","E0"),("E2",ident("q3",0,16384,SEEDS[0],"kl")+"-157")):
        archived=json.loads((Path("results")/model/"metrics.json").read_text())
        ifeval[tag]=dict(strict_instruction=archived["ifeval_strict_instruction_accuracy"],
                         strict_prompt=archived["ifeval_strict_prompt_accuracy"],capped=archived["ifeval_truncated"])
    for file in (OUT/"ifeval").glob("*.json"):
        data=json.loads(file.read_text())
        hits=[v for r in data for v in r["inst_level_strict_acc"]]
        ifeval[file.stem]=dict(strict_instruction=float(np.mean(hits)),strict_prompt=float(np.mean([r["prompt_level_strict_acc"] for r in data])),
                               capped=sum(r["truncated"] for r in data))
    ifeval_seeds = json.loads((OUT/"replications/ifeval.json").read_text())
    from studies.transfer.ifeval_replications import ceiling_report
    ceiling_effects = ceiling_report(require_all=True)
    budget_hist=[]
    matched_supervision={}
    for seed in SEEDS:
        a,b=[json.loads((OUT/'training'/(ident("q3",mix,16384,seed,"budget")+".json")).read_text()) for mix in (0,75)]
        assert [r["tokens"] for r in a["history"]]==[r["tokens"] for r in b["history"]]
        budget_hist.append(sum(r["tokens"] for r in a["history"]))
        matched_supervision[seed] = {}
        for mix,run in ((0,a),(75,b)):
            history = run["history"]
            assert all(0<=r["task_tokens"]<=r["tokens"]<=r["context_completion_tokens"] for r in history)
            matched_supervision[seed][str(mix)] = {
                "scored":sum(r["tokens"] for r in history),
                "context":sum(r["context_completion_tokens"] for r in history),
                "covered":sum(r["task_tokens"] for r in history)}
    ledger=json.loads(Path("logs/transfer/jobs.json").read_text())
    finished={k:v for k,v in ledger.items() if v["status"]=="complete" and v.get("gpus")}
    gpu_hours=sum((v["ended"]-v["started"])*len(v["gpus"])/3600 for v in finished.values())
    extra_seed_times = {}
    if sel["extend_seeds"]:
        for seed in (20261120,20261121):
            extra_seed_times[seed] = {}
            for mix in (0,75):
                name = ident("q3",mix,16384,seed,"kl")
                train,score = finished["train-"+name],finished["score-confirm-"+name+"-157"]
                train_minutes,score_minutes = ((j["ended"]-j["started"])/60 for j in (train,score))
                extra_seed_times[seed][mix] = dict(
                    training_minutes=train_minutes, evaluation_minutes=score_minutes,
                    allocated_gpu_hours=(train_minutes*len(train["gpus"])+score_minutes*len(score["gpus"]))/60)
    replication_hours=sum(json.loads((RAW/f"broad-{s}/runs/E2/summary.json").read_text())["allocated_gpu_hours"] for s in SEEDS[1:])
    aux_log=Path("logs/transfer/early-ifeval-jobs.json")
    early_ifeval=json.loads(aux_log.read_text()) if aux_log.is_file() else {}
    spare_log=Path("logs/transfer/spare-ifeval-attempts.json")
    spare_ifeval=json.loads(spare_log.read_text()) if spare_log.is_file() else []
    spare_hours=sum((r['ended']-r['started'])*len(r['gpus'])/3600 for r in spare_ifeval if 'ended' in r)
    fit_log = Path("logs/transfer/handoff-teacher-fit-attempts.json")
    fit_attempts = json.loads(fit_log.read_text()) if fit_log.is_file() else []
    fit_hours = sum((r["ended"]-r["started"])*len(r["gpus"])/3600 for r in fit_attempts if "ended" in r)
    early_ifeval_hours=sum((r["ended"]-r["started"])*len(r["gpus"])/3600 for r in early_ifeval.values()
                           if r["status"]=="complete")
    timed_training={}
    for f in (OUT/"training").glob("*.json"):
        run=json.loads(f.read_text())
        timed_training[f.stem]=run["seconds"]*len(run["gpus"])/3600
    preservation_resources = {}
    for arm in ("kl", "low", "anchor0.25", "anchor1.0"):
        costs = preservation_resources[arm] = {}
        for seed in SEEDS:
            name = ident("q3",75,16384,seed,arm)
            run = json.loads((OUT/"training"/(name+".json")).read_text())
            cumulative = {}
            extra = 0
            for row in run["history"]:
                extra += row["anchor_tokens"]
                if row["step"] in (32,80,157):
                    cumulative[row["step"]] = extra
            costs[seed] = dict(anchor_tokens=cumulative, full_run_gpu_hours=timed_training[name])
    comp={}
    for which,val in sel["selected"].items():
        amounts=[]
        for name in models("q3",75,16384,val["arm"],val["step"]):
            metrics=outcomes(name,"E0","confirm")
            amounts.append(100*sum(metrics[t]["gained"] for t in ("science","format"))/
                           sum(metrics[t]["n"] for t in ("science","format")))
        comp[which]=float(np.mean(amounts))
    comp["observed_within_two_points"]=abs(comp["anchor"]-comp["update"])<=2
    from studies.transfer.tasks import control
    rule_name = ident("q3",0,16384,SEEDS[0],"rule")+"-32"
    routing_labels = {r["gold"] for r in control("confirm",32)}
    routing = {name:routing_label_counts(RAW/"generated"/"confirm"/name,scored[name]["covered"],routing_labels)
               for name in ("E0",rule_name)}
    write_json(OUT/"schedule.json",dict(jobs=finished,allocated_successful_gpu_hours=gpu_hours,
                additional_paired_seed_timings=extra_seed_times,
                separately_launched_replication_training_gpu_hours=replication_hours,
                early_ifeval=early_ifeval,early_ifeval_gpu_hours=early_ifeval_hours,
                spare_ifeval_attempts=spare_ifeval,spare_ifeval_gpu_hours=spare_hours,
                handoff_teacher_fit_attempts=fit_attempts,handoff_teacher_fit_gpu_hours=fit_hours,
                timed_training_gpu_hours_by_run=timed_training))
    wording_file = OUT/"wording/summary.json"
    wording = json.loads(wording_file.read_text()) if wording_file.is_file() else None
    write_json(OUT/"estimates.json",dict(selection=sel,per_seed=per_seed,aggregate=aggregate,bank_stats=bank_stats,
                                         confirmed_acquisition=comp,confirmed_content_acquisition=content_acq,
                                         preservation_retention=preservation,
                                         second_pair_gate=second,decision_formats=decision_formats,fresh_arc_agreement=fresh_agreement,checkpoint_teacher_fit=checkpoint_fit,
                                         science_content={n:{k:v for k,v in x.items() if k not in ("by_id","number_only_ids")} for n,x in content.items()},
                                         ifeval=ifeval,ifeval_seed_replication=ifeval_seeds,ifeval_ceiling_effects=ceiling_effects,
                                         decode_2048=decode_2048,matched_token_counts=budget_hist,
                                         matched_supervision=matched_supervision,preservation_resources=preservation_resources,
                                         paired_comparisons=comparisons,physics_families_25_minus_broad=families,
                                         physics_coverage_interaction=pair_difference,
                                         teacher_value_agreement=value_agreement,broad_physics_transitions=broad_transitions,
                                         full_answer_coverage_physics_transitions=coverage_transitions,
                                         verified_target_physics_transitions=verified_transitions,
                                         physics_training_cap_transitions=cap_transitions,
                                         equal_token_coverage_physics_transitions=matched_transitions,
                                         confirmed_identifier_bias=positions,paired_teacher_wording=wording,
                                         routing_label_counts=routing,diagnostics=diagnostics))
    lines=["# Acquisition and retention after continued distillation","",
           "Confirmation comparisons use paired items and paired training seeds. Intervals below resample items while conditioning on these seeds. Individual seed effects and gains and losses per 100 are in estimates.json.","",
           "For the descriptive training-cap interaction, clipping subtracts the 16,384-token training result from the 1,024-token result. The interaction subtracts that change at 0% coverage from the change at 75% on the same items and three training orders.","",
           "The supervision comparison subtracts the full-answer coverage effect from the equal-token coverage effect within the original three orders. Both effects compare 75% coverage with broad-only training on the same questions. It was specified before the equal-token checkpoints finished training.","",
           "| Comparison (first minus second) | Strict science | Final numerical value | JSON compliance | Untrained checklist | Fresh ARC |",
           "|---|---:|---:|---:|---:|---:|"]
    for label,metrics in comparisons.items():
        def cell(k):
            x=metrics[k];lo,hi=x["paired_item_ci"]
            return f"{x['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"
        lines.append("| "+label+" | "+" | ".join(map(cell,("science","final_value","format","general","arc")))+" |")
    lines += ["","## Supervised positions in the equal-token controls","",
              "The two mixtures contributed the same number of scored positions at each paired update. "
              "Every answer prefix remained available as context. Covered positions are supervised physics or JSON tokens. "
              "The final two columns count correct final values on the same fresh physics questions.","",
              "| Training order | Coverage | Scored positions | Available answer positions | Scored share | Covered positions | Correct, equal tokens | Correct, full answers |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for seed,cells in matched_supervision.items():
        for mix,v in cells.items():
            matched,full = (content[ident("q3",int(mix),16384,seed,arm)+"-157"] for arm in ("budget","kl"))
            lines.append(f"| {seed} | {mix}% | {v['scored']:,} | {v['context']:,} | "
                         f"{100*v['scored']/v['context']:.2f}% | {v['covered']:,} | "
                         f"{matched['correct']}/{matched['n']} | {full['correct']}/{full['n']} |")
    changes = collections.Counter()
    for transitions in matched_transitions.values():
        changes.update(transitions)
    mixed_ce,broad_ce = (
        np.mean([checkpoint_fit[name]["covered"]["ce_nats"] for name in names]) for names in matched_pair)
    lines += ["", f"At equal supervision, replacing 75% of broad prompts changed covered development "
              f"teacher-answer cross-entropy from {broad_ce:.4f} to {mixed_ce:.4f} nats per token. "
              f"On fresh physics items, {changes['correct_to_wrong']} "
              f"correct seed–question responses became wrong values and {changes['correct_to_unresolved']} became unresolved. "
              f"New successes replaced {changes['wrong_to_correct']} wrong values and "
              f"{changes['unresolved_to_correct']} unresolved answers."]
    lines += ["","## Numerical format and numerical accuracy","",
              "These comparisons replace 75% of broad prompts with covered tasks. Format counts every bare numeric response. "
              "Final-value accuracy accepts a correct explicit terminal claim. Strict success requires the requested form and the correct value.","",
              "| Model pair | Number alone | Correct final value | Strict success |",
              "|---|---:|---:|---:|"]
    for pair in ("q3","q25"):
        label = pair+" coverage 75 minus 0"
        if label in comparisons:
            cells = []
            for metric in ("number_only","final_value","science"):
                v = comparisons[label][metric]
                lo,hi = v["paired_item_ci"]
                cells.append(f"{v['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
            lines.append("| " + " | ".join([pair,*cells]) + " |")
    if pair_difference:
        lo,hi = pair_difference["paired_item_ci95"]
        lines += ["",f"On the same {pair_difference['n']} physics questions and original three training orders, "
                  f"the 75%-minus-broad change in final-value accuracy was "
                  f"{pair_difference['difference_pp']:+.2f} points [{lo:+.2f}, {hi:+.2f}] for Qwen3 relative to Qwen2.5."]
    lines += ["","Counts below pair 75% coverage with broad-only training on the same 192 fresh physics problems "
              "at full answer length. Every row lists changes from the broad student to the mixed student.","",
              "| Pair | Order | Wrong to correct | Unresolved to correct | Correct to wrong | Correct to unresolved |",
              "|---|---:|---:|---:|---:|---:|"]
    for pair,by_seed in coverage_transitions.items():
        for seed,v in by_seed.items():
            lines.append(f"| {pair} | {seed} | {v['wrong_to_correct']} | {v['unresolved_to_correct']} | "
                         f"{v['correct_to_wrong']} | {v['correct_to_unresolved']} |")
    lines += ["","For the three original orders, these counts compare the student's explicit final value "
              "with its own teacher's value on the same question. An unresolved answer contributes zero matches.","",
              "| Pair | Coverage | Matching values by seed | Of which teacher correct | Of which teacher wrong |",
              "|---|---:|---|---|---|"]
    for pair,cells in value_agreement.items():
        for mix,orders in cells.items():
            counts = [", ".join(str(orders[str(s)][key]) for s in SEEDS)
                      for key in ("matching","matching_correct","matching_wrong")]
            lines.append("| " + " | ".join([pair,mix+"%",*counts]) + " |")
    lines += ["", "## Final numerical answers by physics scenario", "",
              "Each entry gives correct final values under broad-only and 25% coverage for the same questions and training order. "
              "This secondary breakdown was added after observing development results. The estimates file includes unresolved answers and individual gains and losses.", "",
              "| Scenario | Questions | Seed 1, broad → 25% | Seed 2, broad → 25% | Seed 3, broad → 25% |",
              "|---|---:|---:|---:|---:|"]
    for family,subset in families.items():
        cells = [f"{v['broad_correct']} → {v['covered_correct']}" for v in subset['per_seed'].values()]
        lines.append("| " + " | ".join([family,str(subset['n']),*cells]) + " |")
    lines += ["", "## Retention of original successes after preservation training", "",
              "Each row compares the development-selected anchor with its update-size control. "
              "The two differences sum to the total accuracy difference. Both use all questions as the denominator "
              "and resample whole questions with the three training orders paired. Per-seed counts are in estimates.json.", "",
              "| Selection outcome | Task | Original correct | Additional original successes retained per 100 | Additional new successes per 100 |",
              "|---|---|---:|---:|---:|"]
    for criterion,label in (("strict","Strict covered tasks"),("final_value","Final numerical value")):
        for task,title in (("final_value","Physics final value"),("general","Checklist"),("arc","ARC")):
            v = preservation[criterion][task]
            parts = [f"{v[k]['anchor_minus_control_pp']:+.2f} [{v[k]['paired_item_ci'][0]:+.2f}, {v[k]['paired_item_ci'][1]:+.2f}]"
                     for k in ("retained","new")]
            lines.append(f"| {label} | {title} | {v['original_correct']}/{v['n']} | " + " | ".join(parts) + " |")
    lines += ["", "Development acquisition and checklist losses are fractions of all items in their respective tasks. "
              "The selection record gives the target and candidate rankings for both criteria. [Selection record](selection.json)", "",
              "| Development criterion | Selected anchor weight and update | Selected control and update |",
              "|---|---|---|"]
    for label,key in (("Strict covered tasks","selected"),("Final numerical value","content_selected")):
        anchor,control = sel[key]["anchor"],sel[key]["update"]
        rate = {"low":"Lower rate","kl":"Standard rate"}[control["arm"]]
        lines.append(f"| {label} | {anchor['arm'].removeprefix('anchor')} at {anchor['step']} | {rate} at {control['step']} |")
    lines+=["","[Paired first-seed training-length measurements on the archived ARC and validation samples](length/first_seed.md)"]
    lines+=["","## Choice probabilities and decisions on fresh ARC","",
            "The prospective test on the 384 confirmation questions uses the three fixed long-answer, broad-prompt "
            "seeds. KL is conditional on the allowed letters. Each number below compares the distilled student with "
            "its initializer, averaged over the three seeds.",""]
    for metric,units in (("kl_difference","nats of teacher-to-student KL"),("agreement_difference_pp","points of top-choice agreement"),
                         ("accuracy_difference_pp","points of ground-truth accuracy")):
        v=fresh_agreement["changes"][metric];lo,hi=v["item_ci95"]
        lines.append(f"- {v['mean']:+.4f} {units} (95% paired item interval {lo:+.4f} to {hi:+.4f}).")
    formats = decision_formats["off_policy_minus_original"]
    lines += ["", "On the same 384 confirmation questions, the three broad-prompt training seeds showed the following "
              "mean changes relative to the original student. The letter and option-text procedures differ in both "
              "prompt wording and scoring.", "",
              "| Decision measure | Change | Conditional 95% item interval |", "|---|---:|---:|"]
    for key,label in (("letter_accuracy_pp","Letter accuracy (points)"),("text_accuracy_pp","Displayed option-text accuracy (points)"),
                      ("letter_minus_text_pp","Letter effect minus option-text effect (points)"),("decision_kl","Full decision KL (nats)"),
                      ("mass_kl","KL for letter versus other token (nats)"),("weighted_letter_kl","Within-letter contribution (nats)"),
                      ("weighted_other_kl","Within-other-token contribution (nats)"),("letter_mass_pp","Probability on valid letters (points)")):
        result = formats[key]
        lo, hi = result["paired_item_ci95"]
        lines.append(f"| {label} | {result['mean']:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    lines += ['', '## Early high-coverage checkpoints under independently reordered option labels', '',
              'The following paired changes compare the three fixed 32-update checkpoints with the original student on 384 fresh ARC questions. Each question receives equal weight over its presentations. The smaller-rate comparator is the fixed first seed. [Per-checkpoint estimates](position_confirm/labels/summary.json)', '',
              '| Measure | Change, percentage points | Paired 95% item interval |','|---|---:|---:|']
    for key,label in [('A_away_selected_A','Chose A when A was away from first'),('A_away_selected_first','Chose first when A was away from first'),
                      ('A_away_accuracy','Accuracy when A was away from first'),('full_cross_accuracy','Accuracy over the full crossing')]:
        value = positions['three_standard_minus_original'][key]
        lo,hi = value['paired_question_ci95']
        lines.append(f"| {label} | {value['delta_pp']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
    if wording:
        lines += ["","## Exploratory Qwen2.5 teacher wording test","",
                  "The same 64 development and 192 fresh physics problems were each answered with both final "
                  "instructions. The test holds the question stem, gold value, teacher and generation limit fixed. "
                  "[Paired results, response lengths and unchanged companions](wording/results.md)","",
                  f"The successful paired-wording invocation occupied one GPU for "
                  f"{wording['current_invocation_seconds']/60:.1f} minutes from model loading through scoring. "
                  + ("The scheduler ledger includes this job."
                     if "exploratory-q25-physics-wording" in finished else
                     "This additional run was launched separately after the original schedule was frozen.")]
    lines+=["","## Archived-checkpoint diagnostics","","| Model | Held-out teacher-prefix KL | ARC decision KL | Option-text accuracy |","|---|---:|---:|---:|"]
    for name,x in sorted(diagnostics.items()):
        lines.append(f"| {name} | {x['token_kl']:.4f} | {x['decision_kl']:.4f} | {100*x['content_accuracy']:.2f}% |")
    lines+=["","The three-seed comparison on the original 400 ARC questions gives teacher-answer cross-entropy, "
            "questions gained and questions lost for each seed. [Replication results](replications/summary.md) "
            "[Teacher agreement at the letter decision](replications/arc_agreement.md)"]
    lines+=["", "The archived three-seed analysis compares both answer formats on the original questions. "
            "[Decision-format estimates](replications/decision_formats.md) · [Paired figure](replications/decision_formats.pdf)"]
    lines+=["","Every confirmation checkpoint also has a teacher-answer cross-entropy estimate on 128 "
            "covered development prompts, scored on the decoded and re-tokenized greedy responses of its own teacher. "
            "Qwen3 checkpoints also use the originally saved sampled answer tokens for 200 broad validation prompts. "
            "The checkpoint_teacher_fit entries in estimates.json report both likelihood and fresh ARC agreement."]
    lines+=["","The following rows separate physics and JSON likelihood on the same development teacher answers. "
            "Each difference subtracts the broad checkpoint from its paired 75% checkpoint. "
            "Cross-entropy is in nats per teacher token. Lower values mean higher likelihood.","",
            "| Pair | Teacher answers | Tokens | Seed 20261117 | Seed 20261118 | Seed 20261119 |",
            "|---|---|---:|---:|---:|---:|"]
    for pair in ("q3","q25"):
        broad = [checkpoint_fit[n]["by_task"] for n in models(pair,0,16384,"kl")]
        mixed = [checkpoint_fit[n]["by_task"] for n in models(pair,75,16384,"kl")]
        for task,label in (("science","Physics"),("format","JSON")):
            tokens = {row[task]["tokens"] for row in [*broad,*mixed]}
            assert len(tokens) == 1
            differences = [b[task]["ce_nats"]-a[task]["ce_nats"] for a,b in zip(broad,mixed,strict=True)]
            lines.append(f"| {pair} | {label} | {tokens.pop():,} | "
                         + " | ".join(f"{v:+.5f}" for v in differences) + " |")
    lines+=["","## Positive control and teacher advantage",""]
    for name in ("E0",rule_name):
        v=vector(scored[name],"rule")
        lines.append(f"- {name} produced the assigned routing label on {int(v.sum())} of {len(v)} new instances.")
    lines += ["","A post hoc count checked whether responses to unrelated prompts also consisted entirely of "
              "one of the four routing labels. Counts include exact case-sensitive matches after trimming whitespace.","",
              "| Held-out task | Original student | Routing checkpoint |","|---|---:|---:|"]
    for task in ("science","format","general"):
        total = len(vector(scored["E0"],task))
        a,b = (sum(routing[name][task].values()) for name in ("E0",rule_name))
        lines.append(f"| {task} | {a}/{total} | {b}/{total} |")
    for teacher,base in (("Teacher","E0"),("q25-teacher","q25-original")):
        gap=outcomes(teacher,base,"dev")
        lines.append(f"- {teacher} minus {base} on development was "
                     f"{100*(gap['science']['delta']+gap['format']['delta'])/2:+.2f} points on the covered tasks "
                     f"and {100*gap['arc']['delta']:+.2f} on fresh ARC.")
    if not second["eligible"]:
        lines.append("- The Qwen2.5 teacher missed the prospective headroom criterion. "
                     "Its training contrast was ineligible. Only its baseline measurements are reported.")
    lines+=["","## Numerical content on confirmation","",
            "Strict science success requires the requested number alone. The secondary scorer accepts a single "
            "explicit number in the final answer line. Unresolved responses have no unambiguous value under this "
            "rule. It was developed after inspecting the primary teacher's development outputs.","",
            "| Model | Exact format and value | Correct final value | Wrong final value | Unresolved |",
            "|---|---:|---:|---:|---:|"]
    for n in ("Teacher","E0","q25-teacher","q25-original",*models("q3",0,16384,"kl"),*models("q3",75,16384,"kl"),
              *models("q3",75,16384,"sft"),*models("q3",75,16384,"verified")):
        c=content[n]; exact=int(vector(scored[n],"science").sum())
        lines.append(f"| {n} | {exact}/{c['n']} | {c['correct']} | {c['wrong']} | {c['unresolved']} |")
    lines+=["","The verified-target SFT control replaces the sampled responses on covered prompts with exact "
            "reference answers. It changes response length as well as correctness. The other 1,250 broad "
            "training responses, update count, prompt order and optimizer settings are paired by seed. "
            "When the teacher or the selected acquisition target is at the strict-score floor, any claim "
            "about retaining capabilities while learning from a superior teacher requires a separate endpoint with measured headroom."]
    switches = collections.Counter()
    for row in verified_transitions.values():
        switches.update(row)
    lines += ["", f"In a post hoc count across the three orders, verified targets converted "
              f"{switches['wrong_to_correct']} wrong and {switches['unresolved_to_correct']} unresolved physics "
              f"answers into correct values. Of the values correct under sampled targets, "
              f"{switches['correct_to_wrong']} became explicitly wrong and {switches['correct_to_unresolved']} "
              "became unresolved. Each observation is a paired seed and question."]
    lines += ["",f"The secondary development selection matched on newly correct final numeric values. On confirmation "
              f"the selected anchor acquired {content_acq['anchor']:.2f} per 100 science items and the update-size "
              f"control acquired {content_acq['update']:.2f}. The paired difference was "
              f"{new_physics['anchor_minus_control_pp']:+.2f} points [{new_physics['paired_item_ci'][0]:+.2f}, "
              f"{new_physics['paired_item_ci'][1]:+.2f}]. The two-point criterion on the observed difference was "
              f"{'met' if content_acq['within_two_points'] else 'missed'}. Previously unresolved answers were counted "
              "as unsuccessful for this score."]
    for pair,rows in broad_transitions.items():
        total = collections.Counter()
        for row in rows.values():
            total.update(row)
        lines += ["", f"For {pair}, broad-only training made {total['wrong_to_correct']} previously wrong "
                  f"numerical answers correct and resolved another {total['unresolved_to_correct']} correctly. "
                  f"Of the previously correct answers, {total['correct_to_wrong']} became wrong and "
                  f"{total['correct_to_unresolved']} became unresolved. Counts are seed--question pairs "
                  "across the original three training orders."]
    lines += ["","In a post hoc breakdown of training length, each count compares the paired 16,384-trained "
              "and 1,024-trained students on the same physics problem. Both used a 16,384-token generation ceiling.",
              "","| Prompt coverage | Wrong to correct | Unresolved to correct | Correct to wrong | Correct to unresolved |",
              "|---|---:|---:|---:|---:|"]
    for mix,rows in cap_transitions.items():
        total = collections.Counter()
        for row in rows.values():
            total.update(row)
        lines.append(f"| {mix}% | {total['wrong_to_correct']} | {total['unresolved_to_correct']} | "
                     f"{total['correct_to_wrong']} | {total['correct_to_unresolved']} |")
    blind=json.loads((OUT/"blind_automated.json").read_text())
    lines+=["","## Blinded ARC answers","",
            f"The independent automated judge passed {100*blind['calibration']:.1f}% of {blind['calibration_n']} calibration items. "
            f"{blind['exact_unique']} of {blind['unique']} distinct question/answer pairs were exact option matches.",
            ("The automated counts include calibrated judge decisions on answers without an exact option match."
             if blind["calibration"]>=.90 else "Calibration fell below 90%. This table includes exact option matches only. Other responses are unresolved."),"",
            "| Model | Correct | Incorrect | Unresolved |","|---|---:|---:|---:|"]
    permitted=blind["models"] if blind["calibration"]>=.90 else blind["exact_models"]
    for n,answers in sorted(permitted.items()):
        tally=collections.Counter(answers.values())
        lines.append(f"| {n} | {tally['correct']} | {tally['incorrect']} | {tally['ambiguous']} |")
    review=OUT/"blind_arc.json"
    if review.exists():
        lines+=["","Codex scored model-anonymous answers separately. Answer content determined the grade, including explicit self-corrections. The grades were locked before revealing model identities. [Adjudication record](blind_review.json)","","| Model | Correct | Incorrect | Unresolved |",
                "|---|---:|---:|---:|"]
        for n,answers in sorted(json.loads(review.read_text()).items()):
            tally=collections.Counter(answers.values())
            lines.append(f"| {n} | {tally['correct']} | {tally['incorrect']} | {tally['ambiguous']} |")
    lines+=["","## Sampled supervision","",
            "| Pair | Prompt bank | Training examples | Response tokens | Median | Capped | Teacher exact task success |","|---|---|---:|---:|---:|---:|---:|"]
    for pair,by_kind in bank_stats.items():
        for kind,x in by_kind.items():
            verified=f"{100*x['verified_sampled_teacher_accuracy']:.2f}%" if kind=="tasks" else "—"
            lines.append(f"| {pair} | {kind} | {x['examples']} | {x['tokens']} | {x['median_tokens']:.1f} | {x['capped']} | {verified} |")
    lines += ["", "On the same physics prompts, the requested response was a number alone.", "",
              "| Teacher | Physics prompts | Number alone | Correct terminal value | Both |",
              "|---|---:|---:|---:|---:|"]
    for pair,by_kind in bank_stats.items():
        v = by_kind["tasks"]["by_task"]["science"]
        lines.append(f"| {pair} | {v['n']:,} | {v['number_only']:,} | {v.get('value_correct',0):,} | {v['strict_correct']:,} |")
    lines+=["","## IFEval replications and decoding ceilings","",
            "| Checkpoint | Strict instructions | Strict prompts | Capped / 541 |","|---|---:|---:|---:|"]
    for name,x in sorted(ifeval.items()):
        lines.append(f"| {name} | {100*x['strict_instruction']:.2f}% | {100*x['strict_prompt']:.2f}% | {x['capped']} |")
    ins = ifeval_seeds["seed_mean"]["strict_instructions"]
    lo,hi = ins["delta_ci95"]
    lines += ["", f"Across the three broad off-policy seeds the mean strict instruction change was {ins['delta_pp']:+.2f} "
              f"points (95% paired prompt interval {lo:+.2f} to {hi:+.2f}). [Gains, losses and prompt-level results](replications/ifeval.md)"]
    lines += ["", "The first-seed IFEval analysis pairs both generation ceilings on every requirement, "
              "and measures the interaction between training and generation caps at each coverage level. "
              "[Paired IFEval ceiling effects](length/ifeval_ceilings.md)",
              "", "The decode_2048 table in estimates.json gives covered-task and checklist scores at both "
              "generation ceilings for every confirmation checkpoint. It pairs each 2,048-token prefix with its "
              "full greedy output and reports a question interval for their difference."]
    lines += ["", "## Cost of the preservation comparison", "",
              "The three columns of token counts give cumulative supervised tokens on original-student answers. "
              "GPU-hours cover 157 updates and checkpoint writes, excluding model loading and evaluation.", "",
              "| Training arm | Seed | Update 32 | Update 80 | Update 157 | GPU-hours |",
              "|---|---:|---:|---:|---:|---:|"]
    for arm,costs in preservation_resources.items():
        for seed,cost in costs.items():
            counts = [cost["anchor_tokens"][step] for step in (32,80,157)]
            lines.append(f"| {arm} | {seed} | {counts[0]:,} | {counts[1]:,} | {counts[2]:,} | {cost['full_run_gpu_hours']:.2f} |")
    if extra_seed_times:
        lines += ["","## Time for an additional paired training order","",
                  "Each full-answer run used two RTX 3090s for training and one for fresh evaluation. "
                  "Minutes run from worker launch through exit, including loading and checkpoint writes. "
                  "GPU-hours sum allocations across both stages. Wall time depends on how jobs overlap.","",
                  "| Training order | Coverage | Training minutes | Evaluation minutes | Allocated GPU-hours |",
                  "|---|---:|---:|---:|---:|"]
        for seed,cells in extra_seed_times.items():
            for mix,cost in cells.items():
                lines.append(f"| {seed} | {mix}% | {cost['training_minutes']:.1f} | "
                             f"{cost['evaluation_minutes']:.1f} | {cost['allocated_gpu_hours']:.2f} |")
    lines+=["","## Interpretation and resource use","",
            f"The selected anchor acquired {comp['anchor']:.2f} covered successes per 100 confirmation items. The selected update-size control acquired {comp['update']:.2f}. The observed two-point matching criterion was {'met' if comp['observed_within_two_points'] else 'missed'}.",
            "The paired item intervals are conditional on the sampled checkpoints, the fixed tasks and their templates. The two model pairs share Qwen lineage. Prior IFEval prompts were already used in the earlier study.",
            f"Preselection archival IFEval jobs used {early_ifeval_hours:.2f} GPU-hours in the main IFEval worker and "
            f"{spare_hours:.2f} GPU-hours across the resumable spare-card attempts.",
            f"Fixed teacher-answer likelihood measurements on a spare card during IFEval handoffs occupied "
            f"{fit_hours:.2f} GPU-hours including model loading. Their cached scores enter the confirmation report.",
            f"Successful scheduler-managed GPU jobs occupied {gpu_hours:.2f} allocated GPU-hours through this analysis. The two independently launched seed replication training loops used another {replication_hours:.2f} GPU-hours, excluding their loading, validation and export.",
            f"The training and checkpoint-writing loops recorded for the additional experimental arms totaled "
            f"{sum(timed_training.values()):.2f} GPU-hours. This includes the early routing control and first short-cap "
            "run. These job-based measures can overlap on the same physical device and should not be added together.",
            "Per-seed estimates, absolute gains and losses, 2,048-token checks, calibration records and the scheduler ledger accompany this table."]
    from studies.transfer.plot import draw,draw_coverage_banks,draw_physics_format,draw_preservation
    dev_snapshot = OUT/"development_snapshot.json"
    if dev_snapshot.is_file():
        development = json.loads(dev_snapshot.read_text())["numerical_coverage"]["25"]["physics_families"]
        draw_coverage_banks(development,families,OUT/"coverage_banks.pdf")
        lines += ["","[Physics coverage effects by scenario on development and confirmation](coverage_banks.pdf)"]
    draw_preservation(preservation["final_value"],
                      comparisons["content-matched anchor minus smaller update"],OUT/"preservation_confirmation.pdf")
    if wording:
        draw_physics_format(comparisons,wording,OUT/"physics_format.pdf")
        lines += ["","[Number-only responses and correct values on the same fresh physics questions](physics_format.pdf)"]
    draw(comparisons,OUT/"confirmation_results.png")
    lines+=["","![Paired accuracy differences on covered and untrained tasks](confirmation_results.png)","",
            "Points show first-condition minus second-condition accuracy. Bars give 95% paired item intervals. "
            "Long and clipped training use 16,384 and 1,024 tokens. Both panels use the same scale."]
    (OUT/"report.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":main()
