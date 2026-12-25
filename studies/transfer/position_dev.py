"""Compare answer identifiers and display positions at the first saved high-coverage update."""
import argparse
import json
from statistics import mean

import torch

from kd.common import config, load_model, provenance, seed_all, tokenizer, write_json
from kd.evaluate import evaluate_arc
from studies.followup.measure import rotations, score_rotations
from studies.transfer.arc_agreement import interval
from studies.transfer.engine import OUT, SEEDS, arc_decisions, fresh_arc, path_for

STANDARD = [f'q3-75-16384-{seed}-kl-32' for seed in SEEDS]
LOWER = f'q3-75-16384-{SEEDS[0]}-low-32'
NAMES = ['E0',*STANDARD,LOWER]
SIZES = {'dev':128, 'confirm':384}


def measure(name, split='dev'):
    folder = OUT/f'position_{split}'
    dest = folder/(name+'.json')
    if dest.exists():
        return
    seed_all(config()['seed'])
    torch.cuda.set_per_process_memory_fraction(.16)
    path = path_for(name)
    model,tok = load_model(path,'cuda:0'),tokenizer(path)
    gold,rotations = score_rotations(model,tok,fresh_arc(split))
    original_order = OUT/'arc_decisions'/split/(name+'.json')
    if original_order.is_file():
        fixed = json.loads(original_order.read_text())
    elif (OUT/'measures'/split/(name+'.json')).is_file():
        fixed = json.loads((OUT/'measures'/split/(name+'.json')).read_text())['arc']
    else:
        fixed = arc_decisions(name,split,model,tok)
    assert {r['id'] for r in fixed} == rotations.keys() and len(fixed) == SIZES[split]
    for r in fixed:
        assert rotations[r['id']][0]['position'] == ord(r['prediction'])-ord('A')
    write_json(dest,dict(name=name,gold_content=gold,rotations=rotations,**provenance()))


def summarize(split='dev'):
    folder = OUT/f'position_{split}'
    data = {n:json.loads((folder/(n+'.json')).read_text())['rotations'] for n in NAMES}
    by_item = {}
    for name, questions in data.items():
        by_item[name] = {i:dict(accuracy=mean(x['correct'] for x in shifts),
                                chose_A=mean(x['position']==0 for x in shifts),
                                always_A=all(x['position']==0 for x in shifts),
                                consistent_content=len({x['content'] for x in shifts})==1)
                         for i,shifts in questions.items()}
    means = {n:{key:mean(row[key] for row in vals.values()) for key in next(iter(vals.values()))}
             for n,vals in by_item.items()}
    base = by_item['E0']
    differences = {}
    for key in means['E0']:
        paired = [100*(mean(by_item[n][i][key] for n in STANDARD)-v[key]) for i,v in base.items()]
        differences[key] = dict(delta_pp=mean(paired),paired_question_ci95=interval(paired))
    rotations = data['E0']
    write_json(folder/'summary.json',dict(n=len(base),rotated_presentations=sum(map(len,rotations.values())),
               always_first_accuracy=mean(1/len(s) for s in rotations.values()),means=means,
               three_standard_minus_original=differences))


def separate_labels(name, split='dev'):
    """Cross cyclic label and content rotations, reusing the saved alphabetic presentations."""
    folder = OUT/f'position_{split}'
    dest = folder/'labels'/(name+'.json')
    if dest.exists():
        return
    reference = json.loads((folder/(name+'.json')).read_text())
    items = fresh_arc(split)
    rows,orders = rotations(items)
    seed_all(config()['seed'])
    torch.cuda.set_per_process_memory_fraction(.16)
    path = path_for(name)
    model,tok = load_model(path,'cuda:0'),tokenizer(path)
    output = {i:[] for i in reference['rotations']}
    for shift in range(1,max(map(len,orders))):
        eligible = [(row,order) for row,order in zip(rows,orders,strict=True) if shift < len(order)]
        scored = evaluate_arc(model,tok,[row for row,_ in eligible],label_shift=shift)
        for result,(_,order) in zip(scored,eligible,strict=True):
            i = result['id']
            chosen = ord(result['prediction'])-ord('A')
            pos = (chosen-shift) % len(order)
            assert result['correct'] == (order[pos] == reference['gold_content'][i])
            output[i].append(dict(label_shift=shift,content_shift=order[0],predicted=result['prediction'],
                                  position=pos,correct=result['correct']))
    write_json(dest,dict(name=name,nonalphabetical=output,**provenance()))


def summarize_labels(split='dev'):
    folder = OUT/f'position_{split}'
    by_model, counts = {}, {}
    for name in NAMES:
        change = json.loads((folder/'labels'/(name+'.json')).read_text())['nonalphabetical']
        fixed = json.loads((folder/(name+'.json')).read_text())['rotations']
        assert change.keys() == fixed.keys() and len(change) == SIZES[split]
        by_model[name] = {}
        for i,extra in change.items():
            n = len(fixed[i])
            assert {(r['label_shift'],r['content_shift']) for r in extra} == {(a,b) for a in range(1,n) for b in range(n)}
            assert len(extra) == n*(n-1)
            counts[i] = n
            by_model[name][i] = dict(A_away_selected_A=mean(r['predicted']=='A' for r in extra),
                                     A_away_selected_first=mean(r['position']==0 for r in extra),
                                     A_away_accuracy=mean(r['correct'] for r in extra),
                                     full_cross_accuracy=sum(r['correct'] for r in fixed[i]+extra)/(n*n))
    base = by_model['E0']
    metrics = next(iter(base.values())).keys()
    means = {n:{k:mean(row[k] for row in vals.values()) for k in metrics} for n,vals in by_model.items()}
    effects = {}
    for k in metrics:
        delta = [100*(mean(by_model[n][i][k] for n in STANDARD)-row[k]) for i,row in base.items()]
        effects[k] = dict(delta_pp=mean(delta),paired_question_ci95=interval(delta))
    write_json(folder/'labels'/'summary.json',dict(n=len(base),full_presentations=sum(n*n for n in counts.values()),
               nonalphabetical_presentations=sum(n*(n-1) for n in counts.values()),means=means,
               three_standard_minus_original=effects))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',choices=[*NAMES,'summary'])
    parser.add_argument('--independent-labels',action='store_true')
    parser.add_argument('--split',choices=SIZES,default='dev')
    args = parser.parse_args()
    if args.split=='confirm' and not (OUT/'selection.json').is_file():
        parser.error('Confirmation opens after development selection.')
    name = args.checkpoint
    if name=='summary':
        summarize(args.split)
        if args.independent_labels:
            summarize_labels(args.split)
    else:
        measure(name,args.split)
        if args.independent_labels:
            separate_labels(name,args.split)
