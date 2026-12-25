"""Audit whether a single Markdown fence explains strict JSON failures in stored targets."""
import json
import re
from collections import Counter

from studies.transfer.tasks import bank, checks

FENCE = re.compile(r"\x60{3}(?:json)?[ \t]*\r?\n(.*?)\r?\n\x60{3}", re.I | re.S)


def classify(prompt, response):
    text = response.strip()
    wrapped = FENCE.fullmatch(text)
    payload = wrapped[1] if wrapped else text
    try:
        obj = json.loads(payload)
    except ValueError:
        obj = None
    flags = checks(prompt, payload)
    # Extract by value types before comparing with gold. Additional fields or lists are unresolved.
    values = list(obj.values()) if isinstance(obj,dict) and len(obj)==2 else []
    names = [v for v in values if isinstance(v,list) and all(isinstance(w,str) for w in v)]
    totals = [v for v in values if type(v) in (int,float)]
    typed = len(names)==len(totals)==1
    names_match = typed and names[0]==prompt["gold"]["names"]
    total_matches = typed and totals[0]==prompt["gold"]["total"]
    return dict(two_typed_values=typed, content_names=names_match, content_total=total_matches,
                both_content_correct=names_match and total_matches,
                plain_object=isinstance(obj,dict) and wrapped is None, fenced_object=isinstance(obj,dict) and bool(wrapped),
                strict_correct=all(checks(prompt,text)), correct_after_unwrapping=all(flags),
                exact_keys=flags[0], correct_names=flags[1], correct_total=flags[2])


def tally(examples):
    fields = Counter()
    for prompt, response in examples:
        fields.update({k:int(v) for k,v in classify(prompt,response).items()})
        fields["n"] += 1
    return dict(fields)


def main():
    from kd.common import tokenizer,write_json
    from studies.transfer.engine import RAW,OUT,PAIRS,corpus
    dev = {row["id"]:row for row in bank("dev",128) if row["task"]=="format"}
    summary = {"sampled_training":{}, "greedy_development":{}}
    for pair,models in PAIRS.items():
        tok = tokenizer(models[0])
        training = [(r,tok.decode(r["completion_ids"],skip_special_tokens=True))
                    for r in corpus(pair,"tasks",3750) if r["task"]=="format"]
        assert len(training) == 1875
        summary["sampled_training"][pair] = tally(training)
    for name in ("E0","Teacher","q25-original","q25-teacher"):
        generated = {r["id"]:r["response"] for f in sorted((RAW/"generated/dev"/name).glob("*.json"))
                     for r in json.loads(f.read_text()) if r["task"]=="format"}
        assert generated.keys() == dev.keys()
        summary["greedy_development"][name] = tally((dev[i],text) for i,text in generated.items())
    write_json(OUT/"json_envelopes.json",summary)


if __name__ == "__main__":
    main()
