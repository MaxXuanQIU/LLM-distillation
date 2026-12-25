"""Audit the saved sampled responses that actually supervise each coverage arm."""
import argparse
import math

from kd.common import tokenizer, write_json
from studies.transfer.engine import OUT, PAIRS, corpus
from studies.transfer.science_content import final_value
from studies.transfer.tasks import NUMERIC_RESPONSE, checks


def assess(pair):
    data=corpus(pair,"tasks",3750)
    tok=tokenizer(PAIRS[pair][0])
    groups={}
    for r in data:
        txt=tok.decode(r["completion_ids"],skip_special_tokens=True)
        g=groups.setdefault(r["task"],dict(n=0,tokens=0,capped=0,strict_correct=0))
        g["n"]+=1
        g["tokens"]+=len(r["completion_ids"])
        g["capped"]+=int(r["truncated"])
        g["strict_correct"]+=int(all(checks(r,txt)))
        if r["task"]=="science":
            g["number_only"] = g.get("number_only",0) + int(NUMERIC_RESPONSE.fullmatch(txt.strip()) is not None)
            value=final_value(txt)
            key="unresolved" if value is None else "value_correct" if math.isclose(value,r["gold"],abs_tol=1e-8) else "value_wrong"
            g[key]=g.get(key,0)+1
    result=dict(pair=pair,groups=groups,strict_success=sum(v["strict_correct"] for v in groups.values())/len(data))
    write_json(OUT/"sampled_supervision"/(pair+".json"),result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("pair",choices=PAIRS)
    assess(p.parse_args().pair)
