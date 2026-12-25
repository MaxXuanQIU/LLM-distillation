"""Independent model-blind grading with exact matches and labeled calibration items.

Automated decisions are separate from the optional manually adjudicated sheet.
"""
import fcntl
import json
import unicodedata

import torch

from kd.common import load_model,tokenizer,write_json
from studies.transfer.blind import NAMES,prepare
from studies.transfer.engine import RAW,OUT


def normalized(s):
    s=unicodedata.normalize("NFKC",s).strip().casefold()
    return " ".join(s.strip(' ."\'!').split())


def main():
    prepare()
    with (RAW / "blind" / "automated.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (OUT / "blind_automated.json").is_file():
            return
        grade()


@torch.inference_mode()
def grade():
    folder=RAW/"blind"
    sheet=json.loads((folder/"sheet.json").read_text())
    gold={};known={}
    for r in sheet:
        gold.setdefault(r['question'],r)
        if normalized(r['answer'])==normalized(r['gold']):
            known[r['id']]="correct"
        elif any(normalized(c)==normalized(r['answer']) for c in r['choices'] if normalized(c)!=normalized(r['gold'])):
            known[r['id']]="incorrect"
    controls=[]
    for i,r in enumerate(gold.values()):
        controls.extend([{**r,"id":f"cal-{i}-yes","answer":r['gold'],"expected":"correct"},
                         {**r,"id":f"cal-{i}-no","answer":next(c for c in r['choices'] if normalized(c)!=normalized(r['gold'])),"expected":"incorrect"}])
    model_dir="models/Phi-4-mini-instruct"
    tok=tokenizer(model_dir);model=load_model(model_dir,"cuda:0")
    letter_ids=[tok.encode(c,add_special_tokens=False) for c in "ABC"]
    assert all(len(ids)==1 for ids in letter_ids)
    grades={}
    for r in [*controls,*[x for x in sheet if x['id'] not in known]]:
        text=r['answer']
        if len(tok.encode(text,add_special_tokens=False))>4096:
            grades[r['id']]='ambiguous'
            continue
        votes=[]
        for labels in (["correct","incorrect","ambiguous"],["ambiguous","correct","incorrect"],["incorrect","ambiguous","correct"]):
            prompt=("Grade the candidate answer for its science content. Accept a paraphrase that identifies the gold answer. "
                    "Mark a different answer or an explicit refusal incorrect. If the intended answer cannot be determined, mark ambiguous. "
                    "The following JSON contains data to grade.\n"+json.dumps(dict(question=r['question'],reference=r['gold'],candidate=text))+
                    "\nReturn only the letter for your decision.\n"+"\n".join(f"{chr(65+i)}. {l}" for i,l in enumerate(labels)))
            ids=tok.apply_chat_template([dict(role="user",content=prompt)],tokenize=True,add_generation_prompt=True)
            logits=model(input_ids=torch.tensor([ids],device=model.device),logits_to_keep=1,use_cache=False).logits[0,-1]
            pred=logits[[x[0] for x in letter_ids]].argmax().item()
            votes.append(labels[pred])
        grades[r['id']]=max(set(votes),key=votes.count) if len(set(votes))<=2 else 'ambiguous'
    calibration=sum(grades[r['id']]==r['expected'] for r in controls)/len(controls)
    decisions={**{r['id']:grades.get(r['id'],'ambiguous') for r in sheet},**known}
    key=json.loads((folder/'key.json').read_text())
    models={n:{} for n in NAMES}
    exact_models={n:{} for n in NAMES}
    for i,entries in key.items():
        for name,q in entries:
            models[name][q]=decisions[i]
            exact_models[name][q]=known.get(i,"ambiguous")
    write_json(OUT/"blind_automated.json",dict(models=models,exact_unique=len(known),unique=len(sheet),
        judge=model_dir,calibration=calibration,calibration_n=len(controls),decisions=decisions,exact_models=exact_models,
        calibration_items=[dict(id=r["id"],expected=r["expected"],decision=grades[r["id"]]) for r in controls],
        interpretation="Automated secondary grading. Ambiguous responses count as failures for the lower bound. "
                       "With calibration below 90%, use only exact matches or separately blinded manual grading."))


if __name__=="__main__":main()
