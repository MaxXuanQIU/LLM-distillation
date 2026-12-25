import collections
from types import SimpleNamespace

from studies.transfer import review_data as data, review_queue as queue


def test_balanced_independent_physics_and_inputs():
    rows = data.extra_physics()
    assert len(set(r["id"] for r in rows)) == 192
    assert set(collections.Counter(r["family"] for r in rows).values()) == {48}
    seen = set()
    for kind in ("initial","extend","draw1","draw2"):
        ids = {r["id"] for r in data.inputs(kind)}
        assert len(ids)==3750 and not ids.intersection(seen)
        seen.update(ids)


def test_exactly_matched_original_slots_and_new_subjects():
    broad = [dict(id=str(i), completion_ids=list(range(i % 17+1))) for i in range(5000)]
    tasks = [dict(r,completion_ids=[2,3]) for r in data.inputs("initial")]
    extended = [dict(r,completion_ids=[3,4]) for r in data.inputs("extend")]
    rows = {arm:data.mixture(broad,tasks,arm) for arm in data.FACTORS}
    for arm in ("physics","json"):
        assert sum("task" in r for r in rows[arm]) == 1875
        full = data.mixture(broad,tasks,arm+"75",additional=extended)
        assert sum("task" in r for r in full) == 3750
        assert len({r["task"] for r in full if "task" in r}) == 1
    for seed in data.SEEDS:
        counts = [data.schedule_counts(arm,seed) for arm in rows.values()]
        assert all(c==counts[0] for c in counts)
    for a,b,p,j in zip(rows["neither"],rows["both"],rows["physics"],rows["json"],strict=True):
        assert sorted([a["id"],b["id"]])==sorted([p["id"],j["id"]])


def test_controlled_targets_share_numbers_and_worked_context():
    rows = data.inputs("initial")[:8:2]
    for row in rows:
        assert data.expression(row).endswith("Final answer: ")
        for answer in ("4","12345.67","no answer"):
            tok = SimpleNamespace(eos_token_id=-1,decode=lambda *a,**k:answer,
                                  encode=lambda s,**k:list(map(ord,s)))
            targets = data.targets(dict(row,completion_ids=[]),tok)
            for form in data.FORMATS:
                sampled,gold = (targets[form,source] for source in data.VALUES)
                assert sampled["quota"]==gold["quota"]
                assert len(sampled["completion_ids"])==len(gold["completion_ids"])
            for source in data.VALUES:
                c,s,w = (targets[f,source] for f in ("context","short","worked"))
                assert c["completion_ids"] == w["completion_ids"]
                assert c["completion_ids"][-c["quota"]:] == s["completion_ids"]
                assert s["quota"] == c["quota"]
                assert w["quota"] > c["quota"]
                assert c["missing_value"] == (answer=="no answer")


def test_idle_selection_rejects_active_or_unallocated_cards(monkeypatch):
    output = "0, a, 1, 0\n1, b, 155, 10\n2, c, 501, 0\n3, d, 1, 0\n4, e, 1, 0\n"
    monkeypatch.setattr(queue.subprocess,"check_output",lambda *args,**kwargs:output)
    assert queue.idle_cards()=={0:"a",3:"d"}
    graph = queue.jobs()
    assert len({s["output"] for s in graph.values()})==len(graph)
    assert all(spec["devices"]<=2 for spec in graph.values())
    assert sum(k.startswith("train ") for k in graph)==40


def test_prompt_partitions_change_the_original_mask_with_the_prompt():
    from studies.transfer.prompt_recovery import Study, prompt_partitions
    study = Study("example","Qwen3","E0",{"broad":["a"],"mixed":["b"]},("a","b"),singleton=True)
    items = {name:{0:{p:{"correct":bool(y)} for p,y in zip(study.prompts,values,strict=True)}}
             for name,values in (("E0",[1,0]),("a",[1,1]),("b",[0,0]))}
    result = prompt_partitions(items,study)
    assert result["answer_box"]["retained"]["difference"]==-100
    assert result["delimited"]["retained"]["difference"]==0
    assert result["delimited"]["acquired"]["difference"]==-100


def test_review_contrasts_demand_complete_groups_and_zero_sum():
    from studies.transfer.review_report import compare,groups
    labels = []
    for label,split,size,arms,matched in groups():
        labels.append(label)
        assert sum(w for w,names in arms)==0
        assert len({len(names) for _,names in arms})==1
    assert len(labels)==len(set(labels))
    _,split,size,arms,matched = next(groups())
    result = compare(split,size,arms,matched)
    parts = result["effects"]
    assert round(parts["accuracy"]["mean"],2)==-17.01
    assert round(parts["acquired"]["mean"],2)==2.43
    assert round(parts["retained"]["sd"],2)==2.10


def test_review_extraction_and_blinded_transcript_scoring(tmp_path, monkeypatch):
    from studies.transfer import review_audit,review_evidence
    import json
    assert review_evidence.strip_unit("Final answer: 7800\n**Watts**")==7800
    assert review_evidence.last_number("A 5 kg mass. Result -3,400.25")==-3400.25
    monkeypatch.setattr(review_audit,"PRIVATE",tmp_path)
    (tmp_path/"key.json").write_text(json.dumps({"a":{"gold":10,"automatic":10},
                                                "b":{"gold":20,"automatic":None},
                                                "c":{"gold":3,"automatic":3},
                                                "d":{"gold":1,"automatic":None}}))
    ratings = tmp_path/"ratings.json"
    ratings.write_text(json.dumps({"a":8,"b":20,"c":3,"d":"unresolved"}))
    result = review_audit.score(ratings)
    assert result["counts"]==dict(same_value_or_both_unresolved=2,same_correctness=2,tp=1,tn=1,fp=1,fn=1)
    assert len(result["disagreements"])==2
