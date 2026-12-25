import json
from math import log
import numpy as np

from studies.transfer.arc_agreement import compare
from studies.transfer.outcomes import counts, summarize
from studies.transfer.tasks import bank, checks, general
from studies.transfer.science_content import final_value


def test_teacher_fit_splits_existing_pooled_cache_without_changing_it(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from studies.transfer import engine, teacher_fit

    name = "q25-75-16384-20261117-kl-157"
    monkeypatch.setattr(engine, "OUT", tmp_path/"out")
    monkeypatch.setattr(engine, "path_for", lambda n: tmp_path)
    monkeypatch.setattr(teacher_fit, "prompt_ids", lambda tok,p: [0])
    monkeypatch.setattr(teacher_fit, "provenance", lambda: {})
    measured = []
    def validation(model,tok,items,cfg):
        measured.append(len(items))
        return 1.25
    monkeypatch.setattr(teacher_fit, "validation", validation)
    rows = [dict(id=r["id"],response="1" if r["task"]=="science" else "1234",
                 capped=r["task"]=="science",tokens=1 if r["task"]=="science" else 5)
            for r in bank("dev",128)]
    source = tmp_path/"generated/dev/q25-teacher"
    source.mkdir(parents=True)
    (source/"batch.json").write_text(json.dumps(rows))
    (tmp_path/"model.safetensors").touch()
    model = SimpleNamespace(eval=lambda: None)
    tok = SimpleNamespace(encode=lambda s,**kw: list(map(int,s)), eos_token_id=9)
    cfg = dict(micro_batch_size=32,max_training_batch_tokens=8192,loss_chunk_size=128)
    first = teacher_fit.evaluate(model,tok,name,tmp_path,cfg)
    assert measured == [128,64,64]
    pooled = engine.OUT/"teacher_fit"/(name+".json")
    initial = pooled.read_bytes()
    (pooled.parent/"by_task"/pooled.name).unlink()
    for expected in ([64,64], []):
        measured.clear()
        result = teacher_fit.evaluate(model,tok,name,tmp_path,cfg)
        assert measured == expected and result == first and pooled.read_bytes() == initial
    assert {k:v["tokens"] for k,v in first["by_task"].items()} == {"science":64,"format":320}
    assert first["covered"]["tokens"] == 384


def test_selection_rerun_preserves_original_receipt(tmp_path,monkeypatch):
    import hashlib
    import pytest
    from studies.transfer import run
    monkeypatch.setattr(run,"OUT",tmp_path/"out")
    monkeypatch.setattr(run,"RAW",tmp_path/"raw")
    sample = run.OUT/"measures/dev/fixture.json"
    sample.parent.mkdir(parents=True)
    sample.write_bytes(b"{}\n")
    decision = {"length_cells":[],"target":0.0}
    run.record_selection(decision,[sample])
    file = run.OUT/"selection.json"
    first = file.read_bytes()
    metadata = json.loads(first)["provenance"]
    assert metadata["development_sha256"] == {"measures/dev/fixture.json":hashlib.sha256(b"{}\n").hexdigest()}
    assert metadata["frozen_at_utc"].endswith("+00:00")
    run.record_selection(decision,[sample])
    assert file.read_bytes() == first
    with pytest.raises(ValueError,match="frozen selection"):
        run.record_selection({**decision,"target":0.25},[sample])
    assert file.read_bytes() == first


def test_ifeval_yields_after_saving_batch_and_resumes_without_redecoding(tmp_path, monkeypatch):
    from studies.transfer import diagnose

    source = [dict(id=str(i),prompt=str(i)) for i in range(17)]
    signal = tmp_path/"yield"
    called = []
    monkeypatch.setattr(diagnose,"RAW",tmp_path/"raw")
    monkeypatch.setattr(diagnose,"OUT",tmp_path/"out")
    monkeypatch.setattr(diagnose,"path_for",lambda name:name)
    monkeypatch.setattr(diagnose,"config",lambda:{"seed":1})
    monkeypatch.setattr(diagnose,"seed_all",lambda seed:None)
    monkeypatch.setattr(diagnose,"load_model",lambda *args:object())
    monkeypatch.setattr(diagnose,"tokenizer",lambda path:object())
    monkeypatch.setattr(diagnose,"prompt_ids",lambda tok,text:[int(text)])
    monkeypatch.setattr(diagnose,"read_jsonl",lambda path:source)

    def score(model,tok,batch,cfg):
        called.append([row["id"] for row in batch])
        signal.touch()
        return [dict(id=r["id"],completion_tokens=4,truncated=False,
                     inst_level_strict_acc=[True],prompt_level_strict_acc=True) for r in batch]

    monkeypatch.setattr(diagnose,"score_ifeval_batch",score)
    assert not diagnose.ifeval("test",16384,signal)
    assert (tmp_path/"raw/ifeval/test/0000.json").is_file()
    assert not (tmp_path/"out/ifeval/test.json").exists()
    signal.unlink()
    assert diagnose.ifeval("test",16384,signal)
    assert called == [[str(i) for i in range(16)],["16"]]
    assert [r["id"] for r in json.loads((tmp_path/"out/ifeval/test.json").read_text())] == [r["id"] for r in source]


def test_rotated_arc_labels_use_the_displayed_identifier(monkeypatch):
    from types import SimpleNamespace
    import torch
    from kd import evaluate

    prompts = []
    def capture(tokenizer, prompt):
        prompts.append(prompt)
        return [0]
    monkeypatch.setattr(evaluate,'prompt_ids',capture)

    class PrefersA:
        device = 'cpu'
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[[4.,2.,1.]]]))

    tok = SimpleNamespace(encode=lambda s,**kwargs: ['ABC'.index(s)])
    row = dict(id='item',source_index=0,question='Which?',answerKey='3',
               choices=dict(text=['one','two','three'],label=['1','2','3']))
    canonical, = evaluate.evaluate_arc(PrefersA(),tok,[row])
    shifted, = evaluate.evaluate_arc(PrefersA(),tok,[row],label_shift=1)
    assert prompts[0].endswith('A. one\nB. two\nC. three')
    assert prompts[1].endswith('B. one\nC. two\nA. three')
    assert canonical['prediction'] == shifted['prediction'] == 'A'
    assert (canonical['answer'],canonical['correct']) == ('C',False)
    assert (shifted['answer'],shifted['correct']) == ('A',True)


def test_disjoint_coverage_instances_and_independent_constraint_checks():
    train, dev, confirm = (bank(split, 32) for split in ("train", "dev", "confirm"))
    identifiers = [r["id"] for part in (train, dev, confirm) for r in part]
    assert len(set(identifiers)) == len(identifiers)
    r = general("dev", 1)[0]
    end, forbidden, count = r["gold"]
    good = "\n".join(["- Bring a bag"] * count + [end])
    assert checks(r, good) == [True, True, True]
    assert checks(r, good.replace("Bring", forbidden, 1)) == [True, False, True]
    assert checks(r, good + " More.") == [False, True, True]


def test_gains_and_losses_preserve_micro_accuracy_difference():
    # The first prompt has three dependent constraints, the second has one.
    a = counts(True, False) + counts(False, True) + counts(False, True)
    b = counts(True, True)
    stats = summarize([a, b], draws=100)
    assert stats["denominator"] == 4 and stats["units"] == 2
    assert stats["gained"] == 2 and stats["lost"] == 1 and stats["delta_pp"] == 25
    # Each question keeps total weight one even if its number of rotations differs.
    out = summarize([np.mean([counts(True, False)] * 3, 0), np.mean([counts(False, True)] * 5, 0)], draws=100)
    assert out["denominator"] == 2 and out["delta_pp"] == 0


def test_equal_net_accuracy_can_hide_opposite_retention_and_acquisition():
    from studies.transfer.report import retention_components

    original = [1, 1, 0, 0]
    anchor = [[1, 0, 0, 1], [1, 1, 0, 0]]
    control = [[0, 0, 1, 1], [1, 0, 1, 0]]
    result = retention_components(original, anchor, control, [7, 9])
    assert result["n"] == 4 and result["original_correct"] == 2
    assert result["retained"]["per_seed"][9] == {"anchor": 2, "control": 1}
    assert result["new"]["per_seed"][7] == {"anchor": 1, "control": 2}
    assert result["retained"]["anchor_minus_control_pp"] == 25
    assert result["new"]["anchor_minus_control_pp"] == -25
    for part in ("retained", "new"):
        v = result[part]
        assert v["paired_item_ci"][0] <= v["anchor_minus_control_pp"] <= v["paired_item_ci"][1]


def test_published_candidate_order_matches_the_frozen_tiebreaks():
    from studies.transfer.run import select_points

    def measurement(arm,step):
        if arm == "kl" and step == 157:
            return .25, 0
        if arm == "anchor0.25" and step == 32:
            return .125, 0
        if arm == "low" and step == 32:
            return .25, .125
        return .25, .25

    target,selected,candidates = select_points(measurement)
    assert target == .25
    assert [len(candidates[group]) for group in ("anchor","update")] == [6,5]
    assert (selected["anchor"]["arm"],selected["anchor"]["step"]) == ("anchor1.0",32)
    assert (selected["update"]["arm"],selected["update"]["step"]) == ("low",32)
    assert candidates["anchor"][-1]["within_two_points"] is False
    assert [(p["arm"],p["step"]) for p in candidates["anchor"][1:3]] == [("anchor0.25",80),("anchor1.0",80)]
    assert all((p["arm"],p["step"]) != ("kl",157) for p in candidates["update"])


def test_development_content_scoring_uses_only_one_explicit_terminal_value():
    assert final_value("Initial value 3\n**Final answer: 6,125**") == 6125
    assert final_value("So the sensor read 2.5e3 newtons.") == 2500
    assert final_value("688") == 688
    assert final_value("It is either 10 or 20 joules.") is None
    assert final_value("Intermediate result 42\nI can't finish.") is None


def test_number_only_scoring_is_independent_of_numerical_correctness(tmp_path):
    from studies.transfer.science_content import score

    science = [r for r in bank("dev",128) if r["task"]=="science"]
    answers = [str(science[0]["gold"]+1), f"Final answer: {science[1]['gold']}"]
    answers += ["No answer"]*(len(science)-2)
    rows = [dict(id=r["id"],task="science",response=txt) for r,txt in zip(science,answers,strict=True)]
    (tmp_path/"batch.json").write_text(json.dumps(rows))
    result = score(tmp_path,"dev")
    assert (result["number_only"], result["correct"], result["wrong"], result["unresolved"]) == (1,1,1,62)
    assert result["number_only_ids"] == [science[0]["id"]]
    assert result["by_id"][science[0]["id"]] is False and result["by_id"][science[1]["id"]] is True


def test_letter_kl_and_teacher_top_choice_are_distinct_outcomes():
    teacher=dict(id="q",answer="A",prediction="A",correct=True,choice_logprobs=[log(.6),log(.4)])
    student={**teacher,"prediction":"B","correct":False,"choice_logprobs":[log(.49),log(.51)]}
    kl,agree,correct=compare([teacher],[student])[0]
    assert np.isclose(kl,.6*log(.6/.49)+.4*log(.4/.51))
    assert agree==correct==0


def test_decision_kl_partitions_when_letter_mass_rounds_to_one():
    from studies.transfer.decision_formats import components

    teacher = np.array([0.54, 0.36, 0.07, 0.03])
    student = np.array([0.15, 0.15, 0.35, 0.35])

    def divergence(p, q):
        return sum(p*np.log(p/q))

    def state(p):
        return {"letter_other_logmass": [log(p[:2].sum()), log(p[2:].sum())]}

    reference = state(teacher)
    measured = state(student)
    measured["decision_kl"] = divergence(teacher, student)
    measured["letter_conditional_kl"] = divergence(teacher[:2]/.9, student[:2]/.3)
    terms = components(reference, measured)
    np.testing.assert_allclose(terms["weighted_other_kl"], .1*divergence(teacher[2:]/.1, student[2:]/.7))
    np.testing.assert_allclose(sum(terms.values()), measured["decision_kl"])
    rounded = {"total_letter_mass": 1.0}
    earlier = {"total_letter_mass": .5, "decision_kl": log(2), "letter_conditional_kl": 0}
    assert components(rounded, earlier) == {"mass_kl": log(2), "weighted_letter_kl": 0, "weighted_other_kl": 0}


def test_paired_wording_preserves_stems_and_orients_the_comparison():
    from studies.transfer.wording import FRAMES_BY_SPLIT, OTHER, SIZES, alternate, metrics, summarize

    ids = set()
    for split,size in SIZES.items():
        for row in bank(split,size):
            switched = alternate(row,split)
            if row["task"]=="format":
                assert switched==row
                continue
            assert row["id"] not in ids
            ids.add(row["id"])
            stem = row["prompt"].removesuffix(FRAMES_BY_SPLIT[split])
            assert switched=={**row,"prompt":stem+FRAMES_BY_SPLIT[OTHER[split]]}
            assert alternate(switched,OTHER[split])==row
    assert len(ids)==256
    row = dict(task="science",gold=6)
    direct = metrics(row,dict(response="7",tokens=2,capped=False))
    explained = metrics(row,dict(response="Work shown.\nFinal answer: 6",tokens=9,capped=False))
    result = summarize([{"dev":direct,"confirm":explained}])
    assert result["gained"]==1 and result["lost"]==0
    for k,v in (("correct",100),("number_only",-100),("tokens",7),("strict",0)):
        assert result["answer_box_minus_no_explanation"][k]=={"difference":v,"ci95":[v,v]}


def test_prompt_recovery_compares_both_arms_and_counts_fixed_native_losses():
    from studies.transfer import prompt_recovery as recovery

    def checkpoint(native, delimited):
        return {str(i): {prompt: dict(correct=alt if prompt == recovery.PRIMARY else value,
                                      number_only=False, strict=False, unresolved=False, final_line=False,
                                      preceding_text_and_final_line=False, capped=False, tokens=3)
                         for prompt in recovery.PROMPTS}
                for i, (value, alt) in enumerate(zip(native, delimited, strict=True))}

    items = {
        recovery.ORIGINAL: checkpoint([1, 0, 1, 0], [1, 0, 1, 0]),
        "broad": checkpoint([1, 1, 0, 0], [1, 0, 1, 0]),
        "mixed": checkpoint([0, 0, 0, 0], [1, 0, 1, 0]),
    }
    result = recovery.summarize(items, {"broad": ["broad"], "mixed": ["mixed"]})
    native, primary = (result["effects"][p] for p in (recovery.NATIVE, recovery.PRIMARY))
    assert native["gap_pp"]["difference"] == -50
    assert primary["gap_pp"]["difference"] == 0
    assert primary["gap_change_from_answer_box_pp"]["difference"] == 50
    assert primary["native_broad_successes_missing_in_mixed"] == [2]
    assert primary["missing_mixed_responses_now_correct"] == [1]


def test_recovery_replaces_only_physics_suffix_and_scores_format_separately():
    from studies.transfer import prompt_recovery as recovery

    physics, companion = bank("confirm", 2)
    changed = recovery.with_instruction(physics, recovery.PRIMARY)
    assert changed["id"] == physics["id"] and changed["gold"] == physics["gold"]
    assert changed["prompt"] == physics["prompt"].removesuffix(recovery.PROMPTS[recovery.NATIVE]) + recovery.PROMPTS[recovery.PRIMARY]
    assert recovery.with_instruction(companion, recovery.PRIMARY) == companion
    result = recovery.score(physics, dict(response=f"Working is shown above.\nFinal answer: {physics['gold']}",
                                         tokens=12, capped=False))
    assert result["correct"] and result["preceding_text_and_final_line"] and not result["number_only"]


def test_singleton_recovery_subset_is_fixed_and_balanced():
    from studies.transfer import prompt_recovery as recovery

    study = recovery.STUDIES["singleton"]
    chosen = recovery.evaluation_rows(study)
    physics = [r for r in bank("confirm", 384) if r["task"] == "science"]
    ids = {r["id"] for r in chosen}
    assert len(chosen) == len(ids) == 32
    assert set(study.prompts) == {recovery.NATIVE, recovery.PRIMARY}
    assert [sum(r["id"] in ids for r in physics[offset::4]) for offset in range(4)] == [8]*4
    assert chosen == [r for r in physics if r["id"] in ids]
    assert recovery.evaluation_rows(study) == chosen
