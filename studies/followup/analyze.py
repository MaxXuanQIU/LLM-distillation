"""Audit follow-up artifacts and calculate question- and prompt-paired estimates."""
from collections import defaultdict
from itertools import islice
from pathlib import Path

import numpy as np

from kd.common import digest_file, read_jsonl, write_json
from studies.followup.common import LR_MODELS, ORIGINALS, OUT, RAW, REPLAY, STUDY, eval_rows, load


def estimate(value, bootstrap):
    return {"value": float(value), "ci95": np.quantile(bootstrap, [.025, .975]).tolist()}


def draws(n):
    return np.random.default_rng(20261117).integers(n, size=(10000, n), dtype=np.int32)


def compare(samples, name, ref):
    return {k: estimate(p[0] - samples[ref][k][0], p[1] - samples[ref][k][1])
            for k, p in samples[name].items()}


def arc_analysis():
    source = read_jsonl("data/arc.jsonl")
    keys = [r["id"] for r in source]
    assert len(set(keys)) == 400
    ix = draws(len(keys))
    estimates, samples = {}, {}
    for name in (*ORIGINALS, *LR_MODELS, *REPLAY):
        raw = load(OUT/"arc"/f"{name}.json")
        records = raw["rotations"]
        assert set(records) == set(keys) == set(raw["gold_content"])
        values = defaultdict(list)
        for row in source:
            key = row["id"]
            group = records[key]
            n = len(row["choices"]["text"])
            gold = row["choices"]["label"].index(row["answerKey"])
            assert gold == raw["gold_content"][key] and len(group) == n
            for shift, r in enumerate(group):
                assert 0 <= r["position"] < n and (r["position"] + shift) % n == r["content"]
                assert r["correct"] == (r["content"] == gold)
                assert len(r["letter_logprobs"]) == n and int(np.argmax(r["letter_logprobs"])) == r["position"]
            fixed = int(group[0]["correct"])
            rotated = sum(r["correct"] for r in group)/n
            values["fixed_accuracy"].append(fixed)
            values["rotated_accuracy"].append(rotated)
            values["rotation_minus_fixed"].append(rotated-fixed)
            values["consistent"].append(len({r["content"] for r in group}) == 1)
            values["original_A"].append(group[0]["position"] == 0)
            values["rotated_A"].append(sum(r["position"] == 0 for r in group)/n)
        samples[name] = {}
        for k, v in values.items():
            arr = np.asarray(v)
            samples[name][k] = (arr.mean(), arr[ix].mean(axis=1))
        estimates[name] = {k: estimate(*stat) for k, stat in samples[name].items()}
    return estimates, samples


def ifeval_analysis(names, split):
    estimates, samples = {}, {}
    ids = load(STUDY/"split.json")[split]
    ix = draws(len(ids))
    instr_per_prompt = None
    compact = {}
    for name in names:
        rows = eval_rows(name, split)
        counts = np.array([len(r["inst_level_strict_acc"]) for r in rows])
        if instr_per_prompt is not None:
            np.testing.assert_array_equal(counts, instr_per_prompt)
        instr_per_prompt = counts
        passed = np.array([sum(r["inst_level_strict_acc"]) for r in rows])
        prompt = np.array([r["prompt_level_strict_acc"] for r in rows])
        cap = np.array([r["truncated"] for r in rows])
        lens = np.array([r["completion_tokens"] for r in rows])
        assert len(rows) == len(ids) and np.all((lens > 0) & (lens <= 16384)) and np.all(lens[cap] == 16384)
        samples[name] = {"instruction": (passed.sum()/counts.sum(), passed[ix].sum(axis=1)/counts[ix].sum(axis=1)),
                         "prompt": (prompt.mean(), prompt[ix].mean(axis=1)), "cap": (cap.mean(), cap[ix].mean(axis=1))}
        estimates[name] = {k: estimate(*stat) for k, stat in samples[name].items()}
        estimates[name].update(prompts=len(ids), instructions=int(counts.sum()), passed_prompts=int(prompt.sum()),
                               passed_instructions=int(passed.sum()), capped=int(cap.sum()), median_tokens=float(np.median(lens)))
        compact[name] = [{k: r[k] for k in ("id", "inst_level_strict_acc", "prompt_level_strict_acc", "truncated", "completion_tokens")}
                         for r in rows]
    write_json(OUT/f"{split}_items.json", compact)
    return estimates, samples


def training_audit():
    info, hashes = {}, {}
    for n in ("lr-high", "lr-low", "replay-token", "replay-answer"):
        t = load(OUT/"training"/f"{n}.json")
        ref = load("runs/E4/history.json" if n.startswith("replay") else "runs/E2/history.json")
        assert len(t["history"]) == (32 if n.startswith("replay") else 157)
        for r, o in zip(t["history"], ref):
            assert r["tokens"] == o["tokens"] and r["step"] == o["step"]
            assert np.isclose(r["lr"], o["lr"] * (0.3 if n=="lr-low" else 1), atol=1e-17, rtol=1e-12)
        for step, point in t["checkpoints"].items():
            path = RAW/"checkpoints"/f"{n}-{step}"/"model.safetensors"
            assert point["sha256"] == digest_file(path)
            hashes[str(path)] = point["sha256"]
        info[n] = {"tokens":sum(r["tokens"] for r in t["history"]),
                   "examples":sum(r["answers"] for r in t["history"]), "ordered_ids_sha256":t["ordered_ids_sha256"],
                   "validation_ce":{step:p["validation_ce"] for step,p in t["checkpoints"].items()}}
        if n in ("lr-high","replay-token"):
            info[n]["max_abs_loss_difference_from_parent"] = max(abs(r["loss"]-o["loss"]) for r,o in zip(t["history"],ref))
    assert info["lr-high"]["ordered_ids_sha256"] == info["lr-low"]["ordered_ids_sha256"]
    assert info["replay-token"]["ordered_ids_sha256"] == info["replay-answer"]["ordered_ids_sha256"]
    info["reference_checkpoint_hash_reproduced"] = (load(OUT/"training/lr-high.json")["checkpoints"]["157"]["sha256"]
                                                    == load("results/audit.json")["experiments"]["E2"]["checkpoint_sha256"]["model.safetensors"])
    groups = defaultdict(list)
    import json
    with Path("runs/E4/trajectories.jsonl").open() as f:
        for line in islice(f,1024):
            r=json.loads(line)
            groups[r["step"]].append((len(r["completion_ids"]), r["truncated"]))
    assert len(groups)==32 and all(len(g)==32 for g in groups.values())
    by_step = [sum(n*c for n,c in g)/sum(n for n,c in g) for g in groups.values()]
    all_rows = [v for g in groups.values() for v in g]
    info["replay_weights"] = {"tokens":sum(n for n,c in all_rows),"capped_answers":sum(c for n,c in all_rows),
        "capped_tokens":sum(n*c for n,c in all_rows),"mean_capped_weight_token_arm":float(np.mean(by_step)),
        "mean_capped_weight_answer_arm":float(np.mean([c for n,c in all_rows]))}
    return info, hashes


def schedule():
    jobs=load("logs/followup/schedule.json")
    events=[]; hours=0.
    for name, attempts in jobs.items():
        assert attempts[-1]["status"] == "complete", name
        for attempt in attempts:
            devs=attempt["devices"]
            assert len(set(devs))==len(devs) and set(devs) <= {0,1,2,3}
            for gpu in devs:
                events.extend([(attempt["started"],1,gpu), (attempt["finished"],-1,gpu)])
            hours+=(attempt["finished"]-attempt["started"])*len(devs)/3600
    active=set(); peak=0
    for _,sign,gpu in sorted(events):
        if sign==1:
            assert gpu not in active
            active.add(gpu)
        else:
            active.remove(gpu)
        peak=max(peak,len(active))
    assert not active
    return {"peak_gpus":peak, "allocated_job_gpu_hours":hours, "wall_hours":(max(events)[0]-min(events)[0])/3600}


def main():
    complete=load(OUT/"completion.json")
    choice=load(OUT/"selection.json")
    challenger, reference = choice["challenger"], choice["reference"]
    arc, arc_s = arc_analysis()
    screen, screen_s = ifeval_analysis(complete["screen"],"screen")
    confirm, confirm_s = ifeval_analysis(complete["confirm"],"confirm")
    pairs=[(n,"E0") for n in complete["screen"] if n!="E0"] + [(f"lr-low-{s}", f"lr-high-{s}") for s in (32,80,157)] + [(REPLAY[1],REPLAY[0])]
    pairs.extend((f"lr-{rate}-{later}", f"lr-{rate}-{earlier}") for rate in ("low","high")
                 for earlier,later in ((32,80),(80,157),(32,157)))
    confirm_pairs=[(n,"E0") for n in complete["confirm"] if n!="E0"]+[(challenger,reference),(REPLAY[1],REPLAY[0])]
    info, hashes = training_audit()
    for path in sorted((RAW/"ifeval").glob("*/*/*.json")):
        hashes[str(path)] = digest_file(path)
    for path in sorted((OUT/"arc").glob("*.json")):
        hashes[str(path)] = digest_file(path)
    s={"arc":arc,"screen":screen,"confirm":confirm,"training":info,"selection":choice,"schedule":schedule(),
       "bootstrap":{"replicates":10000,"seed":20261117,"paired_unit":"question or whole IFEval prompt","adjustment":"none"},
       "arc_contrasts":{f"{n} vs {r}":compare(arc_s,n,r) for n,r in dict.fromkeys([(n,"E0") for n in ORIGINALS if n!="E0"]+pairs+confirm_pairs)},
       "screen_contrasts":{f"{n} vs {r}":compare(screen_s,n,r) for n,r in pairs},
       "confirm_contrasts":{f"{n} vs {r}":compare(confirm_s,n,r) for n,r in confirm_pairs}}
    write_json(OUT/"summary.json",s)
    write_json(OUT/"artifact_hashes.json",hashes)
    print("Verified",len(hashes),"artifacts and",s["schedule"],flush=True)


if __name__=="__main__":
    main()
