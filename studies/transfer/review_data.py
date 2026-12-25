"""Deterministic comparisons for the follow-up experiments. No GPU dependencies."""
import hashlib
import json
import math
from pathlib import Path
import random
import re

from studies.transfer.science_content import final_value
from studies.transfer.tasks import bank, FRAMES

SEEDS = (20261117, 20261118, 20261119)
GSM_SHA = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
FORMATS = ("short", "worked", "context")
VALUES = ("sampled", "gold")
FACTORS = ("neither", "physics", "json", "both")
EXTRA = ("physics75", "json75")


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def gsm(path):
    raw = Path(path).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == GSM_SHA
    problems = [json.loads(line) for line in raw.splitlines()]
    assert len(problems) == 1319
    questions = sorted(problems, key=lambda q: digest("review-gsm8k:" + q["question"]))[:192]
    result = [dict(id=digest(q["question"]), task="science", family="gsm8k",
                   prompt=q["question"] + " End with a separate line of the form Final answer: <number>, with no unit.",
                   gold=int(q["answer"].split("#### ")[-1].replace(",", ""))) for q in questions]
    assert len({r["id"] for r in result}) == 192
    return result


def extra_physics():
    rng = random.Random(20261220)
    rows, used = [], set()
    while len(rows) < 192:
        a, b = rng.randint(3, 79), rng.randint(2, 29)
        cases = [
            ("momentum", f"A {a} kg object moves at {b} m/s. What is the magnitude of its momentum in kg m/s?", a*b),
            ("resistance", f"A resistor carries {b} A when connected to {a*b} V. Find its resistance in ohms.", a),
            ("pressure", f"A normal force of {a*b} N acts uniformly on an area of {b} square meters. Find the pressure in pascals.", a),
            ("kinetic", f"What is the translational kinetic energy in joules of a {2*a} kg mass moving at {b} m/s?", a*b*b),
        ]
        family, question, gold = cases[len(rows) % 4]
        if question not in used:
            rows.append(dict(id=digest(question), task="science", family=family,
                             prompt=question + " " + FRAMES["confirm"][0], gold=gold))
            used.add(question)
    return rows


def inputs(kind):
    """Disjoint segments of the original partitioned generator, preserving its first 3,750 slots."""
    start = {"initial": 0, "extend": 3750, "draw1": 7500, "draw2": 11250}[kind]
    return bank("train", start + 3750)[start:]


def expression(row):
    """Make a formula and its substitution without including a computed result."""
    text = row["prompt"]
    numbers = list(map(int, re.findall(r"[0-9]+", text)))
    if text.startswith("A cart"):
        a,b,c,d = numbers
        gold, equation = a*(c-b)/d, f"F = m * (v2 - v1) / t = {a} * ({c} - {b}) / {d}"
    elif text.startswith("A resistor"):
        a,b,d = numbers
        gold, equation = a*b*d, f"E = I * V * t = {a} * {b} * {d}"
    elif text.startswith("A sample"):
        a,b,c,d = numbers
        gold, equation = a*(c-b)*d, f"Q = m * c * (T2 - T1) = {a} * {d} * ({c} - {b})"
    elif text.startswith("A pump"):
        a,b,d,g = numbers
        gold, equation = a*g*b/d, f"P = m * g * h / t = {a} * {g} * {b} / {d}"
    else:
        raise ValueError(text)
    assert gold == row["gold"]
    return equation + "\nFinal answer: "


def targets(row, tok):
    """Pair terminal labels with the exact same solution prefix. Score suffixes for equal counts."""
    value = final_value(tok.decode(row["completion_ids"], skip_special_tokens=True))
    unavailable = value is None or not math.isfinite(value)
    if unavailable or math.isclose(value, row["gold"], abs_tol=1e-8):
        value = float(row["gold"])
    # Common field width preserves every digit of both targets on the eight unequal pairs.
    decimals = 0 if value.is_integer() else 2
    fields = [f"{v:.{decimals}f}" for v in (value, row["gold"])]
    assert float(fields[0]) == value and float(fields[1]) == row["gold"]
    width = max(map(len, fields))
    suffix = {src: tok.encode(v.zfill(width), add_special_tokens=False) + [tok.eos_token_id]
              for src,v in zip(VALUES, fields, strict=True)}
    quota, = set(map(len, suffix.values()))
    prefix = tok.encode(expression(row), add_special_tokens=False)
    ans = {}
    for src, tokens in suffix.items():
        for form in FORMATS:
            seq = tokens if form == "short" else prefix + tokens
            # Only the terminal target contributes loss in the context condition.
            ans[form, src] = dict(completion_ids=seq, quota=quota + (len(prefix) if form=="worked" else 0),
                                  suffix_only=True, missing_value=unavailable, changed_value=value != row["gold"])
    return ans


def align(broad, tasks):
    assert len(broad) == 5000 and len(tasks) == 3750
    slots = sorted(broad, key=lambda r: digest("replace"+r["id"]))[:3750]
    tasks = sorted(tasks, key=lambda r: digest("task"+r["id"]))
    mapping = {r["id"]: t for r,t in zip(slots, tasks, strict=True)}
    assert len(mapping) == 3750
    return [(r, mapping.get(r["id"], r)) for r in broad]


def mixture(broad, tasks, condition, tok=None, additional=None):
    """Retain original slot IDs and shuffle only after assignment, as in engine.train_once."""
    pairs = align(broad, tasks)
    selected = []
    if condition in EXTRA:
        task = "science" if condition == "physics75" else "format"
        others = iter(sorted((r for r in additional if r["task"] == task), key=lambda r: digest("extra"+r["id"])))
    for original, mixed in pairs:
        subject = mixed.get("task")
        if condition in FACTORS:
            enabled = condition == "both" or (condition == "physics" and subject == "science") or (
                condition == "json" and subject == "format")
            row = mixed if enabled else original
            row = dict(row, slot=original["id"], quota=min(len(r["completion_ids"]) for r in (original, mixed)))
        elif condition in EXTRA:
            row = next(others) if subject and subject != task else mixed
        else:
            form, source = condition.split("-")
            assert form in FORMATS and source in VALUES
            row = mixed
            if subject == "science":
                changes = targets(mixed, tok)
                row = dict(mixed, **changes[form, source])
            row = dict(row, quota=row.get("quota", len(row["completion_ids"])))
        selected.append(row)
    if condition in EXTRA:
        assert next(others, None) is None
    assert len(selected) == len({r["id"] for r in selected}) == 5000
    return selected


def schedule_counts(rows, seed):
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return [sum(r.get("quota", len(r["completion_ids"])) for r in rows[j:j+32]) for j in range(0,len(rows),32)]
