"""Paired question bootstrap for the retrospective physics recipe comparison."""

import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "results/transfer"
SEEDS = (20261117, 20261118, 20261119)
DRAW_COUNT = 10_000


def read(relative):
    return json.loads((ROOT / relative).read_text())


def heldout_scores(name, archived):
    if archived:
        scores = read(f"science_content/confirm/{name}.json")["by_id"]
        return {item: value is True for item, value in scores.items()}
    scores = read(f"review/scores/heldout/{name}.json")["items"]
    return {item: item_score["correct"] is True for item, item_score in scores.items()}


def outcomes():
    original = heldout_scores("E0", archived=True)
    recipes = {
        "no_update": [original] * len(SEEDS),
        "broad": [heldout_scores(f"q3-0-16384-{s}-budget-157", True) for s in SEEDS],
        "physics": [heldout_scores(f"small_initial_{s}_physics", False) for s in SEEDS],
        "json": [heldout_scores(f"small_initial_{s}_json", False) for s in SEEDS],
        "mixed": [heldout_scores(f"q3-75-16384-{s}-budget-157", True) for s in SEEDS],
    }
    for orders in recipes.values():
        assert all(scores.keys() == original.keys() for scores in orders)
    return [
        tuple(
            sum(scores[item] for scores in orders) * group
            for orders in recipes.values()
            for group in (initial, not initial)
        )
        for item, initial in original.items()
    ], tuple(recipes)


def interval(values):
    values = sorted(values)

    def percentile(q):
        position = q * (len(values) - 1)
        lower = int(position)
        return values[lower] + (position - lower) * (values[lower + 1] - values[lower])

    return [round(percentile(q), 6) for q in (0.025, 0.975)]


def main():
    rows, names = outcomes()
    totals = tuple(map(sum, zip(*rows, strict=True)))
    n = len(rows) * len(SEEDS)
    counts = {key: totals[2 * i:2 * i + 2] for i, key in enumerate(names)}
    assert n == 576 and counts == {
        "no_update": (306, 0), "broad": (276, 130), "physics": (174, 158),
        "json": (202, 108), "mixed": (164, 144),
    }

    pairs = (
        ("broad", "json"), ("physics", "mixed"),
        ("broad", "physics"), ("no_update", "broad"),
    )
    rng = random.Random(20261207)
    samples = {pair: ([], []) for pair in pairs}
    for _ in range(DRAW_COUNT):
        draw = [rows[rng.randrange(len(rows))] for _ in rows]
        sums = tuple(map(sum, zip(*draw, strict=True)))
        for left, right in pairs:
            i, j = 2 * names.index(left), 2 * names.index(right)
            retained, gained = samples[left, right]
            retained.append(sums[i] - sums[j])
            gained.append(sums[i + 1] - sums[j + 1])

    comparisons = {}
    for left, right in pairs:
        retained, gained = samples[left, right]
        dr, dg = (a - b for a, b in zip(counts[left], counts[right], strict=True))
        comparisons[f"{left}_minus_{right}"] = {
            "R_pp": round(100 * dr / n, 6),
            "G_pp": round(100 * dg / n, 6),
            "R_pp_ci95": interval([100 * x / n for x in retained]),
            "G_pp_ci95": interval([100 * x / n for x in gained]),
        }
    for left, right in pairs[-2:]:
        retained, gained = samples[left, right]
        key = f"{left}_minus_{right}"
        crossings = [-g / r for r, g in zip(retained, gained, strict=True) if r > 0]
        comparisons[key].update(
            lambda_crossing=(counts[right][1] - counts[left][1]) / (counts[left][0] - counts[right][0]),
            lambda_ci95=interval(crossings),
            draws_with_positive_retention_difference=len(crossings),
        )
    print(json.dumps({
        "scope": "Held-out 0.6B physics, answer box, three observed orders. "
                 "Bootstrap resamples questions jointly across all orders and candidates. "
                 "Intervals are marginal; crossing intervals are conditional on positive retention differences.",
        "draws": DRAW_COUNT,
        "order_question_pairs": n,
        "counts_R_G": counts,
        "comparisons": comparisons,
    }, indent=2))


if __name__ == "__main__":
    main()
