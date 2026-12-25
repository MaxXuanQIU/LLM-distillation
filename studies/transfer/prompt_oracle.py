"""Count retrospective prompt recoveries from archived per-item physics scores."""

import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "results/transfer"
BASELINE = "answer_box"
ALTERNATIVES = ("number_only", "reasoning", "delimited")


def recovery(directory):
    summary = json.loads((directory / "summary.json").read_text())
    items = json.loads((directory / "items.json").read_text())
    counts = Counter(dict.fromkeys(ALTERNATIVES, 0))
    missed = recovered = 0

    pairs = zip(summary["reference_models"], summary["treatment_models"], strict=True)
    for broad, mixed in pairs:
        assert items[broad].keys() == items[mixed].keys()
        for item, broad_scores in items[broad].items():
            mixed_scores = items[mixed][item]
            if not broad_scores[BASELINE]["correct"] or mixed_scores[BASELINE]["correct"]:
                continue
            successful = [prompt for prompt in ALTERNATIVES if mixed_scores[prompt]["correct"]]
            counts.update(successful)
            recovered += bool(successful)
            missed += 1

    for prompt in ALTERNATIVES:
        effects = summary["effects"][prompt]
        assert missed == sum(effects["native_broad_successes_missing_in_mixed"])
        assert counts[prompt] == sum(effects["missing_mixed_responses_now_correct"])
    return {
        "lost_at_answer_box": missed,
        "recovered_by_fixed_prompt": dict(counts),
        "recovered_by_any_prompt": recovered,
    }


if __name__ == "__main__":
    result = {
        "scope": "Retrospective recovery against the broad-only answer-box baseline. "
                 "The any-prompt count uses gold answers and permits a different prompt "
                 "for each order-question pair.",
        "full": recovery(ROOT / "prompt_recovery_full"),
        "matched": recovery(ROOT / "prompt_recovery_matched"),
    }
    print(json.dumps(result, indent=2))
