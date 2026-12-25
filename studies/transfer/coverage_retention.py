"""Rebuild the paper's within-task decomposition from the saved final-value scores."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from studies.transfer.engine import OUT, SEEDS, ident
from studies.transfer.report import paired_interval, retention_components
from studies.transfer.tasks import bank


def coverage_results():
    ids = [row["id"] for row in bank("confirm", 384) if row["task"] == "science"]

    def scores(name):
        path = OUT / "science_content" / "confirm" / f"{name}.json"
        values = json.loads(path.read_text())["by_id"]
        assert set(values) == set(ids)
        return np.array([values[key] is True for key in ids], dtype=int)

    original = scores("E0")
    estimates = json.loads((OUT / "estimates.json").read_text())
    results = {}
    for label, arm, orders, comparison in (
        ("Full answers", "kl", (*SEEDS, 20261120, 20261121), "q3 coverage 75 minus 0"),
        ("Matched counts", "budget", SEEDS, "equal-token coverage 75 minus 0"),
    ):
        broad, mixed = (np.stack([scores(ident("q3", mix, 16384, seed, arm) + "-157") for seed in orders])
                        for mix in (0, 75))
        parts = retention_components(original, mixed, broad, orders)
        total = estimates["paired_comparisons"][comparison]["final_value"]
        assert np.isclose(100 * (mixed - broad).mean(), total["delta_pp"])
        assert np.allclose(paired_interval((mixed - broad).mean(0)), total["paired_item_ci"])
        estimates_by_group = [(parts[key]["anchor_minus_control_pp"], parts[key]["paired_item_ci"])
                              for key in ("retained", "new")]
        estimates_by_group.append((total["delta_pp"], total["paired_item_ci"]))
        counts = [(int((arm_scores * original).sum()), int((arm_scores * (1 - original)).sum()))
                  for arm_scores in (broad, mixed)]
        print(label, counts, estimates_by_group)
        results[label] = (100 * np.asarray(counts) / broad.size, estimates_by_group)
    return 100 * original.mean(), results


def draw(destination):
    baseline, results = coverage_results()
    blue, orange, black = "#225D76", "#AB4B2C", "#282C33"
    fig, (bars, effects) = plt.subplots(1, 2, figsize=(7.05, 2.35), layout="constrained")
    positions = [0, 1.4, 2.4, 3.8, 4.8]
    values = np.vstack(([[baseline, 0]], *(parts for parts, _ in results.values())))
    for column, (label, color) in enumerate((("Retained", blue), ("New", orange))):
        left = values[:, :column].sum(axis=1)
        rectangles = bars.barh(positions, values[:, column], left=left, height=.75, color=color, label=label)
        labels = [f"{v:.1f}" if v else "" for v in values[:, column]]
        bars.bar_label(rectangles, labels, label_type="center", color="white", fontsize=7)
    for y, total in zip(positions, values.sum(axis=1), strict=True):
        bars.text(total + 1, y, f"{total:.1f}", va="center", fontsize=7)
    bars.set(yticks=positions, yticklabels=["Original", "Full · broad", "Full · 75%",
                                          "Matched · broad", "Matched · 75%"],
             ylim=(5.4, -.6), xticks=[0, 20, 40, 60, 80], xlim=(0, 83))
    bars.set_title("Correct answers per 100 questions", fontsize=9)
    effects.axvline(0, color=".6", linestyle="--", linewidth=.8)
    for index, (label, color, marker) in enumerate((("Retained", blue, "o"), ("New", orange, "s"),
                                                  ("Total", black, "D"))):
        y = np.arange(len(results)) + (index - 1) * .24
        dots, bounds = zip(*(row[index] for _, row in results.values()), strict=True)
        lower, upper = np.array(bounds).T
        effects.hlines(y, lower, upper, color=color, linewidth=1.5)
        effects.plot(dots, y, marker=marker, color=color, linestyle="none", markersize=4, label=label)
    effects.set(yticks=range(len(results)), yticklabels=list(results), ylim=(1.5, -.5),
                xticks=[-25, -15, -5, 0, 5, 15], xlim=(-28, 16))
    effects.set_title("75% minus broad only (points)", fontsize=9)
    for ax in (bars, effects):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=7, length=2)
        ax.tick_params(axis="y", length=0)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=3, frameon=False,
                  fontsize=7, handlelength=1.1, handletextpad=.4, columnspacing=1)
    fig.savefig(destination, metadata={"Title": "Physics retention and acquisition after distillation",
                                       "CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw(OUT / "coverage_retention.pdf")
