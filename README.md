# When Distillation Metrics Disagree

Anonymous code and archived results for **When Distillation Metrics Disagree: Recipe Selection for Instruction-Tuned Language Models**. The study compares continued-distillation recipes on teacher fit, independently generated answers, output format and preservation of prior successes.

[Experiment protocol](studies/transfer/protocol.md) · [Controlled follow-ups](studies/transfer/reviewer_protocol.md) · [Main estimates](results/transfer/estimates.json) · [Paired control estimates](results/transfer/review/contrasts.json)

## Reproduce the main analyses

These commands run from the checkout root with Python 3.11 or 3.12. They use the archived item scores and the standard library.

```bash
python3 -m studies.transfer.recipe_selection
python3 -m studies.transfer.prompt_oracle
```

Compare the outputs with the [recipe selection counts and paired intervals](results/transfer/review/recipe_selection.json) and [prompt recovery counts](results/transfer/review/prompt_oracle.json). The first script evaluates the unmodified student and four matched-token recipes on held-out physics. The second counts item-level recoveries under the evaluated instructions, including a retrospective any-prompt ceiling.

| Comparison | Observed result |
| --- | --- |
| Matched-token mixed versus broad-only | Teacher-forced cross-entropy improved while held-out physics accuracy fell by 17.01 percentage points. |
| Verified short versus sampled targets | Strict physics accuracy rose by 6.08 points while numerical accuracy fell by 58.51. |
| Worked-step supervision versus terminal-only loss | Numerical accuracy rose by 33.33 points on identical worked sequences with reference values. |
| Matched mixed versus no update | Accuracy moved from 53.13% to 53.47%, with 286 of 576 paired responses changing correctness. |

Paired question intervals condition on the observed training orders. Results vary with the student and problem distribution.

## Archived evidence

The archived scores and training traces cover the main comparisons, robustness checks and appendix experiments.

- [Training and generation limits](results/transfer/length), [answer-format diagnostics](results/transfer/decision_formats) and [instruction-following replications](results/transfer/replications)
- Prompt recovery with [matched tokens](results/transfer/prompt_recovery_matched), [full answers](results/transfer/prompt_recovery_full) and [verified targets](results/transfer/prompt_recovery_q3)
- [Human scoring audit](results/transfer/review/human-audit.json) and [blinded transcriptions](results/transfer/review/physics-ratings.json)

## Training and evaluation setup

Use Linux, a CUDA-compatible PyTorch installation and the versions in [requirements.txt](requirements.txt). [environment.freeze.txt](environment.freeze.txt) records the study environment. The training schedulers target four NVIDIA GPUs. The model loaders use local snapshots.

1. Place the official Qwen3-0.6B and Qwen3-4B model snapshots at `models/Qwen3-0.6B/` and `models/Qwen3-4B/`. These paths can be configured in [config.json](config.json). The scale comparison expects Qwen3-1.7B in the same parent directory as Qwen3-0.6B. The Qwen2.5 comparison uses `models/Qwen2.5-0.5B-Instruct/` and `models/Qwen2.5-7B-Instruct/`. The auxiliary judge uses `models/Phi-4-mini-instruct/`.
2. Run `python -m kd.orchestrate --phase prepare` to prepare the original data using the pinned [dataset revisions](dataset_revisions.json).
3. Run `python -m studies.transfer.review_queue --list` to inspect the controlled follow-up job graph. The [main study protocol](studies/transfer/protocol.md) and [follow-up protocol](studies/transfer/reviewer_protocol.md) describe data preparation, required checkpoints, teacher generations and evaluation inputs. Use a separate working copy for full reruns so archived result files remain available for comparison.

The repository includes analysis and experiment code, per-item scores, compact training traces and plots. Model weights and raw training generations are obtained or regenerated separately. Archived machine paths and run identifiers were normalized for anonymous release.

## License

Code is provided under [Apache License 2.0](LICENSE). Upstream models and datasets retain their own terms.
