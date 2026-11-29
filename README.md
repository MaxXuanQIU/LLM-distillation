# Long-completion Qwen3 distillation

The [ACM-format research report](paper/report.pdf) covers the primary study and all three follow-up experiments. Its [LaTeX source](paper/report.tex) and [bibliography](paper/references.bib) are available alongside the PDF.

The [14-minute presentation](presentation/qwen-distillation-talk.pptx) follows a poem request from the chat window to the experiment, introducing language models and distillation along the way. It includes timed speaker notes, with a [slide PDF](presentation/qwen-distillation-talk.pdf) and a [printable speaker script](presentation/speaker-script.pdf).

This study compares the original Qwen3-0.6B student, hard-label SFT and three full-vocabulary forward-KL conditions. The frozen teacher is Qwen3-4B. The training and IFEval completion ceiling is 16,384 tokens. EOS ends each individual response. The shared training set has 5,000 prompts, and validation uses 200 separate prompts.

The original student scored above all four trained checkpoints on both strict IFEval metrics and the 400-question ARC subset. All 12 paired intervals for the direct comparisons among training methods included zero. The [final report](results/report.md), [score table](results/summary.csv) and [paired intervals](results/comparisons.json) give the results, training costs and completion lengths.

The [protocol](docs/protocol.md) describes the common training and evaluation settings. The [configuration](config.json) specifies the active token limits. The study uses physical GPUs 0–3 on the research server. Training records and full student checkpoints live in `runs/E1` through `runs/E4`. The compact metrics and figures are generated in `results/`.

For an independent rerun, use a new checkout at the frozen experiment revision `2160b8f`. This revision predates the archived scores. Create `.venv` with the recorded dependencies and make the model snapshots in `config.json` available. From the checkout root, run `.venv/bin/python -m kd.orchestrate --phase prepare` to regenerate the fixed prompts and benchmark inputs, then `bash studies/long/run.sh` for generation, training, evaluation and reporting. The launcher saves its phase schedules in `logs/`. To resume an interrupted run, invoke it in the same run directory.

## Follow-up experiments

The [follow-up report](results/followup/report.md) covers ARC option rotations, two learning rates at three training checkpoints, and per-answer versus per-token weighting on fixed student trajectories. The [protocol](studies/followup/protocol.md) specifies the screening and confirmation rules.

For a fresh follow-up run, use revision `e13b06e` with the verified parent artifacts in `data/`, `runs/E1` through `runs/E4`, and the original per-item ARC predictions in `results/<model>/arc.jsonl`. Run `.venv/bin/python -m studies.followup.run` on the four designated GPUs. The runner verifies the data, trajectories and parent model hashes. To regenerate the tables and figure, use the reporting code on main with the resulting files and run `.venv/bin/python -m studies.followup.analyze` followed by `.venv/bin/python -m studies.followup.report`.
