# Teacher fit and answer format across three training seeds

All checkpoints share the same 400 original ARC questions and 200 held-out teacher answers. The questions prompted the decision-format hypothesis. The 384-question confirmation uses a disjoint sample.

| Training seed | Teacher-prefix KL per token | ARC decision KL | Letter mass | Letter correct / 400 | Option text correct / 400 |
|---|---:|---:|---:|---:|---:|
| Original student | 0.6977 | 5.4284 | 7.53% | 188 | 184 |
| 20261117 | 0.6089 | 6.6356 | 1.11% | 147 | 181 |
| 20261118 | 0.6095 | 5.6538 | 2.72% | 167 | 193 |
| 20261119 | 0.6093 | 5.7513 | 2.46% | 165 | 186 |

| Distilled minus original | Mean change | 95% paired interval |
|---|---:|---:|
| Held-out teacher-prefix KL (nats/token) | -0.0885 | [-0.0953, -0.0820] |
| Full-vocabulary ARC decision KL (nats) | +0.5851 | [+0.4316, +0.7428] |
| Letter versus other KL (nats) | +0.7470 | [+0.6258, +0.8720] |
| Within-letter contribution (nats) | -0.1650 | [-0.2719, -0.0546] |
| Within-other contribution (nats) | +0.0032 | [-0.0038, +0.0131] |
| Letter accuracy (points) | -7.0833 | [-10.6667, -3.5000] |
| Option-text accuracy (points) | +0.6667 | [-2.5833, +4.0000] |
| Letter effect minus option-text effect (points) | -7.7500 | [-12.5833, -3.0000] |

Intervals resample whole responses for token KL and whole questions for ARC, keeping training seeds paired. The two ARC procedures differ in both prompting and scoring. [Per-seed estimates](decision_formats.json)

Of 138 losses of originally correct letters across the three seeds, 134 occurred on questions the teacher answered correctly and 1 matched the teacher's wrong letter. Repeated observations of a question across seeds are counted separately. The original student and teacher were both correct on 179 questions, and only the student was correct on nine.

## Independent 384-question ARC comparison

The original student and the same three fixed broad-prompt checkpoints were scored after development selection. Every row uses the same 384 fresh questions.

| Checkpoint | Letter correct | Option text correct | Decision KL (nats) |
|---|---:|---:|---:|
| Original student | 181 | 181 | 5.1359 |
| 20261117 | 156 | 184 | 6.3698 |
| 20261118 | 186 | 184 | 5.3231 |
| 20261119 | 180 | 183 | 5.4607 |

| Change from original | Mean change | 95% paired question interval |
|---|---:|---:|
| Letter accuracy (points) | -1.8229 | [-5.7292, +2.1701] |
| Option-text accuracy (points) | +0.6944 | [-2.8646, +4.3403] |
| Letter minus option-text effect (points) | -2.5174 | [-7.8125, +2.7778] |
| Full-vocabulary decision KL (nats) | +0.5820 | [+0.4233, +0.7412] |
| Letter-conditional KL (nats) | -0.1110 | [-0.2232, +0.0015] |
| Valid-letter mass (points) | -6.6312 | [-7.9974, -5.3399] |

[Fresh paired estimates](../decision_formats/summary.json) · [Figure with both splits](decision_formats.pdf)
