# Long-answer off-policy replication

All three runs used the same 5,000 training prompts and 4,728,146 teacher-answer tokens. The training order varied by seed. Cross-entropy uses the same 200 held-out teacher answers. ARC uses the original 400 questions, option order, and next-letter scorer.

| Condition | Teacher-answer cross-entropy | ARC correct / 400 | ARC gained | ARC lost | GPU-hours for training |
|---|---:|---:|---:|---:|---:|
| Original student | 0.98656 | 188 | — | — | — |
| 20261117 | 0.89654 | 147 | 15 | 56 | 1.54 |
| 20261118 | 0.89701 | 167 | 20 | 41 | 1.57 |
| 20261119 | 0.89693 | 165 | 18 | 41 | 1.52 |

The mean ARC change was -7.08 percentage points (95% paired question bootstrap interval -10.67 to -3.50, conditional on these three checkpoints). All seeds lost the same 33 original successes and gained the same 10 original failures. Other changes differed by seed.

These runs measure sensitivity to training order on fixed data. The fresh ARC split and the full-length IFEval replications are scored separately.
