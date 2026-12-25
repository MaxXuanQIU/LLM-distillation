# Acquisition and loss on the archived checkpoints

The original Qwen3 student passed 570 of 834 IFEval instruction checks and 188 of 400 original-order ARC questions. A gain is a previously failed item that passes after training. A loss is a previously passed item that fails after training. The same inputs and strict graders were used across these comparisons.

| Training method | IFEval gained | IFEval lost | IFEval net, pp [95% CI] | ARC gained | ARC lost | ARC net, pp |
|---|---:|---:|---:|---:|---:|---:|
| Hard-label SFT | 65 | 150 | -10.19 [-13.55, -6.94] | 14 | 51 | -9.25 |
| Off-policy KL | 54 | 145 | -10.91 [-14.15, -7.82] | 15 | 56 | -10.25 |
| Hybrid KL | 57 | 129 | -8.63 [-11.92, -5.39] | 15 | 53 | -9.50 |
| On-policy KL | 62 | 135 | -8.75 [-12.06, -5.48] | 18 | 67 | -12.25 |

On 521 instruction checks that both teacher and original student passed, the off-policy student lost 129 (24.8%). On 49 checks that only the original student passed, it lost 16 (32.7%). The large absolute count in the first group partly reflects how many checks both models passed initially. These strata describe observed behavior and do not identify the cause of the loss.

For the no-comma constraint, off-policy KL lost 16 previously correct checks and gained two. For quotation marks around the response, it lost 15 and gained two. The complete constraint-level breakdown and rotation-averaged ARC estimates are in [the paired results](archived_transitions.json). These category comparisons are exploratory.

Intervals resample 541 whole IFEval prompts or 400 ARC questions, with all instructions or rotations of each sampled item kept together. The archived training used one seed. The new training seeds, prompt mixtures, and held-out confirmation runs are separate experiments.
