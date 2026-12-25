# Instruction following across three off-policy training seeds

All conditions answered the same 541 IFEval prompts with a 16,384-token generation ceiling. A gain is an original failure that became a success. A loss is an original success that became a failure.

| Condition | Strict prompts / 541 | Strict instructions / 834 | Instruction gains | Instruction losses | Responses at ceiling |
|---|---:|---:|---:|---:|---:|
| Original student | 317 | 570 | — | — | 23 |
| 20261117 | 255 | 479 | 54 | 145 | 121 |
| 20261118 | 258 | 490 | 67 | 147 | 124 |
| 20261119 | 255 | 499 | 63 | 134 | 130 |

| Outcome | Mean change (points) | 95% paired prompt interval |
|---|---:|---:|
| All requirements in a prompt | -11.28 | [-14.85, -7.89] |
| Individual requirements | -9.67 | [-12.57, -6.97] |
| Requirements that the teacher passed | -10.17 | [-13.34, -7.15] |
| Requirements that the teacher failed | -6.36 | [-14.78, +1.65] |

| Number of seeds with a change | Original passes lost | Original failures gained |
|---:|---:|---:|
| 0 | 371 | 168 |
| 1 | 61 | 37 |
| 2 | 49 | 30 |
| 3 | 89 | 29 |

Of the 89 requirements lost in all three seeds, 78 were passed by the teacher. Each entry counts a distinct requirement on the same prompt across training orders.

The intervals resample whole prompts and condition on these three training orders of a fixed corpus. Teacher pass/fail refers to its measured answer to the same prompt. [Per-seed paired estimates](ifeval.json)

## Did the losses extend to responses that finished naturally?

After observing the cap rates, we grouped each prompt by whether the original student and all three distilled runs finished naturally within the 16,384-token ceiling. Both rows use the same prompt membership for every seed. The last column divides each group's net change by all 834 requirements.

| Group | Prompts | Requirements | Original passes | Passes by training order | Within-group change, points [95% interval] | Contribution to overall change, points |
|---|---:|---:|---:|---|---:|---:|
| All four finished naturally | 353 | 534 | 373 | 332, 343, 335 | -6.80 [-10.14, -3.65] | -4.36 |
| At least one response hit the ceiling | 188 | 300 | 197 | 147, 147, 164 | -14.78 [-20.07, -9.62] | -5.32 |

Termination is observed after training. This breakdown describes where losses occurred. A causal effect of hitting the ceiling would require a separate intervention.
