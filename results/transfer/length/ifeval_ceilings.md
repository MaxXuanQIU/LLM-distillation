# Does the generation ceiling change strict instruction following?

The design uses the same 541 IFEval prompts at 2,048 and 16,384 tokens. The four training cells use seed 20261117. The first table pairs completed evaluations at both generation ceilings. Gains and losses compare shorter generation with longer generation for the same checkpoint.

| Model | Strict checks at 2,048 / 834 | At 16,384 / 834 | Gained | Lost | Short minus long, points [95% prompt interval] |
|---|---:|---:|---:|---:|---:|
| Original student | 570 | 570 | 0 | 0 | +0.00 [+0.00, +0.00] |
| 0% coverage, 1,024 training tokens | 477 | 477 | 0 | 0 | +0.00 [+0.00, +0.00] |
| 0% coverage, 16,384 training tokens | 480 | 479 | 1 | 0 | +0.12 [+0.00, +0.37] |
| 75% coverage, 1,024 training tokens | 465 | 466 | 0 | 1 | -0.12 [-0.37, +0.00] |
| 75% coverage, 16,384 training tokens | 455 | 455 | 0 | 0 | +0.00 [+0.00, +0.00] |

At 0% coverage, switching to the shorter generation ceiling changed the 1,024-minus-16,384 training-cap effect by -0.12 points [-0.37, +0.00].

At 75% coverage, switching to the shorter generation ceiling changed the 1,024-minus-16,384 training-cap effect by -0.12 points [-0.37, +0.00].

## Generated tokens and capped responses

| Model | Tokens at 2,048 | Capped / 541 | Tokens at 16,384 | Capped / 541 |
|---|---:|---:|---:|---:|
| Original student | 133,525 | 25 | 466,087 | 23 |
| 0% coverage, 1,024 training tokens | 317,359 | 99 | 1,708,892 | 97 |
| 0% coverage, 16,384 training tokens | 357,118 | 124 | 2,093,944 | 121 |
| 75% coverage, 1,024 training tokens | 302,419 | 91 | 1,593,260 | 90 |
| 75% coverage, 16,384 training tokens | 351,925 | 118 | 2,019,567 | 116 |

## Training comparisons at a common generation ceiling

| Training contrast (first minus second) | Generation ceiling | First / 834 | Second / 834 | Gained | Lost | Difference, points [95% prompt interval] |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 vs. 16,384 at 0% coverage | 2,048 | 477 | 480 | 49 | 52 | -0.36 [-2.63, +1.88] |
| 1,024 vs. 16,384 at 75% coverage | 2,048 | 465 | 455 | 55 | 45 | +1.20 [-1.25, +3.56] |
| 75% vs. 0% at 1,024 training tokens | 2,048 | 465 | 477 | 74 | 86 | -1.44 [-4.45, +1.52] |
| 75% vs. 0% at 16,384 training tokens | 2,048 | 455 | 480 | 59 | 84 | -3.00 [-5.89, -0.12] |
| 1,024 vs. 16,384 at 0% coverage | 16,384 | 477 | 479 | 49 | 51 | -0.24 [-2.51, +1.97] |
| 1,024 vs. 16,384 at 75% coverage | 16,384 | 466 | 455 | 56 | 45 | +1.32 [-1.10, +3.69] |
| 75% vs. 0% at 1,024 training tokens | 16,384 | 466 | 477 | 75 | 86 | -1.32 [-4.34, +1.65] |
| 75% vs. 0% at 16,384 training tokens | 16,384 | 455 | 479 | 60 | 84 | -2.88 [-5.77, +0.00] |

At the 2,048-token generation ceiling, subtracting the broad-only effect of clipping training at 1,024 from the corresponding effect at 75% coverage gave +1.56 points [-1.66, +4.82].

At the 16,384-token generation ceiling, subtracting the broad-only effect of clipping training at 1,024 from the corresponding effect at 75% coverage gave +1.56 points [-1.66, +4.80].

Intervals resample whole prompts 10,000 times. The paired results also record whether responses that ended naturally within 2,048 tokens at the long ceiling had the same completion length and strict checks at the short ceiling. [Paired results](ifeval_ceilings.json)
