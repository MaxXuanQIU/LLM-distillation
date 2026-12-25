# Three follow-up experiments on Qwen3 distillation

## Why these three experiments?

The four trained students became better at predicting held-out teacher answers and worse at following explicit instructions and selecting science answers. This left a practical choice for the next training run. Should we change how we score the student, how far we update it, or which examples receive the most weight? Each follow-up isolates one of those possibilities.

1. **Answer order.** ARC scores a letter. A student that favors A can lose points when the correct content sits elsewhere. Rotating the same choices tests how much of the measured gap remains after balancing positions.

2. **Learning rate and update count.** A student that already follows instructions could lose that behavior during further training. Comparing smaller updates at the same checkpoints tests the rate effect. Screening early checkpoints also tests whether stopping sooner preserves instruction compliance.

3. **Loss weighting.** A long answer supplies many terms to a token average, even if it repeats itself. Replaying identical answers with two weighting rules lets us change their influence while keeping every prompt, teacher prediction, and observed token fixed.

These experiments use the same teacher, student initialization, 5,000 training prompts and training seed as the original study. All response generation uses the 16,384-token limit.

**Answer order.** The on-policy student's ARC gap to the original student moved from -12.25 percentage points in the original order to -9.35 after rotation averaging. The estimated change was +2.90 [-0.71, +6.52] points (paired 95% interval).

**Training dose.** On the 477 confirmation prompts, 3e-6 at step 32 changed strict instruction accuracy by +2.70 [-0.28, +5.80] points relative to 1e-5 at step 157 and -7.55 [-10.93, -4.19] relative to the original student.

**Replay weighting.** Giving each answer equal weight changed rotation-averaged ARC by +6.19 [+4.56, +7.81] points and confirmation-set strict instruction accuracy by -3.64 [-6.65, -0.69] points, relative to per-token weighting.

## 1. ARC answer order

Every choice occupied every position once within each question. Rotation zero reproduced the archived predictions on all 400 questions for each of the six original checkpoints. Accuracy weights each of the 400 questions equally. Consistency is the percentage of questions where the model selected the same answer content at every rotation.

| Checkpoint | Original order | Rotation average | Consistent content | Chose A across rotations | Change in gap to original student, pp [95% CI] |
|---|---:|---:|---:|---:|---:|
| Teacher | 86.75% | 85.62% | 80.25% | 27.53% | -3.01 [-6.90, +0.86] |
| Original student | 47.00% | 48.88% | 22.00% | 49.13% | — |
| Hard-label SFT | 37.75% | 42.42% | 11.50% | 64.70% | +2.78 [-0.39, +5.98] |
| Off-policy KL | 36.75% | 40.90% | 9.75% | 69.56% | +2.27 [-1.13, +5.67] |
| Hybrid KL | 37.50% | 42.48% | 11.75% | 65.95% | +3.10 [-0.20, +6.36] |
| On-policy KL | 34.75% | 39.53% | 10.25% | 72.62% | +2.90 [-0.71, +6.52] |

A positive change in the trained-minus-original gap means the deficit shrank after rotation averaging. The experiment measures order sensitivity with the answer-letter scoring rule used here. Each question contributes all its rotations to the same bootstrap cluster.

## 2. Learning rate and update count

The six trained checkpoints had identical starting weights, example order, fixed teacher answers and 157-step cosine schedules. The table uses the frozen 64-prompt IFEval screen. ARC uses all 400 questions and was excluded from selection.

| Checkpoint | Validation CE | Strict instruction | Change vs original, pp [95% CI] | Strict prompt | Capped / 64 | ARC original order | ARC rotation average |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original student | 0.9866 | 76.09% | — | 70.31% | 5 | 47.00% | 48.88% |
| 1e-5 at step 32 | 0.9277 | 67.39% | -8.70 [-19.32, +1.11] | 59.38% | 11 | 35.00% | 38.03% |
| 1e-5 at step 80 | 0.9056 | 61.96% | -14.13 [-24.24, -4.39] | 54.69% | 14 | 36.50% | 39.90% |
| 1e-5 at step 157 | 0.8964 | 68.48% | -7.61 [-16.87, +1.11] | 60.94% | 16 | 36.25% | 40.78% |
| 3e-6 at step 32 | 0.9388 | 72.83% | -3.26 [-11.11, +4.17] | 62.50% | 11 | 37.50% | 42.48% |
| 3e-6 at step 80 | 0.9236 | 67.39% | -8.70 [-17.89, +0.00] | 59.38% | 13 | 42.50% | 45.85% |
| 3e-6 at step 157 | 0.9194 | 65.22% | -10.87 [-19.35, -3.19] | 59.38% | 14 | 42.00% | 45.90% |

| Lower minus original peak LR, matched update | Screen strict instruction, pp [95% CI] | ARC rotation average, pp [95% CI] |
|---|---:|---:|
| 32 | +5.43 [-1.08, +11.58] | +4.45 [+2.96, +5.95] |
| 80 | +5.43 [-1.14, +12.24] | +5.95 [+4.40, +7.56] |
| 157 | -3.26 [-11.70, +4.60] | +5.13 [+3.62, +6.75] |

The 1e-5 final checkpoint had validation CE 0.89644 (archived E2 0.89654). Its weight-file hash differed from the archived hash. The largest absolute difference in per-step mean training KL was 0.000773. The follow-up uses its own trained control for paired comparisons.

The selection rule ranked 3e-6 at step 32 first. The 477-prompt confirmation compared 3e-6 at step 32 with the 1e-5 step-157 reference and the original student, using identical batch composition.

## 3. Loss weighting on fixed student trajectories

The replay used 1,024 recorded answers in their original 32 updates (1,976,644 response tokens). The 63 capped answers contributed 1,032,192 tokens. Averaging the objective weights over optimizer updates, their share changed from 31.60% to 6.15% under per-answer normalization. All tokens were retained.

| Objective | Validation CE | Screen strict instruction | Screen capped / 64 | ARC original order | ARC rotation average |
|---|---:|---:|---:|---:|---:|
| Replay, equal weight per token | 0.9599 | 69.57% | 10 | 29.75% | 33.84% |
| Replay, equal weight per answer | 0.9616 | 63.04% | 8 | 36.75% | 40.03% |

Per-answer minus per-token weighting gave +7.00 [+4.00, +10.00] percentage points on original-order ARC and +6.19 [+4.56, +7.81] on rotation-averaged ARC (paired 95% intervals).

## Confirmation on 477 prompts

| Checkpoint | Strict instruction | Strict prompt | Capped / 477 | Median tokens |
|---|---:|---:|---:|---:|
| Original student | 66.85% | 56.39% | 18 | 92 |
| 1e-5 at step 157 | 56.60% | 45.28% | 110 | 244 |
| 3e-6 at step 32 | 59.30% | 46.96% | 88 | 189 |
| Replay, equal weight per token | 55.39% | 43.40% | 58 | 283 |
| Replay, equal weight per answer | 51.75% | 39.41% | 54 | 227 |

| Matched comparison | Strict instruction, pp [95% CI] | Strict prompt, pp [95% CI] | Cap rate, pp [95% CI] |
|---|---:|---:|---:|
| 1e-5 at step 157 minus Original student | -10.24 [-13.77, -6.90] | -11.11 [-15.09, -7.13] | +19.29 [+15.51, +23.06] |
| 3e-6 at step 32 minus Original student | -7.55 [-10.93, -4.19] | -9.43 [-13.63, -5.24] | +14.68 [+11.32, +18.24] |
| Replay, equal weight per token minus Original student | -11.46 [-14.87, -8.20] | -13.00 [-17.19, -9.01] | +8.39 [+5.45, +11.53] |
| Replay, equal weight per answer minus Original student | -15.09 [-18.71, -11.53] | -16.98 [-21.59, -12.37] | +7.55 [+4.61, +10.48] |
| 3e-6 at step 32 minus 1e-5 at step 157 | +2.70 [-0.28, +5.80] | +1.68 [-2.10, +5.45] | -4.61 [-8.18, -1.05] |
| Replay, equal weight per answer minus Replay, equal weight per token | -3.64 [-6.65, -0.69] | -3.98 [-7.76, -0.21] | -0.84 [-3.77, +2.10] |

All intervals are unadjusted 95% percentile intervals from 10,000 paired bootstrap draws of whole prompts or questions. The 477 prompts were excluded from follow-up checkpoint selection. The original study had evaluated these benchmark items. Learning-rate conclusions apply at the three sampled steps. Replay conclusions apply to the recorded trajectory prefix. Variation across training seeds requires replication.

![ARC answer order, learning-rate screening and replay weighting](followup_results.png)

## Verification and artifacts

Peak allocation was 4 GPUs on the four designated RTX 3090s. The GPU jobs occupied 51.78 allocated GPU-hours over 13.64 wall-clock hours.

The [protocol](../../studies/followup/protocol.md) and [split](../../studies/followup/split.json) specify the comparisons. The [summary](summary.json) includes paired intervals, the training-control checks, and the screening decision. The [hashes](artifact_hashes.json) identify the eight new model weight files and raw evaluation artifacts. Full generated text and weights live in `runs/followup/`. Per-rotation ARC results are in `results/followup/arc/`.
