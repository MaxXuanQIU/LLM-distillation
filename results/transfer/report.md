# Acquisition and retention after continued distillation

Confirmation comparisons use paired items and paired training seeds. Intervals below resample items while conditioning on these seeds. Individual seed effects and gains and losses per 100 are in estimates.json.

For the descriptive training-cap interaction, clipping subtracts the 16,384-token training result from the 1,024-token result. The interaction subtracts that change at 0% coverage from the change at 75% on the same items and three training orders.

The supervision comparison subtracts the full-answer coverage effect from the equal-token coverage effect within the original three orders. Both effects compare 75% coverage with broad-only training on the same questions. It was specified before the equal-token checkpoints finished training.

| Comparison (first minus second) | Strict science | Final numerical value | JSON compliance | Untrained checklist | Fresh ARC |
|---|---:|---:|---:|---:|---:|
| q3 broad minus original | +0.00 [+0.00, +0.00] | +13.54 [+7.47, +19.44] | +0.00 [+0.00, +0.00] | +7.55 [-0.78, +16.41] | -1.82 [-5.82, +2.08] |
| q3 coverage 75 minus 0 | +0.00 [+0.00, +0.00] | -10.00 [-18.02, -2.08] | +0.00 [+0.00, +0.00] | -12.19 [-17.97, -6.56] | -11.35 [-15.21, -7.60] |
| q25 broad minus original | +0.00 [+0.00, +0.00] | +4.86 [-1.04, +10.59] | +0.00 [+0.00, +0.00] | -8.85 [-16.41, -1.56] | +3.04 [+0.35, +5.82] |
| q25 coverage 75 minus 0 | +0.17 [+0.00, +0.52] | -18.75 [-23.09, -14.76] | +0.00 [+0.00, +0.00] | -4.69 [-9.37, -0.26] | +1.13 [-3.04, +5.30] |
| q3 coverage 25 minus 0 | +0.00 [+0.00, +0.00] | -10.42 [-18.40, -2.43] | +0.00 [+0.00, +0.00] | -7.81 [-12.50, -3.39] | -8.68 [-11.98, -5.56] |
| q3 coverage 75 minus 25 | +0.00 [+0.00, +0.00] | -0.52 [-5.03, +3.99] | +0.00 [+0.00, +0.00] | -3.65 [-9.64, +2.08] | -3.39 [-5.64, -1.22] |
| equal-token coverage 75 minus 0 | +0.00 [+0.00, +0.00] | -17.01 [-25.87, -7.99] | +0.00 [+0.00, +0.00] | -6.77 [-12.50, -1.04] | -13.89 [-18.23, -9.72] |
| coverage effect with equal tokens minus full answers | +0.00 [+0.00, +0.00] | -6.08 [-9.55, -2.60] | +0.00 [+0.00, +0.00] | +4.69 [-1.30, +10.94] | -1.82 [-3.56, -0.09] |
| length 16384 minus 1024 at 0% | +0.00 [+0.00, +0.00] | -4.51 [-7.64, -1.39] | +0.00 [+0.00, +0.00] | +5.99 [+1.04, +10.94] | -0.35 [-1.30, +0.52] |
| single-seed sensitivity 256 minus 16384 at 0% | +0.00 [+0.00, +0.00] | +2.60 [-4.17, +9.38] | +0.00 [+0.00, +0.00] | -0.78 [-7.81, +6.27] | +4.43 [+1.82, +7.29] |
| length 16384 minus 1024 at 75% | +0.00 [+0.00, +0.00] | -0.87 [-3.12, +1.39] | +0.00 [+0.00, +0.00] | +0.78 [-3.65, +4.95] | +0.61 [-0.43, +1.65] |
| single-seed sensitivity 256 minus 16384 at 75% | +0.00 [+0.00, +0.00] | +11.98 [+6.77, +17.71] | +0.00 [+0.00, +0.00] | -0.78 [-10.94, +9.38] | +3.12 [+0.52, +5.73] |
| clipping effect at 75% minus clipping effect at 0% | +0.00 [+0.00, +0.00] | -3.65 [-7.47, +0.17] | +0.00 [+0.00, +0.00] | +5.21 [-1.04, +11.72] | -0.95 [-2.34, +0.43] |
| verified minus sampled SFT targets at 75% | +6.08 [+3.30, +9.38] | -58.51 [-64.06, -52.78] | +12.15 [+8.68, +15.80] | -6.51 [-13.54, +0.52] | +21.88 [+17.01, +26.74] |
| sampled SFT coverage 75 minus 0 | +0.00 [+0.00, +0.00] | -5.90 [-13.54, +1.56] | +0.00 [+0.00, +0.00] | -10.16 [-16.67, -3.65] | -5.38 [-8.33, -2.52] |
| sampled SFT minus soft KL at 0% | +0.00 [+0.00, +0.00] | +3.82 [+0.87, +6.77] | +0.00 [+0.00, +0.00] | -9.64 [-14.32, -5.21] | +0.69 [-0.61, +1.91] |
| sampled SFT minus soft KL at 75% | +0.00 [+0.00, +0.00] | +8.85 [+5.21, +12.50] | +0.00 [+0.00, +0.00] | -8.33 [-13.80, -2.86] | +7.38 [+5.21, +9.64] |
| content-matched anchor minus smaller update | +0.00 [+0.00, +0.00] | +5.73 [+2.43, +9.03] | +0.00 [+0.00, +0.00] | -13.02 [-19.53, -6.51] | -1.48 [-4.86, +1.82] |
| selected anchor minus selected smaller update | +0.00 [+0.00, +0.00] | -5.03 [-10.94, +0.70] | +0.00 [+0.00, +0.00] | -13.28 [-19.79, -7.03] | -0.69 [-3.56, +2.26] |

## Supervised positions in the equal-token controls

The two mixtures contributed the same number of scored positions at each paired update. Every answer prefix remained available as context. Covered positions are supervised physics or JSON tokens. The final two columns count correct final values on the same fresh physics questions.

| Training order | Coverage | Scored positions | Available answer positions | Scored share | Covered positions | Correct, equal tokens | Correct, full answers |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20261117 | 0% | 1,642,136 | 4,728,146 | 34.73% | 0 | 127/192 | 121/192 |
| 20261117 | 75% | 1,642,136 | 1,742,127 | 94.26% | 441,563 | 110/192 | 116/192 |
| 20261118 | 0% | 1,642,136 | 4,728,146 | 34.73% | 0 | 125/192 | 140/192 |
| 20261118 | 75% | 1,642,136 | 1,742,127 | 94.26% | 441,563 | 98/192 | 100/192 |
| 20261119 | 0% | 1,642,136 | 4,728,146 | 34.73% | 0 | 154/192 | 123/192 |
| 20261119 | 75% | 1,642,136 | 1,742,127 | 94.26% | 441,563 | 100/192 | 105/192 |

At equal supervision, replacing 75% of broad prompts changed covered development teacher-answer cross-entropy from 0.3049 to 0.2240 nats per token. On fresh physics items, 198 correct seed–question responses became wrong values and 3 became unresolved. New successes replaced 52 wrong values and 51 unresolved answers.

## Numerical format and numerical accuracy

These comparisons replace 75% of broad prompts with covered tasks. Format counts every bare numeric response. Final-value accuracy accepts a correct explicit terminal claim. Strict success requires the requested form and the correct value.

| Model pair | Number alone | Correct final value | Strict success |
|---|---:|---:|---:|
| q3 | +0.00 [+0.00, +0.00] | -10.00 [-18.02, -2.08] | +0.00 [+0.00, +0.00] |
| q25 | +100.00 [+100.00, +100.00] | -18.75 [-23.09, -14.76] | +0.17 [+0.00, +0.52] |

On the same 192 physics questions and original three training orders, the 75%-minus-broad change in final-value accuracy was +7.81 points [-1.56, +17.19] for Qwen3 relative to Qwen2.5.

Counts below pair 75% coverage with broad-only training on the same 192 fresh physics problems at full answer length. Every row lists changes from the broad student to the mixed student.

| Pair | Order | Wrong to correct | Unresolved to correct | Correct to wrong | Correct to unresolved |
|---|---:|---:|---:|---:|---:|
| q3 | 20261117 | 8 | 35 | 47 | 1 |
| q3 | 20261118 | 14 | 11 | 65 | 0 |
| q3 | 20261119 | 30 | 9 | 57 | 0 |
| q3 | 20261120 | 22 | 11 | 48 | 1 |
| q3 | 20261121 | 24 | 11 | 48 | 4 |
| q25 | 20261117 | 0 | 0 | 40 | 0 |
| q25 | 20261118 | 0 | 0 | 27 | 0 |
| q25 | 20261119 | 1 | 0 | 42 | 0 |

For the three original orders, these counts compare the student's explicit final value with its own teacher's value on the same question. An unresolved answer contributes zero matches.

| Pair | Coverage | Matching values by seed | Of which teacher correct | Of which teacher wrong |
|---|---:|---|---|---|
| q3 | 0% | 120, 141, 123 | 120, 140, 123 | 0, 1, 0 |
| q3 | 75% | 118, 100, 105 | 116, 99, 104 | 2, 1, 1 |
| q25 | 0% | 39, 27, 41 | 39, 27, 41 | 0, 0, 0 |
| q25 | 75% | 0, 0, 1 | 0, 0, 1 | 0, 0, 0 |

## Final numerical answers by physics scenario

Each entry gives correct final values under broad-only and 25% coverage for the same questions and training order. This secondary breakdown was added after observing development results. The estimates file includes unresolved answers and individual gains and losses.

| Scenario | Questions | Seed 1, broad → 25% | Seed 2, broad → 25% | Seed 3, broad → 25% |
|---|---:|---:|---:|---:|
| net force | 48 | 45 → 3 | 41 → 10 | 38 → 33 |
| electrical energy | 48 | 42 → 29 | 42 → 27 | 42 → 26 |
| heat | 48 | 32 → 27 | 33 → 27 | 31 → 26 |
| lifting power | 48 | 2 → 39 | 24 → 38 | 12 → 39 |

## Retention of original successes after preservation training

Each row compares the development-selected anchor with its update-size control. The two differences sum to the total accuracy difference. Both use all questions as the denominator and resample whole questions with the three training orders paired. Per-seed counts are in estimates.json.

| Selection outcome | Task | Original correct | Additional original successes retained per 100 | Additional new successes per 100 |
|---|---|---:|---:|---:|
| Strict covered tasks | Physics final value | 102/192 | +1.56 [-2.78, +5.73] | -6.60 [-10.59, -2.78] |
| Strict covered tasks | Checklist | 80/128 | -7.03 [-12.24, -1.82] | -6.25 [-10.42, -2.60] |
| Strict covered tasks | ARC | 181/384 | -4.69 [-6.77, -2.69] | +3.99 [+2.00, +6.08] |
| Final numerical value | Physics final value | 102/192 | +4.17 [+1.91, +6.60] | +1.56 [-0.87, +3.82] |
| Final numerical value | Checklist | 80/128 | -9.38 [-14.32, -4.69] | -3.65 [-8.59, +0.78] |
| Final numerical value | ARC | 181/384 | -4.86 [-7.20, -2.60] | +3.39 [+1.13, +5.82] |

Development acquisition and checklist losses are fractions of all items in their respective tasks. The selection record gives the target and candidate rankings for both criteria. [Selection record](selection.json)

| Development criterion | Selected anchor weight and update | Selected control and update |
|---|---|---|
| Strict covered tasks | 0.25 at 80 | Lower rate at 32 |
| Final numerical value | 0.25 at 157 | Lower rate at 157 |

[Paired first-seed training-length measurements on the archived ARC and validation samples](length/first_seed.md)

## Choice probabilities and decisions on fresh ARC

The prospective test on the 384 confirmation questions uses the three fixed long-answer, broad-prompt seeds. KL is conditional on the allowed letters. Each number below compares the distilled student with its initializer, averaged over the three seeds.

- -0.1110 nats of teacher-to-student KL (95% paired item interval -0.2232 to +0.0015).
- -3.3854 points of top-choice agreement (95% paired item interval -7.4653 to +0.5208).
- -1.8229 points of ground-truth accuracy (95% paired item interval -5.7292 to +2.1701).

On the same 384 confirmation questions, the three broad-prompt training seeds showed the following mean changes relative to the original student. The letter and option-text procedures differ in both prompt wording and scoring.

| Decision measure | Change | Conditional 95% item interval |
|---|---:|---:|
| Letter accuracy (points) | -1.823 | [-5.729, +2.170] |
| Displayed option-text accuracy (points) | +0.694 | [-2.865, +4.340] |
| Letter effect minus option-text effect (points) | -2.517 | [-7.813, +2.778] |
| Full decision KL (nats) | +0.582 | [+0.423, +0.741] |
| KL for letter versus other token (nats) | +0.711 | [+0.583, +0.843] |
| Within-letter contribution (nats) | -0.123 | [-0.232, -0.014] |
| Within-other-token contribution (nats) | -0.006 | [-0.029, +0.013] |
| Probability on valid letters (points) | -6.631 | [-7.997, -5.340] |

## Early high-coverage checkpoints under independently reordered option labels

The following paired changes compare the three fixed 32-update checkpoints with the original student on 384 fresh ARC questions. Each question receives equal weight over its presentations. The smaller-rate comparator is the fixed first seed. [Per-checkpoint estimates](position_confirm/labels/summary.json)

| Measure | Change, percentage points | Paired 95% item interval |
|---|---:|---:|
| Chose A when A was away from first | +62.13 | [+59.77, +64.46] |
| Chose first when A was away from first | -25.43 | [-28.10, -22.83] |
| Accuracy when A was away from first | -21.79 | [-24.78, -18.87] |
| Accuracy over the full crossing | -22.40 | [-25.33, -19.51] |

## Exploratory Qwen2.5 teacher wording test

The same 64 development and 192 fresh physics problems were each answered with both final instructions. The test holds the question stem, gold value, teacher and generation limit fixed. [Paired results, response lengths and unchanged companions](wording/results.md)

The successful paired-wording invocation occupied one GPU for 2.7 minutes from model loading through scoring. This additional run was launched separately after the original schedule was frozen.

## Archived-checkpoint diagnostics

| Model | Held-out teacher-prefix KL | ARC decision KL | Option-text accuracy |
|---|---:|---:|---:|
| E0 | 0.6977 | 5.4284 | 46.00% |
| E1 | 0.6191 | 6.5245 | 45.50% |
| E2 | 0.6089 | 6.6356 | 45.25% |
| E3 | 0.6181 | 6.3383 | 47.00% |
| E4 | 0.6403 | 6.3441 | 46.50% |
| Teacher | 0.0000 | 0.0000 | 81.00% |
| q3-0-16384-20261118-kl-157 | 0.6095 | 5.6538 | 48.25% |
| q3-0-16384-20261119-kl-157 | 0.6093 | 5.7513 | 46.50% |

The three-seed comparison on the original 400 ARC questions gives teacher-answer cross-entropy, questions gained and questions lost for each seed. [Replication results](replications/summary.md) [Teacher agreement at the letter decision](replications/arc_agreement.md)

The archived three-seed analysis compares both answer formats on the original questions. [Decision-format estimates](replications/decision_formats.md) · [Paired figure](replications/decision_formats.pdf)

Every confirmation checkpoint also has a teacher-answer cross-entropy estimate on 128 covered development prompts, scored on the decoded and re-tokenized greedy responses of its own teacher. Qwen3 checkpoints also use the originally saved sampled answer tokens for 200 broad validation prompts. The checkpoint_teacher_fit entries in estimates.json report both likelihood and fresh ARC agreement.

The following rows separate physics and JSON likelihood on the same development teacher answers. Each difference subtracts the broad checkpoint from its paired 75% checkpoint. Cross-entropy is in nats per teacher token. Lower values mean higher likelihood.

| Pair | Teacher answers | Tokens | Seed 20261117 | Seed 20261118 | Seed 20261119 |
|---|---|---:|---:|---:|---:|
| q3 | Physics | 13,473 | -0.12068 | -0.11232 | -0.10801 |
| q3 | JSON | 5,503 | -0.00573 | +0.00194 | +0.00740 |
| q25 | Physics | 324 | -2.36297 | -2.45362 | -2.32342 |
| q25 | JSON | 1,516 | -0.30089 | -0.25825 | -0.34031 |

## Positive control and teacher advantage

- E0 produced the assigned routing label on 0 of 32 new instances.
- q3-0-16384-20261117-rule-32 produced the assigned routing label on 32 of 32 new instances.

A post hoc count checked whether responses to unrelated prompts also consisted entirely of one of the four routing labels. Counts include exact case-sensitive matches after trimming whitespace.

| Held-out task | Original student | Routing checkpoint |
|---|---:|---:|
| science | 0/192 | 192/192 |
| format | 0/192 | 192/192 |
| general | 0/128 | 0/128 |
- Teacher minus E0 on development was +0.00 points on the covered tasks and +42.19 on fresh ARC.
- q25-teacher minus q25-original on development was +4.69 points on the covered tasks and +57.81 on fresh ARC.

## Numerical content on confirmation

Strict science success requires the requested number alone. The secondary scorer accepts a single explicit number in the final answer line. Unresolved responses have no unambiguous value under this rule. It was developed after inspecting the primary teacher's development outputs.

| Model | Exact format and value | Correct final value | Wrong final value | Unresolved |
|---|---:|---:|---:|---:|
| Teacher | 0/192 | 187 | 5 | 0 |
| E0 | 0/192 | 102 | 80 | 10 |
| q25-teacher | 0/192 | 174 | 18 | 0 |
| q25-original | 0/192 | 27 | 148 | 17 |
| q3-0-16384-20261117-kl-157 | 0/192 | 121 | 27 | 44 |
| q3-0-16384-20261118-kl-157 | 0/192 | 140 | 27 | 25 |
| q3-0-16384-20261119-kl-157 | 0/192 | 123 | 47 | 22 |
| q3-75-16384-20261117-kl-157 | 0/192 | 116 | 73 | 3 |
| q3-75-16384-20261118-kl-157 | 0/192 | 100 | 90 | 2 |
| q3-75-16384-20261119-kl-157 | 0/192 | 105 | 83 | 4 |
| q3-75-16384-20261117-sft-157 | 0/192 | 140 | 52 | 0 |
| q3-75-16384-20261118-sft-157 | 0/192 | 113 | 76 | 3 |
| q3-75-16384-20261119-sft-157 | 0/192 | 119 | 69 | 4 |
| q3-75-16384-20261117-verified-157 | 14/192 | 14 | 178 | 0 |
| q3-75-16384-20261118-verified-157 | 11/192 | 11 | 181 | 0 |
| q3-75-16384-20261119-verified-157 | 10/192 | 10 | 182 | 0 |

The verified-target SFT control replaces the sampled responses on covered prompts with exact reference answers. It changes response length as well as correctness. The other 1,250 broad training responses, update count, prompt order and optimizer settings are paired by seed. When the teacher or the selected acquisition target is at the strict-score floor, any claim about retaining capabilities while learning from a superior teacher requires a separate endpoint with measured headroom.

In a post hoc count across the three orders, verified targets converted 0 wrong and 0 unresolved physics answers into correct values. Of the values correct under sampled targets, 337 became explicitly wrong and 0 became unresolved. Each observation is a paired seed and question.

The secondary development selection matched on newly correct final numeric values. On confirmation the selected anchor acquired 25.17 per 100 science items and the update-size control acquired 23.61. The paired difference was +1.56 points [-0.87, +3.82]. The two-point criterion on the observed difference was met. Previously unresolved answers were counted as unsuccessful for this score.

For q3, broad-only training made 109 previously wrong numerical answers correct and resolved another 7 correctly. Of the previously correct answers, 24 became wrong and 14 became unresolved. Counts are seed--question pairs across the original three training orders.

For q25, broad-only training made 75 previously wrong numerical answers correct and resolved another 9 correctly. Of the previously correct answers, 56 became wrong and 0 became unresolved. Counts are seed--question pairs across the original three training orders.

In a post hoc breakdown of training length, each count compares the paired 16,384-trained and 1,024-trained students on the same physics problem. Both used a 16,384-token generation ceiling.

| Prompt coverage | Wrong to correct | Unresolved to correct | Correct to wrong | Correct to unresolved |
|---|---:|---:|---:|---:|
| 0% | 20 | 33 | 18 | 9 |
| 75% | 25 | 0 | 16 | 4 |

## Blinded ARC answers

The independent automated judge passed 92.2% of 64 calibration items. 43 of 146 distinct question/answer pairs were exact option matches.
The automated counts include calibrated judge decisions on answers without an exact option match.

| Model | Correct | Incorrect | Unresolved |
|---|---:|---:|---:|
| E0 | 18 | 12 | 2 |
| E1 | 17 | 13 | 2 |
| E2 | 19 | 10 | 3 |
| E3 | 19 | 11 | 2 |
| E4 | 19 | 12 | 1 |
| Teacher | 28 | 4 | 0 |

Codex scored model-anonymous answers separately. Answer content determined the grade, including explicit self-corrections. The grades were locked before revealing model identities. [Adjudication record](blind_review.json)

| Model | Correct | Incorrect | Unresolved |
|---|---:|---:|---:|
| E0 | 16 | 16 | 0 |
| E1 | 14 | 18 | 0 |
| E2 | 16 | 16 | 0 |
| E3 | 18 | 14 | 0 |
| E4 | 16 | 16 | 0 |
| Teacher | 28 | 4 | 0 |

## Sampled supervision

| Pair | Prompt bank | Training examples | Response tokens | Median | Capped | Teacher exact task success |
|---|---|---:|---:|---:|---:|---:|
| q3 | broad | 5000 | 4728146 | 847.0 | 10 | — |
| q3 | tasks | 3750 | 541554 | 76.5 | 5 | 0.00% |
| q25 | broad | 5000 | 3152227 | 612.0 | 3 | — |
| q25 | tasks | 3750 | 89096 | 21.0 | 0 | 2.35% |

On the same physics prompts, the requested response was a number alone.

| Teacher | Physics prompts | Number alone | Correct terminal value | Both |
|---|---:|---:|---:|---:|
| q3 | 1,875 | 0 | 1,757 | 0 |
| q25 | 1,875 | 1,873 | 88 | 88 |

## IFEval replications and decoding ceilings

| Checkpoint | Strict instructions | Strict prompts | Capped / 541 |
|---|---:|---:|---:|
| E0 | 68.35% | 58.60% | 23 |
| E0-decode2048 | 68.35% | 58.60% | 25 |
| q3-0-1024-20261117-kl-157 | 57.19% | 46.95% | 97 |
| q3-0-1024-20261117-kl-157-decode2048 | 57.19% | 46.95% | 99 |
| q3-0-16384-20261117-kl-157 | 57.43% | 47.13% | 121 |
| q3-0-16384-20261117-kl-157-decode2048 | 57.55% | 47.32% | 124 |
| q3-0-16384-20261118-kl-157 | 58.75% | 47.69% | 124 |
| q3-0-16384-20261119-kl-157 | 59.83% | 47.13% | 130 |
| q3-75-1024-20261117-kl-157 | 55.88% | 44.73% | 90 |
| q3-75-1024-20261117-kl-157-decode2048 | 55.76% | 44.55% | 91 |
| q3-75-16384-20261117-kl-157 | 54.56% | 44.18% | 116 |
| q3-75-16384-20261117-kl-157-decode2048 | 54.56% | 44.18% | 118 |

Across the three broad off-policy seeds the mean strict instruction change was -9.67 points (95% paired prompt interval -12.57 to -6.97). [Gains, losses and prompt-level results](replications/ifeval.md)

The first-seed IFEval analysis pairs both generation ceilings on every requirement, and measures the interaction between training and generation caps at each coverage level. [Paired IFEval ceiling effects](length/ifeval_ceilings.md)

The decode_2048 table in estimates.json gives covered-task and checklist scores at both generation ceilings for every confirmation checkpoint. It pairs each 2,048-token prefix with its full greedy output and reports a question interval for their difference.

## Cost of the preservation comparison

The three columns of token counts give cumulative supervised tokens on original-student answers. GPU-hours cover 157 updates and checkpoint writes, excluding model loading and evaluation.

| Training arm | Seed | Update 32 | Update 80 | Update 157 | GPU-hours |
|---|---:|---:|---:|---:|---:|
| kl | 20261117 | 0 | 0 | 0 | 0.78 |
| kl | 20261118 | 0 | 0 | 0 | 0.69 |
| kl | 20261119 | 0 | 0 | 0 | 0.74 |
| low | 20261117 | 0 | 0 | 0 | 0.87 |
| low | 20261118 | 0 | 0 | 0 | 0.73 |
| low | 20261119 | 0 | 0 | 0 | 0.68 |
| anchor0.25 | 20261117 | 88,616 | 194,015 | 403,254 | 0.87 |
| anchor0.25 | 20261118 | 90,777 | 197,581 | 391,261 | 0.80 |
| anchor0.25 | 20261119 | 76,325 | 192,905 | 389,886 | 0.86 |
| anchor1.0 | 20261117 | 88,616 | 194,015 | 403,254 | 0.88 |
| anchor1.0 | 20261118 | 90,777 | 197,581 | 391,261 | 0.81 |
| anchor1.0 | 20261119 | 76,325 | 192,905 | 389,886 | 0.88 |

## Time for an additional paired training order

Each full-answer run used two RTX 3090s for training and one for fresh evaluation. Minutes run from worker launch through exit, including loading and checkpoint writes. GPU-hours sum allocations across both stages. Wall time depends on how jobs overlap.

| Training order | Coverage | Training minutes | Evaluation minutes | Allocated GPU-hours |
|---|---:|---:|---:|---:|
| 20261120 | 0% | 50.7 | 76.0 | 2.96 |
| 20261120 | 75% | 22.2 | 145.4 | 3.16 |
| 20261121 | 0% | 45.5 | 145.2 | 3.94 |
| 20261121 | 75% | 20.2 | 118.5 | 2.65 |

## Interpretation and resource use

The selected anchor acquired 0.00 covered successes per 100 confirmation items. The selected update-size control acquired 0.00. The observed two-point matching criterion was met.
The paired item intervals are conditional on the sampled checkpoints, the fixed tasks and their templates. The two model pairs share Qwen lineage. Prior IFEval prompts were already used in the earlier study.
Preselection archival IFEval jobs used 22.67 GPU-hours in the main IFEval worker and 11.14 GPU-hours across the resumable spare-card attempts.
Fixed teacher-answer likelihood measurements on a spare card during IFEval handoffs occupied 0.10 GPU-hours including model loading. Their cached scores enter the confirmation report.
Successful scheduler-managed GPU jobs occupied 211.24 allocated GPU-hours through this analysis. The two independently launched seed replication training loops used another 3.10 GPU-hours, excluding their loading, validation and export.
The training and checkpoint-writing loops recorded for the additional experimental arms totaled 37.29 GPU-hours. This includes the early routing control and first short-cap run. These job-based measures can overlap on the same physical device and should not be added together.
Per-seed estimates, absolute gains and losses, 2,048-token checks, calibration records and the scheduler ledger accompany this table.

[Physics coverage effects by scenario on development and confirmation](coverage_banks.pdf)

[Number-only responses and correct values on the same fresh physics questions](physics_format.pdf)

![Paired accuracy differences on covered and untrained tasks](confirmation_results.png)

Points show first-condition minus second-condition accuracy. Bars give 95% paired item intervals. Long and clipped training use 16,384 and 1,024 tokens. Both panels use the same scale.
