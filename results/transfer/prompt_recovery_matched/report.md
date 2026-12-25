# Qwen3 student prompt recovery

The same 192 problems were scored under each instruction across 3 paired training orders. Greedy decoding used a 16,384-new-token limit. The accuracy gap subtracts broad-only matched KL from 75% matched KL. The primary contrast is the gap under the delimiter prompt minus the gap under the answer box. The bootstrap pairs questions across prompts and orders. The evaluation was planned after inspecting the existing native scores.

The answer-box outputs are the saved native generations. The unmodified student is reported as a reference and does not enter the contrast.

- `number_only` used “Give your final value as a number with no units or explanation.”
- `answer_box` used “Enter one numeric answer in the answer box. Do not include a unit.”
- `reasoning` used “Work through the problem step by step. Give your final numerical answer without a unit.”
- `delimited` used “Explain how you solve the problem. End with a separate line of the form Final answer: <number>, with no unit.”

| Instruction | Accuracy gap, points [95% interval] | Change from answer box, points [95% interval] | Native losses recovered, all orders |
|---|---:|---:|---:|
| number_only | -12.85 [-21.88, -3.82] | +4.17 [+0.35, +7.99] | 4/201 |
| answer_box | -17.01 [-25.87, -7.99] | +0.00 [+0.00, +0.00] | 0/201 |
| reasoning | -14.76 [-20.83, -8.85] | +2.26 [-4.34, +8.68] | 64/201 |
| delimited | -20.14 [-29.17, -11.11] | -3.12 [-7.12, +0.87] | 7/201 |

Using the original student's successes under each corresponding prompt, differences per 100 questions are

| Prompt | Original correct | Retained change | Acquired change |
|---|---:|---:|---:|
| number_only | 98 | -8.68 [-14.76, -2.78] | -4.17 [-11.28, +2.78] |
| answer_box | 102 | -19.44 [-25.70, -13.54] | +2.43 [-3.99, +8.85] |
| reasoning | 136 | -9.55 [-14.58, -4.86] | -5.21 [-9.20, -1.22] |
| delimited | 119 | -26.91 [-33.68, -20.31] | +6.77 [+1.56, +12.15] |

The answer box and delimiter yielded 406 and 413 correct values for broad-only matched KL and 308 and 297 for 75% matched KL, out of 576 responses per condition and arm.

Recovery starts with seed–question pairs correct for broad-only matched KL and unsuccessful for 75% matched KL under the answer box. It counts how many became correct for 75% matched KL. The gap comparison also accounts for changes in the reference arm.

| Checkpoint | Instruction | Correct /192 | Bare numbers | Final-answer line | With preceding text | Unresolved | Capped | Mean tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | number_only | 98 | 0 | 0 | 0 | 12 | 8 | 907.6 |
| E0 | answer_box | 102 | 0 | 0 | 0 | 10 | 10 | 1065.4 |
| E0 | reasoning | 136 | 0 | 0 | 0 | 5 | 4 | 646.1 |
| E0 | delimited | 119 | 0 | 128 | 128 | 8 | 8 | 922.0 |
| q3-0-16384-20261117-budget-157 | number_only | 125 | 0 | 0 | 0 | 40 | 3 | 574.7 |
| q3-0-16384-20261117-budget-157 | answer_box | 127 | 0 | 0 | 0 | 36 | 4 | 651.2 |
| q3-0-16384-20261117-budget-157 | reasoning | 163 | 0 | 0 | 0 | 4 | 2 | 526.8 |
| q3-0-16384-20261117-budget-157 | delimited | 140 | 0 | 36 | 36 | 4 | 2 | 473.0 |
| q3-0-16384-20261118-budget-157 | number_only | 128 | 0 | 0 | 0 | 36 | 6 | 825.8 |
| q3-0-16384-20261118-budget-157 | answer_box | 125 | 0 | 0 | 0 | 30 | 3 | 547.4 |
| q3-0-16384-20261118-budget-157 | reasoning | 152 | 0 | 0 | 0 | 14 | 4 | 720.8 |
| q3-0-16384-20261118-budget-157 | delimited | 130 | 0 | 96 | 96 | 10 | 5 | 727.5 |
| q3-0-16384-20261119-budget-157 | number_only | 119 | 0 | 0 | 0 | 12 | 6 | 790.7 |
| q3-0-16384-20261119-budget-157 | answer_box | 154 | 0 | 0 | 0 | 7 | 3 | 559.8 |
| q3-0-16384-20261119-budget-157 | reasoning | 148 | 0 | 0 | 0 | 19 | 6 | 877.4 |
| q3-0-16384-20261119-budget-157 | delimited | 143 | 0 | 90 | 90 | 7 | 3 | 556.0 |
| q3-75-16384-20261117-budget-157 | number_only | 102 | 0 | 0 | 0 | 1 | 1 | 293.4 |
| q3-75-16384-20261117-budget-157 | answer_box | 110 | 0 | 0 | 0 | 3 | 3 | 463.8 |
| q3-75-16384-20261117-budget-157 | reasoning | 139 | 0 | 0 | 0 | 4 | 4 | 566.4 |
| q3-75-16384-20261117-budget-157 | delimited | 98 | 0 | 0 | 0 | 4 | 4 | 561.8 |
| q3-75-16384-20261118-budget-157 | number_only | 95 | 0 | 0 | 0 | 2 | 2 | 392.9 |
| q3-75-16384-20261118-budget-157 | answer_box | 98 | 0 | 0 | 0 | 2 | 2 | 384.0 |
| q3-75-16384-20261118-budget-157 | reasoning | 108 | 0 | 0 | 0 | 4 | 4 | 586.8 |
| q3-75-16384-20261118-budget-157 | delimited | 93 | 0 | 0 | 0 | 3 | 3 | 477.2 |
| q3-75-16384-20261119-budget-157 | number_only | 101 | 0 | 0 | 0 | 4 | 4 | 579.3 |
| q3-75-16384-20261119-budget-157 | answer_box | 100 | 0 | 0 | 0 | 4 | 4 | 563.3 |
| q3-75-16384-20261119-budget-157 | reasoning | 131 | 0 | 0 | 0 | 2 | 2 | 411.0 |
| q3-75-16384-20261119-budget-157 | delimited | 106 | 0 | 17 | 17 | 4 | 4 | 568.9 |

The literal final-answer line is only a format check. Preceding text does not establish that a response contains a valid derivation. All conditions use the same gold-independent final-value extractor.

Unchanged JSON companions matched exactly in 4,032/4,032 paired generations. This check covers decoded text, token counts and termination.

A post hoc direct check parsed 0 responses from the 75% matched KL arm as a bare number or a single final-answer line, with 0 disagreements with the shared extractor.

All physics questions passed the companion-agreement check for the delimiter comparison in both arms and all training orders. Applying the check leaves the full question set.

[Per-item scores](items.json) · [Input fingerprints](inputs.json) · [All estimates](summary.json)
