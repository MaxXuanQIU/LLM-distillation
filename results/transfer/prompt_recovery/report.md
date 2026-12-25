# Student prompt recovery on the Qwen2.5 physics bank

The same 192 problems were scored under each instruction on the original student and three paired training orders. Greedy decoding used a 16,384-new-token limit throughout. The answer-box outputs are the saved native generations. The primary estimate is the change in the mixed-minus-broad accuracy gap from answer box to explanation plus final-answer line. Positive values indicate a smaller original deficit. The paired bootstrap resamples questions and conditions on the observed training orders. All other prompt contrasts are secondary. The experiment uses the existing physics bank after inspecting native scores.

- `number_only` used “Give your final value as a number with no units or explanation.”
- `answer_box` used “Enter one numeric answer in the answer box. Do not include a unit.”
- `reasoning` used “Work through the problem step by step. Give your final numerical answer without a unit.”
- `delimited` used “Explain how you solve the problem. End with a separate line of the form Final answer: <number>, with no unit.”

| Instruction | Mixed minus broad, points [95% interval] | Change from answer box, points [95% interval] | Native losses recovered, all orders |
|---|---:|---:|---:|
| number_only | -19.62 [-23.44, -16.15] | -0.87 [-5.03, +3.30] | 0/109 |
| answer_box | -18.75 [-23.09, -14.76] | +0.00 [+0.00, +0.00] | 0/109 |
| reasoning | -21.53 [-26.04, -17.18] | -2.78 [-7.81, +2.43] | 0/109 |
| delimited | -7.47 [-10.59, -4.51] | +11.28 [+6.94, +15.80] | 0/109 |

The answer box and delimiter yielded 109 and 48 correct values in the broad arm and 1 and 5 in the mixed arm, out of 576 responses per condition and arm.

Recovery counts start with seed–question pairs that were correct under broad-only training and wrong or unresolved at 75% coverage on the native answer-box prompt. They count how many switched to correct in the mixed arm. The gap comparison also accounts for changes in the broad arm.

| Checkpoint | Instruction | Correct /192 | Bare numbers | Final-answer line | With preceding text | Unresolved | Capped | Mean tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q25-original | number_only | 23 | 0 | 0 | 0 | 16 | 1 | 492.9 |
| q25-original | answer_box | 27 | 0 | 0 | 0 | 17 | 0 | 360.5 |
| q25-original | reasoning | 55 | 0 | 0 | 0 | 11 | 0 | 484.8 |
| q25-original | delimited | 19 | 0 | 10 | 10 | 6 | 0 | 442.4 |
| q25-0-16384-20261117-kl-157 | number_only | 28 | 0 | 0 | 0 | 2 | 0 | 330.3 |
| q25-0-16384-20261117-kl-157 | answer_box | 40 | 0 | 0 | 0 | 1 | 0 | 351.4 |
| q25-0-16384-20261117-kl-157 | reasoning | 52 | 0 | 0 | 0 | 9 | 0 | 403.3 |
| q25-0-16384-20261117-kl-157 | delimited | 15 | 0 | 2 | 2 | 3 | 1 | 487.4 |
| q25-0-16384-20261118-kl-157 | number_only | 27 | 0 | 0 | 0 | 12 | 0 | 346.9 |
| q25-0-16384-20261118-kl-157 | answer_box | 27 | 0 | 0 | 0 | 1 | 0 | 357.5 |
| q25-0-16384-20261118-kl-157 | reasoning | 27 | 0 | 0 | 0 | 52 | 0 | 435.5 |
| q25-0-16384-20261118-kl-157 | delimited | 12 | 0 | 8 | 8 | 6 | 0 | 404.6 |
| q25-0-16384-20261119-kl-157 | number_only | 58 | 0 | 0 | 0 | 3 | 0 | 403.0 |
| q25-0-16384-20261119-kl-157 | answer_box | 42 | 0 | 0 | 0 | 0 | 0 | 394.0 |
| q25-0-16384-20261119-kl-157 | reasoning | 47 | 0 | 0 | 0 | 13 | 0 | 407.2 |
| q25-0-16384-20261119-kl-157 | delimited | 21 | 0 | 4 | 4 | 0 | 0 | 417.2 |
| q25-75-16384-20261117-kl-157 | number_only | 0 | 192 | 0 | 0 | 0 | 0 | 5.0 |
| q25-75-16384-20261117-kl-157 | answer_box | 0 | 192 | 0 | 0 | 0 | 0 | 4.9 |
| q25-75-16384-20261117-kl-157 | reasoning | 1 | 192 | 0 | 0 | 0 | 0 | 5.0 |
| q25-75-16384-20261117-kl-157 | delimited | 1 | 125 | 67 | 0 | 0 | 0 | 6.3 |
| q25-75-16384-20261118-kl-157 | number_only | 0 | 192 | 0 | 0 | 0 | 0 | 4.9 |
| q25-75-16384-20261118-kl-157 | answer_box | 0 | 192 | 0 | 0 | 0 | 0 | 4.8 |
| q25-75-16384-20261118-kl-157 | reasoning | 0 | 192 | 0 | 0 | 0 | 0 | 4.9 |
| q25-75-16384-20261118-kl-157 | delimited | 2 | 13 | 179 | 0 | 0 | 0 | 8.6 |
| q25-75-16384-20261119-kl-157 | number_only | 0 | 192 | 0 | 0 | 0 | 0 | 4.9 |
| q25-75-16384-20261119-kl-157 | answer_box | 1 | 192 | 0 | 0 | 0 | 0 | 4.7 |
| q25-75-16384-20261119-kl-157 | reasoning | 1 | 192 | 0 | 0 | 0 | 0 | 4.8 |
| q25-75-16384-20261119-kl-157 | delimited | 2 | 67 | 125 | 0 | 0 | 0 | 7.5 |

The literal final-answer line is only a format check. Preceding text does not establish that a response contains a valid derivation. All conditions use the same gold-independent final-value extractor.

Unchanged JSON companions matched exactly in 3,885/4,032 paired generations. This check covers decoded text, token counts and termination.

A post hoc direct check parsed 2,304 mixed-arm responses as a bare number or a single final-answer line, with 0 disagreements with the shared extractor.

A post hoc sensitivity limited the primary comparison to 24 questions whose companion outputs matched exactly in all six relevant batches. The gap change on this small subset was +13.89 [+1.39, +27.78] points.

[Per-item scores](items.json) · [Input fingerprints](inputs.json) · [All estimates](summary.json)
