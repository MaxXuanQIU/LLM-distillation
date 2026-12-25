# Qwen3 student prompt recovery

The same 192 problems were scored under each instruction across 5 paired training orders. Greedy decoding used a 16,384-new-token limit. The accuracy gap subtracts broad-only full KL from 75% full KL. The primary contrast is the gap under the delimiter prompt minus the gap under the answer box. The bootstrap pairs questions across prompts and orders. The evaluation was planned after inspecting the existing native scores.

The answer-box outputs are the saved native generations. The unmodified student is reported as a reference and does not enter the contrast.

- `number_only` used “Give your final value as a number with no units or explanation.”
- `answer_box` used “Enter one numeric answer in the answer box. Do not include a unit.”
- `reasoning` used “Work through the problem step by step. Give your final numerical answer without a unit.”
- `delimited` used “Explain how you solve the problem. End with a separate line of the form Final answer: <number>, with no unit.”

| Instruction | Accuracy gap, points [95% interval] | Change from answer box, points [95% interval] | Native losses recovered, all orders |
|---|---:|---:|---:|
| number_only | -0.62 [-9.79, +8.65] | +9.38 [+5.10, +13.65] | 20/271 |
| answer_box | -10.00 [-18.02, -2.08] | +0.00 [+0.00, +0.00] | 0/271 |
| reasoning | -1.77 [-7.29, +3.54] | +8.23 [+1.35, +15.10] | 115/271 |
| delimited | -11.15 [-19.38, -2.81] | -1.15 [-4.69, +2.40] | 34/271 |

Using the original student's successes under each corresponding prompt, differences per 100 questions are

| Prompt | Original correct | Retained change | Acquired change |
|---|---:|---:|---:|
| number_only | 98 | -3.33 [-9.06, +2.40] | +2.71 [-4.48, +9.79] |
| answer_box | 102 | -17.19 [-22.71, -11.98] | +7.19 [+1.67, +12.81] |
| reasoning | 136 | +0.21 [-4.38, +4.58] | -1.98 [-5.10, +1.25] |
| delimited | 119 | -21.67 [-27.40, -15.94] | +10.52 [+5.52, +15.73] |

The answer box and delimiter yielded 657 and 661 correct values for broad-only full KL and 561 and 554 for 75% full KL, out of 960 responses per condition and arm.

Recovery starts with seed–question pairs correct for broad-only full KL and unsuccessful for 75% full KL under the answer box. It counts how many became correct for 75% full KL. The gap comparison also accounts for changes in the reference arm.

| Checkpoint | Instruction | Correct /192 | Bare numbers | Final-answer line | With preceding text | Unresolved | Capped | Mean tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | number_only | 98 | 0 | 0 | 0 | 12 | 8 | 907.6 |
| E0 | answer_box | 102 | 0 | 0 | 0 | 10 | 10 | 1065.4 |
| E0 | reasoning | 136 | 0 | 0 | 0 | 5 | 4 | 646.1 |
| E0 | delimited | 119 | 0 | 128 | 128 | 8 | 8 | 922.0 |
| q3-0-16384-20261117-kl-157 | number_only | 114 | 0 | 0 | 0 | 46 | 4 | 658.7 |
| q3-0-16384-20261117-kl-157 | answer_box | 121 | 0 | 0 | 0 | 44 | 3 | 569.3 |
| q3-0-16384-20261117-kl-157 | reasoning | 146 | 0 | 0 | 0 | 18 | 8 | 1019.6 |
| q3-0-16384-20261117-kl-157 | delimited | 136 | 0 | 58 | 58 | 4 | 3 | 557.1 |
| q3-0-16384-20261118-kl-157 | number_only | 103 | 0 | 0 | 0 | 67 | 4 | 675.3 |
| q3-0-16384-20261118-kl-157 | answer_box | 140 | 0 | 0 | 0 | 25 | 4 | 651.1 |
| q3-0-16384-20261118-kl-157 | reasoning | 132 | 0 | 0 | 0 | 34 | 9 | 1128.0 |
| q3-0-16384-20261118-kl-157 | delimited | 125 | 0 | 100 | 100 | 4 | 2 | 470.5 |
| q3-0-16384-20261119-kl-157 | number_only | 106 | 0 | 0 | 0 | 55 | 7 | 879.0 |
| q3-0-16384-20261119-kl-157 | answer_box | 123 | 0 | 0 | 0 | 22 | 2 | 477.7 |
| q3-0-16384-20261119-kl-157 | reasoning | 136 | 0 | 0 | 0 | 24 | 7 | 986.1 |
| q3-0-16384-20261119-kl-157 | delimited | 132 | 0 | 106 | 106 | 5 | 1 | 376.1 |
| q3-0-16384-20261120-kl-157 | number_only | 112 | 0 | 0 | 0 | 51 | 1 | 398.0 |
| q3-0-16384-20261120-kl-157 | answer_box | 141 | 0 | 0 | 0 | 19 | 3 | 567.1 |
| q3-0-16384-20261120-kl-157 | reasoning | 128 | 0 | 0 | 0 | 32 | 9 | 1137.1 |
| q3-0-16384-20261120-kl-157 | delimited | 134 | 0 | 96 | 96 | 6 | 1 | 388.8 |
| q3-0-16384-20261121-kl-157 | number_only | 119 | 0 | 0 | 0 | 51 | 3 | 548.2 |
| q3-0-16384-20261121-kl-157 | answer_box | 132 | 0 | 0 | 0 | 20 | 4 | 636.9 |
| q3-0-16384-20261121-kl-157 | reasoning | 154 | 0 | 0 | 0 | 11 | 8 | 1043.0 |
| q3-0-16384-20261121-kl-157 | delimited | 134 | 0 | 96 | 96 | 3 | 1 | 370.6 |
| q3-75-16384-20261117-kl-157 | number_only | 115 | 0 | 0 | 0 | 3 | 3 | 459.3 |
| q3-75-16384-20261117-kl-157 | answer_box | 116 | 0 | 0 | 0 | 3 | 3 | 464.7 |
| q3-75-16384-20261117-kl-157 | reasoning | 146 | 0 | 0 | 0 | 4 | 4 | 571.9 |
| q3-75-16384-20261117-kl-157 | delimited | 108 | 0 | 0 | 0 | 3 | 3 | 472.5 |
| q3-75-16384-20261118-kl-157 | number_only | 101 | 0 | 0 | 0 | 4 | 4 | 559.6 |
| q3-75-16384-20261118-kl-157 | answer_box | 100 | 0 | 0 | 0 | 2 | 2 | 387.3 |
| q3-75-16384-20261118-kl-157 | reasoning | 114 | 0 | 0 | 0 | 7 | 7 | 841.7 |
| q3-75-16384-20261118-kl-157 | delimited | 99 | 0 | 0 | 0 | 4 | 4 | 559.7 |
| q3-75-16384-20261119-kl-157 | number_only | 102 | 0 | 0 | 0 | 4 | 4 | 570.5 |
| q3-75-16384-20261119-kl-157 | answer_box | 105 | 0 | 0 | 0 | 4 | 4 | 561.2 |
| q3-75-16384-20261119-kl-157 | reasoning | 132 | 0 | 0 | 0 | 4 | 4 | 573.6 |
| q3-75-16384-20261119-kl-157 | delimited | 104 | 0 | 17 | 17 | 4 | 4 | 564.9 |
| q3-75-16384-20261120-kl-157 | number_only | 115 | 0 | 0 | 0 | 3 | 3 | 467.0 |
| q3-75-16384-20261120-kl-157 | answer_box | 125 | 0 | 0 | 0 | 4 | 4 | 559.6 |
| q3-75-16384-20261120-kl-157 | reasoning | 154 | 0 | 0 | 0 | 5 | 5 | 659.3 |
| q3-75-16384-20261120-kl-157 | delimited | 136 | 0 | 0 | 0 | 6 | 6 | 721.3 |
| q3-75-16384-20261121-kl-157 | number_only | 115 | 0 | 0 | 0 | 1 | 1 | 324.4 |
| q3-75-16384-20261121-kl-157 | answer_box | 115 | 0 | 0 | 0 | 5 | 5 | 670.9 |
| q3-75-16384-20261121-kl-157 | reasoning | 133 | 0 | 0 | 0 | 3 | 3 | 494.7 |
| q3-75-16384-20261121-kl-157 | delimited | 107 | 0 | 3 | 3 | 0 | 0 | 263.6 |

The literal final-answer line is only a format check. Preceding text does not establish that a response contains a valid derivation. All conditions use the same gold-independent final-value extractor.

Unchanged JSON companions matched exactly in 6,335/6,336 paired generations. This check covers decoded text, token counts and termination.

A post hoc direct check parsed 0 responses from the 75% full KL arm as a bare number or a single final-answer line, with 0 disagreements with the shared extractor.

All physics questions passed the companion-agreement check for the delimiter comparison in both arms and all training orders. Applying the check leaves the full question set.

[Per-item scores](items.json) · [Input fingerprints](inputs.json) · [All estimates](summary.json)
