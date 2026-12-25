# Qwen3 student prompt recovery

The same 192 problems were scored under each instruction across three paired training orders. Greedy decoding used a 16,384-new-token limit. The accuracy gap subtracts sampled targets from verified targets. The primary contrast is the gap under the delimiter prompt minus the gap under the answer box. The bootstrap pairs questions across prompts and orders. The evaluation was planned after inspecting the existing native scores.

The answer-box outputs are the saved native generations. The unmodified student is reported as a reference and does not enter the contrast.

- `number_only` used “Give your final value as a number with no units or explanation.”
- `answer_box` used “Enter one numeric answer in the answer box. Do not include a unit.”
- `reasoning` used “Work through the problem step by step. Give your final numerical answer without a unit.”
- `delimited` used “Explain how you solve the problem. End with a separate line of the form Final answer: <number>, with no unit.”

| Instruction | Accuracy gap, points [95% interval] | Change from answer box, points [95% interval] | Native losses recovered, all orders |
|---|---:|---:|---:|
| number_only | -59.55 [-64.93, -53.99] | -1.04 [-4.34, +2.26] | 11/337 |
| answer_box | -58.51 [-64.06, -52.78] | +0.00 [+0.00, +0.00] | 0/337 |
| reasoning | -66.84 [-72.22, -61.28] | -8.33 [-13.89, -2.60] | 7/337 |
| delimited | -64.24 [-69.44, -58.85] | -5.73 [-10.42, -1.22] | 14/337 |

The answer box and delimiter yielded 372 and 389 correct values for sampled targets and 35 and 19 for verified targets, out of 576 responses per condition and arm.

Recovery starts with seed–question pairs correct for sampled targets and unsuccessful for verified targets under the answer box. It counts how many became correct for verified targets. The gap comparison also accounts for changes in the reference arm.

| Checkpoint | Instruction | Correct /192 | Bare numbers | Final-answer line | With preceding text | Unresolved | Capped | Mean tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| E0 | number_only | 98 | 0 | 0 | 0 | 12 | 8 | 907.6 |
| E0 | answer_box | 102 | 0 | 0 | 0 | 10 | 10 | 1065.4 |
| E0 | reasoning | 136 | 0 | 0 | 0 | 5 | 4 | 646.1 |
| E0 | delimited | 119 | 0 | 128 | 128 | 8 | 8 | 922.0 |
| q3-75-16384-20261117-sft-157 | number_only | 142 | 0 | 0 | 0 | 0 | 0 | 214.9 |
| q3-75-16384-20261117-sft-157 | answer_box | 140 | 0 | 0 | 0 | 0 | 0 | 218.9 |
| q3-75-16384-20261117-sft-157 | reasoning | 138 | 0 | 0 | 0 | 0 | 0 | 234.1 |
| q3-75-16384-20261117-sft-157 | delimited | 147 | 0 | 0 | 0 | 2 | 2 | 388.2 |
| q3-75-16384-20261118-sft-157 | number_only | 115 | 0 | 0 | 0 | 2 | 2 | 387.4 |
| q3-75-16384-20261118-sft-157 | answer_box | 113 | 0 | 0 | 0 | 3 | 3 | 476.5 |
| q3-75-16384-20261118-sft-157 | reasoning | 144 | 0 | 0 | 0 | 1 | 1 | 340.3 |
| q3-75-16384-20261118-sft-157 | delimited | 125 | 0 | 0 | 0 | 0 | 0 | 211.9 |
| q3-75-16384-20261119-sft-157 | number_only | 119 | 0 | 0 | 0 | 2 | 2 | 378.4 |
| q3-75-16384-20261119-sft-157 | answer_box | 119 | 0 | 0 | 0 | 4 | 4 | 550.4 |
| q3-75-16384-20261119-sft-157 | reasoning | 129 | 0 | 0 | 0 | 1 | 1 | 313.7 |
| q3-75-16384-20261119-sft-157 | delimited | 117 | 0 | 14 | 14 | 2 | 2 | 384.0 |
| q3-75-16384-20261117-verified-157 | number_only | 8 | 192 | 0 | 0 | 0 | 0 | 4.7 |
| q3-75-16384-20261117-verified-157 | answer_box | 14 | 192 | 0 | 0 | 0 | 0 | 4.8 |
| q3-75-16384-20261117-verified-157 | reasoning | 5 | 192 | 0 | 0 | 0 | 0 | 4.8 |
| q3-75-16384-20261117-verified-157 | delimited | 4 | 40 | 151 | 0 | 1 | 0 | 8.2 |
| q3-75-16384-20261118-verified-157 | number_only | 12 | 192 | 0 | 0 | 0 | 0 | 4.7 |
| q3-75-16384-20261118-verified-157 | answer_box | 11 | 192 | 0 | 0 | 0 | 0 | 4.8 |
| q3-75-16384-20261118-verified-157 | reasoning | 11 | 192 | 0 | 0 | 0 | 0 | 4.8 |
| q3-75-16384-20261118-verified-157 | delimited | 5 | 47 | 145 | 0 | 0 | 0 | 7.9 |
| q3-75-16384-20261119-verified-157 | number_only | 13 | 192 | 0 | 0 | 0 | 0 | 4.7 |
| q3-75-16384-20261119-verified-157 | answer_box | 10 | 192 | 0 | 0 | 0 | 0 | 4.7 |
| q3-75-16384-20261119-verified-157 | reasoning | 10 | 192 | 0 | 0 | 0 | 0 | 4.8 |
| q3-75-16384-20261119-verified-157 | delimited | 10 | 10 | 182 | 0 | 0 | 0 | 8.5 |

The literal final-answer line is only a format check. Preceding text does not establish that a response contains a valid derivation. All conditions use the same gold-independent final-value extractor.

Unchanged JSON companions matched exactly in 4,032/4,032 paired generations. This check covers decoded text, token counts and termination.

A post hoc direct check parsed 2,303 responses from the verified targets arm as a bare number or a single final-answer line, with 0 disagreements with the shared extractor.

All physics questions passed the companion-agreement check for the delimiter comparison in both arms and all three training orders. Applying the check leaves the full question set.

[Per-item scores](items.json) · [Input fingerprints](inputs.json) · [All estimates](summary.json)
