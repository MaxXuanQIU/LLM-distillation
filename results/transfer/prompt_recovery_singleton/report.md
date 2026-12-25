# Qwen2.5 student prompt recovery at batch size one

The same 32 problems were scored under each instruction across three paired training orders. Greedy decoding used a 16,384-new-token limit. The accuracy gap subtracts broad-only from 75% coverage. The primary contrast is the gap under the delimiter prompt minus the gap under the answer box. The bootstrap pairs questions across prompts and orders. The evaluation was planned after inspecting the existing native scores.

Both prompts were regenerated one question at a time with no companions. The fixed subset has eight questions per physics scenario. The batched comparison reuses the same questions and checkpoints.

- `answer_box` used “Enter one numeric answer in the answer box. Do not include a unit.”
- `delimited` used “Explain how you solve the problem. End with a separate line of the form Final answer: <number>, with no unit.”

| Instruction | Accuracy gap, points [95% interval] | Change from answer box, points [95% interval] | Native losses recovered, all orders |
|---|---:|---:|---:|
| answer_box | -20.83 [-30.21, -12.50] | +0.00 [+0.00, +0.00] | 0/20 |
| delimited | -14.58 [-23.96, -6.25] | +6.25 [-2.08, +15.62] | 0/20 |

The answer box and delimiter yielded 20 and 14 correct values for broad-only and 0 and 0 for 75% coverage, out of 96 responses per condition and arm.

Recovery starts with seed–question pairs correct for broad-only and unsuccessful for 75% coverage under the answer box. It counts how many became correct for 75% coverage. The gap comparison also accounts for changes in the reference arm.

| Checkpoint | Instruction | Correct /32 | Bare numbers | Final-answer line | With preceding text | Unresolved | Capped | Mean tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| q25-0-16384-20261117-kl-157 | answer_box | 7 | 0 | 0 | 0 | 0 | 0 | 334.5 |
| q25-0-16384-20261117-kl-157 | delimited | 6 | 0 | 1 | 1 | 0 | 0 | 392.0 |
| q25-0-16384-20261118-kl-157 | answer_box | 4 | 0 | 0 | 0 | 0 | 0 | 346.2 |
| q25-0-16384-20261118-kl-157 | delimited | 3 | 0 | 3 | 3 | 0 | 0 | 400.2 |
| q25-0-16384-20261119-kl-157 | answer_box | 9 | 0 | 0 | 0 | 0 | 0 | 388.8 |
| q25-0-16384-20261119-kl-157 | delimited | 5 | 0 | 1 | 1 | 0 | 0 | 408.8 |
| q25-75-16384-20261117-kl-157 | answer_box | 0 | 32 | 0 | 0 | 0 | 0 | 4.9 |
| q25-75-16384-20261117-kl-157 | delimited | 0 | 23 | 9 | 0 | 0 | 0 | 6.1 |
| q25-75-16384-20261118-kl-157 | answer_box | 0 | 32 | 0 | 0 | 0 | 0 | 4.8 |
| q25-75-16384-20261118-kl-157 | delimited | 0 | 2 | 30 | 0 | 0 | 0 | 8.8 |
| q25-75-16384-20261119-kl-157 | answer_box | 0 | 32 | 0 | 0 | 0 | 0 | 4.8 |
| q25-75-16384-20261119-kl-157 | delimited | 0 | 10 | 22 | 0 | 0 | 0 | 7.7 |

The literal final-answer line is only a format check. Preceding text does not establish that a response contains a valid derivation. All conditions use the same gold-independent final-value extractor.

The gap change on these same questions was +11.46 [+2.08, +21.87] points in batches and +6.25 [-2.08, +15.62] at batch size one. The single-question minus interleaved change was -5.21 [-15.62, +4.17] points.

[Per-item scores](items.json) · [Input fingerprints](inputs.json) · [All estimates](summary.json)
