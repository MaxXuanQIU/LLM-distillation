# How does the final answer instruction change the Qwen2.5 teacher's physics answers?

The same problems received both instructions. The comparison was specified after seeing the native scores. A difference subtracts the no-explanation condition from the answer-box condition. Intervals resample whole problems within each bank.

The no-explanation condition used “Give your final value as a number with no units or explanation.”
The answer-box condition used “Enter one numeric answer in the answer box. Do not include a unit.”

| Problem bank | Instruction | Correct final values | Bare numbers | Strict passes | Unresolved | Mean tokens | Median tokens | Capped |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| dev (64) | No explanation | 6 | 64 | 6 | 0 | 5.1 | 5 | 0 |
| dev (64) | Answer box | 53 | 4 | 0 | 1 | 266.6 | 276.5 | 0 |
| confirm (192) | No explanation | 21 | 192 | 21 | 0 | 5.3 | 5 | 0 |
| confirm (192) | Answer box | 174 | 1 | 0 | 0 | 286.1 | 296 | 0 |

| Problem bank | Gained / lost correct values | Accuracy difference (points) | Mean token difference | Bare-number difference (points) | Unchanged JSON companions |
|---|---:|---:|---:|---:|---:|
| dev | 48 / 1 | +73.44 [+60.94, +84.38] | +261.52 [+240.80, +280.05] | -93.75 [-98.44, -87.50] | 64 / 64 |
| confirm | 153 / 0 | +79.69 [+73.96, +84.91] | +280.82 [+274.47, +286.85] | -99.48 [-100.00, -98.44] | 192 / 192 |

Each JSON companion retained its original prompt and place in the batch. The agreement count requires identical decoded text, token count, and termination status. This paired contrast tests the whole final instruction in this teacher and these four physics scenarios.

[Item scores](items.json) · [Input fingerprints](inputs.json) · [All paired estimates](summary.json)
