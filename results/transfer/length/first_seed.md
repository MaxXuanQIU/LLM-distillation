# Training answer length on the archived benchmark

Both Qwen3 off-policy runs use the same training order, prompt IDs, original teacher answers, learning-rate schedule and optimizer update count. The shorter arm clips the saved answers without adding EOS.

| Training cap | Supervised tokens | Held-out teacher-answer cross-entropy | ARC correct / 400 |
|---|---:|---:|---:|
| 1,024 | 3,626,471 | 0.90093 | 152 |
| 16,384 | 4,728,146 | 0.89654 | 147 |

Relative to the long-answer checkpoint, the short-answer checkpoint gained 8 previously failed questions and lost 3 previously passed questions. The full-run archived ARC predictions were independently reproduced before this comparison. This exploratory result uses one training seed. ARC scores the next answer letter, so the training cap has no direct effect on its decoding budget.
