# Continued distillation after instruction tuning

Interim results, December 7, 2026. The long-answer Qwen3 off-policy replication has finished. The multi-seed coverage, preservation and training-length experiments are in progress. [Protocol](../../studies/transfer/protocol.md) · [Live measurements](progress.md)

## Teacher fit and practical performance

All three training orders improved prediction of the same 200 held-out teacher answers. All three lost accuracy on the same 400 original-order ARC questions. The average change was −7.08 percentage points, with a 95% paired question bootstrap interval of −10.67 to −3.50 conditional on these checkpoints. The seeds share the original 5,000 training prompts and teacher answers. [Replication details](replications/summary.md)

| Condition | Teacher-answer cross-entropy | ARC correct / 400 | Same top choice as teacher / 400 |
|---|---:|---:|---:|
| Original student | 0.98656 | 188 | 195 |
| Training seed 20261117 | 0.89654 | 147 | 153 |
| Training seed 20261118 | 0.89701 | 167 | 168 |
| Training seed 20261119 | 0.89693 | 165 | 164 |

On these questions, mean teacher-to-student KL over the available answer letters fell by 0.1402 nats while top-choice agreement fell by 8.33 points. This comparison was identified using the original questions. The protocol specifies a repeat on 384 fresh confirmation questions. [Answer-choice analysis](replications/arc_agreement.md)

## Answer length and prompt coverage

At the original seed, clipping teacher answers at 1,024 tokens gave 152/400 original ARC questions correct, versus 147/400 at 16,384 tokens. The shorter run gained eight questions and lost three relative to the longer run. Both used 157 updates. [Paired length comparison](length/first_seed.md)

On 128 separate development ARC questions, the original student scored 67, the broad-only long-answer checkpoint scored 57, and the 75%-coverage long-answer checkpoint scored 46. Switching the training mixture gained five and lost sixteen questions on these items. The latter run supervised 541,554 covered tokens among 1,742,127 total tokens. Thus 75% of prompts supplied 31.1% of supervised tokens. The equal-token controls and the covered-task outcomes address different explanations for this early result. [Broad-only decisions](arc_decisions/dev/q3-0-16384-20261117-kl-157.json) · [75%-coverage decisions](arc_decisions/dev/q3-75-16384-20261117-kl-157.json)

## What the teachers demonstrated

Each teacher generated responses for 1,875 numerical physics prompts and 1,875 JSON prompts. The Qwen3 teacher gave 1,757 correct explicit final numerical values. Zero responses in either task met the complete strict criteria. The Qwen2.5 teacher produced 88 strictly correct numerical answers and zero strictly correct JSON answers. The verified-target SFT control tests what the student can acquire when covered examples supply exact reference answers. Both model pairs belong to the Qwen lineage. [Qwen3 training targets](sampled_supervision/q3.json) · [Qwen2.5 training targets](sampled_supervision/q25.json)

In a separate learnability control, 32 supervised updates on 1,024 demonstrations took the student from 0/32 to 32/32 on new development instances of an arbitrary routing rule. The preservation and transfer claims will use the fresh confirmation outcomes and paired training seeds. [Original routing scores](rule_control/dev/E0.json) · [Trained routing scores](rule_control/dev/q3-0-16384-20261117-rule-32.json)
