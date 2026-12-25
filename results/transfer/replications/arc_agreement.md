# Teacher agreement at the ARC answer decision

Each model supplies next-letter probabilities normalized over the available answer choices. Forward KL uses the teacher as the reference. Top-choice agreement counts questions on which both models select the same letter. All conditions use the original 400 questions in their original order.

| Condition | Mean teacher-to-student KL (nats) | Same top choice as teacher / 400 |
|---|---:|---:|
| Original student | 1.8091 | 195 |
| 20261117 | 1.7017 | 153 |
| 20261118 | 1.6327 | 168 |
| 20261119 | 1.6723 | 164 |

Averaging the three seeds gives a KL change of -0.1402 nats (95% item interval -0.2505 to -0.0268). Top-choice agreement changed by -8.33 percentage points (-11.92 to -4.75).

The exploratory calculation uses stored probabilities from the same 400 questions whose accuracy decline prompted the analysis. The intervals resample whole questions with all three checkpoints paired. Letter-conditional KL omits the probability assigned to tokens outside the valid choices.
