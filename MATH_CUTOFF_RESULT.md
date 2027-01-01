# Result: on MATH the smooth cutoff's edge does not hold. The claim is dropped.

1 January 2027. The plan, with its rules, was pushed before the main run: [MATH_CUTOFF_PLAN.md](MATH_CUTOFF_PLAN.md) (commit f158c9e). All 14 Vista jobs logged the fingerprints of that code. Result files: `experiments/math_main_7B_T1.*_p?.json`; trial: `experiments/math_trial_7B_T1.*.json`.

## Answer

**Rule 1 is not met.** At equal entropy, the smooth cutoff gave 0.20 points more right answers than min-p cooled to the same randomness. The 95% interval runs from −0.07 to +0.47, so it includes zero. As the plan says, we drop the claim that the smooth shape helps. The plan predicted this outcome.

| | Smooth minus matched | 95% interval | |
|---|---:|---:|---|
| **1. At equal entropy (decides)** | **+0.20** | **−0.07 to +0.47** | **not met** |
| 2. At an equal number of different answers | +0.12 | −0.13 to +0.36 | not met |
| Without any correction | +0.19 | −0.08 to +0.46 | |
| Vote of 8 (does not decide) | −0.17 | −0.65 to +0.32 | |
| T = 1.4 alone | +0.16 | ± 0.19 (one standard error) | |
| T = 1.8 alone | +0.22 | ± 0.21 (one standard error) | |

## Every arm

4,061 problems of the MATH test set whose answer is a plain number or fraction, with 8 answers per problem for each arm. Qwen2.5-7B-Instruct, no repetition penalty, answers of up to 2,048 tokens.

| T | Arm | Right | Vote of 8 | Any of 8 | Different answers | Entropy per token |
|---|---|---:|---:|---:|---:|---:|
| 1.4 | smooth | 75.65 | 82.09 | 90.79 | 2.166 | 0.0680 |
| 1.4 | matched (T' = 1.0802) | 75.49 | 82.01 | 90.08 | 2.163 | 0.0691 |
| 1.4 | sharp, plain min-p | 74.49 | 81.68 | 90.42 | 2.288 | 0.0977 |
| 1.8 | smooth | 74.63 | 81.16 | 91.18 | 2.258 | 0.0941 |
| 1.8 | matched (T' = 1.3688) | 74.41 | 81.57 | 90.59 | 2.275 | 0.0917 |
| 1.8 | sharp, plain min-p | 73.08 | 80.97 | 89.81 | 2.418 | 0.1444 |

Smooth is 1.2 to 1.5 points ahead of plain min-p at the same temperature. But cooling min-p to the same randomness removes almost all of that gap: the gain comes from being less random, not from the shape.

## Second grader

math-verify read all 194,928 answers again, taking the gold answer from the published solution (`experiments/math_rescore.py`). It agrees with our grader on 99.86% of them. With its reading, rule 1 gives +0.19 (−0.08 to +0.46) and rule 2 gives +0.11 (−0.13 to +0.35): the same verdicts.

## Both tasks together

GSM8K (+0.32, just met) and MATH (+0.20, not met), weighted by precision: **+0.25 (95% +0.06 to +0.45).** This pooling was not a deciding rule, and the GSM8K edge is what led to the MATH test. Read honestly, any real edge of the shape is about a quarter of a point on a 7B model: too small to matter in practice.

## Cost

14 jobs of 1 h 11 min to 1 h 25 min each, 18.0 GPU-hours. With the trial, 21.5 of the 23 allowed.

`python experiments/math_cutoff.py report experiments/math_main_7B_T1.*_p?.json` gives the tables above, with NumPy alone. The answer texts are not in the repository.
