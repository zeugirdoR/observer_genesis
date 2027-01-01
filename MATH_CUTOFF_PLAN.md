# Plan: does the smooth cutoff's edge hold on MATH?

31 December 2026. Fixed and pushed before the main run. Code: `experiments/math_cutoff.py`, answers read by `experiments/math_answers.py`.

## Question

On GSM8K the smooth cutoff (nu = 1/2) gave 0.32 points more right answers than min-p cooled to the same randomness, with a 95% interval of +0.04 to +0.61 ([SMOOTH_CUTOFF_RESULT.md](SMOOTH_CUTOFF_RESULT.md)). Does the edge hold on a second, harder task?

## Setup

- `Qwen2.5-7B-Instruct`, system prompt "Please reason step by step, and put your final answer within \boxed{}.", no repetition penalty, answers of up to 2,048 tokens.
- The MATH test set (Hendrycks and others, 2021). Only the 4,061 problems whose published answer is a plain number or fraction, so that right and wrong are exact. The training problems are used only for the trial.
- **Smooth:** weight (1 - dE/2T)² for dE < 2T. **Matched:** exp(-dE/T') for dE < 2T', with T' below T chosen so that the entropy per token equals smooth's. **Sharp:** exp(-dE/T) for dE < 2T, plain min-p with p = e^-2 at the same temperature. dE is the gap in logit from the top token.
- T = 1.4 with T' = 1.0802, and T = 1.8 with T' = 1.3688 (from the trial).
- **8 answers** per problem for every arm. Smooth, matched and sharp on all 4,061 problems, at both temperatures. The arms share their random numbers.

## Rules

Each problem is one paired observation. The score is the share of right answers. The interval comes from drawing problems again (20,000 draws). The two temperatures are averaged.

1. **Decides:** smooth minus matched, moved along the sharp family until the entropy per token is exactly equal. The edge holds if the 95% interval lies above zero.
2. **Second:** the same, but moved until the number of different answers per problem is equal. On GSM8K this is where the edge was weakest.

Both met: the shape helps on two tasks. Rule 1 only: the answer depends on what "equally random" means. **Rule 1 not met: we drop the claim that the shape helps.**

**Also reported, not deciding:** the uncorrected difference, the vote of 8, each temperature alone, every arm's score and entropy, and GSM8K and MATH combined (weighted by precision). All answers are read again by a separate grader (math-verify), and both verdicts are shown.

## Prediction

Rule 1 not met. On GSM8K the edge only just passed, and a repeat would pass about 6 times in 10.

## Trial (Vista jobs 1294562 and 1294563, 3.53 GPU-hours)

600 training problems, 8 answers, both temperatures. The trial report gives the spread of smooth minus matched between problems, but never its mean.

- **Matching:** T' = 1.0802 at T = 1.4 (the first guess 1.0618 gave entropy 0.0655 against 0.0676) and T' = 1.3688 at T = 1.8.
- **Answers per problem:** with 8 the spread is 7.41 points and the error 0.116, so an edge of 0.33 points would be seen about 8 times in 10 (0.81). 16 answers would give 0.98, but the whole test would then cost about 29 GPU-hours, more than the 23 allowed. 8 are used.
- **Cutoff widths (your dynamic p):** on the third of the problems the model is surest of, nu = 0.7 was better than 0.5 by +0.88 +- 0.60 (T = 1.4) and +1.06 +- 0.72 (T = 1.8). On the least sure third no width was better (+0.38 +- 0.87 and -0.25 +- 0.88). nu = 0.35 was never better. But nu = 0.7 is also less random, so this cannot separate shape from randomness, and the difference between sure and unsure problems is not significant. p stays fixed; no test of a dynamic p is planned from this.
- Cut short: at most 0.65% of answers in any arm. No answer could be read in 2.5 to 3.0%.

## Self-test of the rules

Made-up problems with a known truth (`selftest`, 150 runs per setting). False "met" when there is no edge: about 4 to 5% for either rule (pooled over 750 runs), a little above the intended 2.5%. With plain min-p on only 1,000 problems, as first planned, rule 2 was unstable: in some draws the correction divides by almost zero. On all 4,061 problems it is stable, and rule 2 is met in 87% of runs for a true edge of 0.8 points (66% on 1,000 problems). The made-up problems are noisier than the real ones (error 0.20 against 0.116), so the chances for a real edge of 0.33 points are higher than the 33% the self-test gives.

## Cost

About 17 GPU-hours on Vista: 14 jobs (7 per temperature, every 7th problem), each about 75 minutes, limit 1 h 55 min. With the trial, about 20.5 of the 23 allowed. If the first jobs show that the total would go beyond 23, the runs stop and C. C. Rodríguez decides.

The result is shown to C. C. Rodríguez before it is pushed, whatever it is.
