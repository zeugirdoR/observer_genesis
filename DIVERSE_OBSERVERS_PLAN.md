# Plan: do observers with different priors vote better?

31 December 2026. Fixed and pushed before the main run. An idea of C. C. Rodríguez: a crowd of observers should gain from having different priors over the available information. Code: `experiments/diverse_observers.py`.

## Question

A vote of 8 answers of `Qwen2.5-7B-Instruct` is right on about 94% of GSM8K. If the errors of the 8 answers were independent it would be above 99%. So the observers share their blind spots. Does giving each observer its own prior make their errors less alike, and the vote better?

## Two kinds of prior

- **Examples.** Before the problem, the observer is shown 4 solved problems, drawn from the 7,473 GSM8K training problems with its own Dirichlet(1/2) weights, which is uniform in information volume. Those weights are symmetric, so for 4 different examples this amounts to drawing them at random. The test is therefore about diversity, not about the exponent 1/2.
- **Methods.** The observer is told to use one of 8 ways to go about a problem (equations, working backwards, checking by substitution and so on). The 8 texts are in the code.

## The two crowds

- **Different:** each of the 8 observers has its own prior.
- **Same:** all 8 share the prior of one of those observers, picked at random for every problem. No single lucky prior can decide the result.

An answer is therefore as good on average in both crowds. Only the diversity differs. All observers use the smooth cutoff with nu = 1/2 at T = 1.4, no repetition penalty, at most 1,024 tokens. The crowds share their random numbers.

**Data:** the 1,119 GSM8K test problems of the smooth cutoff test. The training problems are `train.jsonl` of github.com/openai/grade-school-math (sha256 `17f347dc…`), saved as `data/gsm8k_train.jsonl`, not in this repository. **No prior:** the saved smooth run at T = 1.4 on the same problems (limit 768 tokens, 0.08% cut short).

## Rules

The score is the vote of 8, with ties broken at random (the exact average of that). Each problem is one paired observation. There are two kinds of prior, so each gets a 97.5% interval. For each kind:

1. **Diversity helps** if the interval of different minus same lies above zero. This decides.
2. **It is worth using** if the interval of different minus no prior also lies above zero.

If rule 1 is not met, the upper end of the interval says which gains are ruled out. From the spread in the earlier runs, the chance to meet rule 1 is about 14%, 53%, 89% and 99% for a true gain of 0.5, 1, 1.5 and 2 points.

**Also reported, not deciding:** right answers one by one (a control, should be equal in the two crowds), any of 8 right, number of different answers, how alike the errors are, the third of the problems where the model was least sure, and a second scoring of all texts by a separate reader.

## Prediction

Examples: rule 1 not met. Wang and others (2022, arXiv 2207.00747) found that sampling already gives most of the useful diversity, whatever is varied in the prompt. Methods: errors a little less alike, but more likely than not rule 1 is not met either.

## Trial and cost

A trial on 100 problems of Phase 9A, `different` crowds only, so it could not compare the crowds (Vista job 1294477, 0.21 GPU-hours): all answers could be read and none was cut short. One answer was right in 89.0% (examples) and 88.6% (methods), and the 8 methods lay between 86% and 92%. All were kept, and nothing about the test was changed after it except the batch sizes, which are larger to save time.

Main run: 4 crowds of 8,952 answers on one GH200. The observer whose prior is shared has the same prompt and random numbers in both crowds, so its answer is computed once. The time limits of the two jobs keep the whole test within 2 GPU-hours. If a job is stopped by its limit before its crowds are complete, there is no verdict for that kind until C. C. Rodríguez decides whether to finish it.
