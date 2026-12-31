# Result: observers with different priors do not vote better

31 December 2026. The rules were fixed and pushed before the run: [DIVERSE_OBSERVERS_PLAN.md](DIVERSE_OBSERVERS_PLAN.md) (`0d1da74`). Vista jobs 1294506 and 1294507, 1.74 GPU-hours, and 0.21 for the trial. `Qwen2.5-7B-Instruct`, 1,119 GSM8K problems, votes of 8 answers.

| Prior | Different | Same | Different minus same | 97.5% interval | Rule 1 | Gain ruled out |
|---|---:|---:|---:|---|---|---:|
| Examples | 93.59 | 93.34 | +0.25 | -0.75 to +1.25 | not met | 1.3 points or more |
| Methods | 93.43 | 93.61 | -0.18 | -1.06 to +0.71 | not met | 0.8 points or more |

**Rule 2 is not met either.** Without any prior the vote is 93.74, as good as any of the four crowds. Different minus no prior: examples -0.15 (-1.22 to +0.92), methods -0.31 (-1.37 to +0.74).

The predictions in the plan held for rule 1. The guess that different methods would make the errors a little less alike did not clearly hold.

## Why there is no gain

| | Examples, different | Examples, same | Methods, different | Methods, same | No prior |
|---|---:|---:|---:|---:|---:|
| Errors alike | 0.585 | 0.592 | 0.534 | 0.537 | 0.570 |
| Different answers per problem | 1.355 | 1.378 | 1.426 | 1.404 | 1.354 |
| Any of 8 right | 97.14 | 97.41 | 97.50 | 97.23 | 96.96 |

The errors are as alike when the priors differ as when they are shared. These priors change how the model works, not what it gets wrong.

## Limits

- **Small gains are not excluded.** The chance to meet rule 1 with a true gain of 1 point was about 53%.
- On the third of the problems where the model was least sure, examples give +0.85 +- 1.04 and methods -0.18 +- 1.12. This does not decide anything.
- One model, one kind of task, and priors given only as text in the prompt. Observers trained on different data, or different models, were not tested.

## Checks

- One answer at a time, the two crowds are equally good, as they should be: +0.22 +- 0.29 (examples), +0.09 +- 0.29 (methods).
- A second, separate reader scored all texts again. It differs on 17 of 35,808 answers and gives the same verdicts: +0.22 +- 0.45 and -0.13 +- 0.40.
- C. C. Rodríguez lifted the limit of 2 GPU-hours before any result was seen. The whole test took 1.95.
- The examples job ran out of memory twice, halved the batch and went on, as built. At most 0.07% of the answers of any crowd were cut short.
