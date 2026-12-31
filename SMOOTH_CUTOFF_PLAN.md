# Does the smooth TOI cutoff help, or is it only less random?

Plan, fixed before any run on the 1,119 new problems. 30 December 2026. Code: `experiments/smooth_cutoff.py`.

## Why

Phase 9A compared two ways to draw the next token at the same temperature `T`. Both keep exactly the tokens whose energy gap `dE` is below `2T`.

- **smooth** (TOI, nu = 1/2): weight `(1 - dE/2T)^2`
- **sharp** (min-p with p = e^-2): weight `exp(-dE/T)`

Smooth had more right answers at all three temperatures, by 1.25 points on average, with a standard error of 0.57 when the 200 problems are paired. That is a hint, and it has two problems:

1. `(1 - dE/2T)^2` is always below `exp(-dE/T)`. So at the same `T` the smooth cutoff is less random, and it did give fewer different answers. Cooling the sharp cutoff a little might do the same.
2. The model's own settings contain a repetition penalty of 1.05, and Phase 9A did not switch it off. It hit all arms alike, but the draws were not from the stated weights. Also 12% to 16% of the answers were cut short at 384 tokens.

## Design

- Model `Qwen/Qwen2.5-7B-Instruct`, the prompts of Phase 9A, no repetition penalty, up to 768 tokens.
- The 1,119 GSM8K test problems that Phase 9A did not use, 8 answers each, at `T` = 1.0, 1.4 and 1.8.
- Three arms at each temperature: **smooth**, **sharp**, and **matched**. Matched is the sharp cutoff at a lower temperature `T'` (it keeps `dE < 2T'`), chosen so that its average entropy per generated token equals that of smooth. The code finds `T'` on the 200 old problems without looking at right or wrong.
- All arms of a problem use the same random numbers. One greedy arm is run for reference.

## Rules

The measure is the share of right answers, averaged over the three temperatures. Each problem is one observation, with a two-sided 95% interval.

1. **Same temperature.** Met if the interval for smooth minus sharp is above zero.
2. **Equally random. This is the decisive one.** Met if the interval for smooth minus matched is above zero.

If the entropies of matched and smooth differ by more than 2% at any temperature in the main run, rule 2 uses the value moved along the line between matched and sharp to exactly equal entropy. That value is reported in any case.

| Outcome | What we say |
|---|---|
| Rule 2 met | The smooth shape itself helps on this task. Next: another task and another model. |
| Rule 1 met, rule 2 not | The edge comes from being less random. A cooler sharp cutoff has it too. |
| Neither met | The hint of Phase 9A was luck, or came from its settings. |
| Interval of rule 2 below one point | A gain of one point or more is also ruled out. |
| Interval of rule 2 below zero | The sharp cutoff is better. |

Right by majority of 8, any of 8 right, the number of different answers and each temperature alone are reported with intervals, but do not decide.

With an expected standard error of about 0.25 to 0.3 points, a true gain of one point would meet rule 2 in more than 90% of tests, and a true gain of half a point in about 40% to 50%.

**Prediction before the run:** rule 1 met, rule 2 not met. The result is reported whatever it is.

## Limits

One model, one kind of task, 7 billion parameters. GSM8K is public and may be in the training data, which affects all arms alike. The temperatures are those of Phase 9A. Greedy decoding may well beat all arms on single answers.
