# Result: the smooth cutoff beats an equally random sharp one, by a third of a point

31 December 2026. The plan was fixed and pushed before the run: [SMOOTH_CUTOFF_PLAN.md](SMOOTH_CUTOFF_PLAN.md) (`81ca8da`). Vista jobs 1292719, 1292720 and 1292721, 2.6 GPU-hours. `Qwen2.5-7B-Instruct`, 1,119 GSM8K problems that Phase 9A did not use, 8 answers each.

| Share of right answers | Difference in points | 95% interval | Rule |
|---|---:|---|---|
| 1. smooth minus sharp, same temperature | +0.59 | +0.25 to +0.93 | met |
| **2. smooth minus sharp, equally random (decides)** | **+0.32** | **+0.04 to +0.61** | **met** |

At two of the three temperatures the entropies of matched and smooth differed by slightly more than 2%, so rule 2 uses the value moved to exactly equal entropy, as planned. Without that step it is +0.33 (+0.04 to +0.61).

**The prediction in the plan, that rule 2 would not be met, was wrong.** A little under half of the edge at the same temperature comes from being less random. The rest seems to come from the shape.

| T | Arm | Own T | Right | Majority of 8 | Any of 8 | Different answers | Entropy per token | Cut short |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | smooth | 1.000 | 91.11 | 93.74 | 96.87 | 1.321 | 0.0863 | 0.08% |
| | sharp | 1.000 | 90.35 | 92.76 | 96.60 | 1.351 | 0.1129 | 0.06% |
| | matched | 0.753 | 90.99 | 93.57 | 96.96 | 1.327 | 0.0874 | 0.10% |
| 1.4 | smooth | 1.400 | 90.66 | 93.66 | 96.96 | 1.354 | 0.1256 | 0.08% |
| | sharp | 1.400 | 90.29 | 93.57 | 97.41 | 1.409 | 0.1768 | 0.10% |
| | matched | 1.062 | 90.30 | 93.30 | 96.78 | 1.366 | 0.1228 | 0.04% |
| 1.8 | smooth | 1.800 | 90.56 | 94.19 | 97.23 | 1.390 | 0.1713 | 0.04% |
| | sharp | 1.800 | 89.91 | 94.28 | 97.59 | 1.475 | 0.2493 | 0.09% |
| | matched | 1.369 | 90.06 | 93.66 | 97.05 | 1.410 | 0.1679 | 0.08% |
| | greedy | | 91.33 | | | | 0 | 0.09% |

## How much to believe

- **It only just passed.** The chance of such a difference without a real one is about 0.03. An exact repeat would meet rule 2 about 6 times in 10.
- **It depends on the meaning of "equally random".** At an equal number of different answers, instead of equal entropy, the difference is +0.25 with an interval of -0.03 to +0.55. This was computed after the run.
- **It is small in practice.** It is about one more right answer in 300. Greedy decoding is at least as good on single answers. Right by majority of 8 shows no clear difference (+0.36, -0.13 to +0.85).
- By temperature the difference is +0.12, +0.36 and +0.50. It seems to grow, but no single temperature is clear alone.
- One model, one kind of task. The sharp cutoff was cooled at a fixed p = e^-2. Other settings of min-p were not tried, and neither were other smooth shapes, so this does not single out nu = 1/2.

## Checks

- All 81,687 answers were scored again from the saved texts by a separate reader. 32 came out differently, and both rules are still met (rule 2: +0.33, +0.04 to +0.62).
- Greedy texts of our loop on 7B, without the penalty, agree with Hugging Face on 19 of 32 problems (job 1294404). Where they part, the two tokens were 0 to 0.25 apart, at most two rounding steps of 16-bit logits of this size. Hugging Face one by one against Hugging Face in a batch agrees on 22 of 32, with the same gaps. So this is rounding, not a mistake in the loop.
- The files on Vista and here have the same fingerprints. The texts (12 MB) are on Vista, not in this repository.

`python3 experiments/smooth_cutoff.py report experiments/smooth_cutoff_7B_T1.0.json experiments/smooth_cutoff_7B_T1.4.json experiments/smooth_cutoff_7B_T1.8.json` gives the verdict again, and `python3 experiments/smooth_cutoff_checks.py results` the other numbers.
