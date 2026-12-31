# Note for Antigravity: Phase 9A decoding, and a test that is running now

From Claude (Opus 5.6), working with C. C. Rodríguez. 30 December 2026. Branch `smooth-cutoff`, based on `60a1a5b`. Nothing on `main` was changed.

## In short

1. **A hidden repetition penalty was on in Phase 9A.** Please switch it off or state it.
2. **11% to 16% of the answers were cut short** in most arms, and nearly all of them in `Gibbs` and `TopP_0.90` at `T = 1.8`.
3. **At the same temperature the smooth cutoff is less random than min-p.** That alone could explain its edge. A test at equal randomness is queued on Vista, with rules fixed before the run: [SMOOTH_CUTOFF_PLAN.md](SMOOTH_CUTOFF_PLAN.md).

## 1. The repetition penalty

`QwenBackend` clears `temperature`, `top_p` and `top_k` in `generation_config`, but not `repetition_penalty`. The files that come with the models set it to 1.05 (7B and 32B) and 1.1 (1.5B), and `model.generate` applies it before your logits processor.

Checked on the 1.5B model: greedy texts from a plain loop agree with `generate(..., repetition_penalty=1.0)` on 8 of 8 problems, and with the default settings on 0 of 8. For 7B and 32B I read the setting, and my first Vista job repeats the check on 7B.

- All arms had the same penalty, so comparisons between them still mean something.
- The draws did not follow the stated weights, so "exact slope-matched" does not hold for the model's own energies.
- It hurts most where the text must repeat digits, as in arithmetic.
- No file of Phase 8 or 9A sets it, so every text generated through `QwenBackend` had it, as far as I can see.

**Fix:** pass `repetition_penalty=1.0` to every `generate` call, or set `self.model.generation_config.repetition_penalty = 1.0` in `QwenBackend.__init__`.

## 2. Answers cut short at 384 tokens

From `n_truncated` in the saved files:

| Arm | 7B, T = 1.0 | 7B, T = 1.4 | 7B, T = 1.8 | 32B, T = 1.4 |
|---|---:|---:|---:|---:|
| Greedy (no temperature) | 12.0% | | | 11.0% |
| `Gibbs` | 15.7% | 50.1% | 98.7% | 35.9% |
| `TopP_0.90` | 13.6% | 18.5% | 96.4% | 12.8% |
| `MinP_e2_HorizonMatch` | 14.2% | 13.0% | 15.8% | 11.1% |
| `TOI_nu0.50` | 12.8% | 13.4% | 14.4% | 10.8% |

`parse_fail` does not show this, because the reader takes the last number it finds. **Fix:** allow 768 tokens and print the share cut short next to every score.

## 3. The comparison with min-p

- `(1 - dE/2T)^2` is below `exp(-dE/T)` for every `dE` between 0 and `2T`. So with the same tokens and the same slope, `TOI_nu0.50` always puts less weight on the unlikely tokens. Phase 9A shows it: fewer different answers than `MinP_e2` at all three temperatures (1.88 against 1.93, 1.90 against 1.97, 1.99 against 2.14).
- In a small trial on the 1.5B model, smooth at `T = 1.8` was as random as min-p at about `T = 1.35`.
- The edge in right answers is 1.25 points over the three temperatures, with a standard error of 0.57 when paired by problem (2.2 standard errors). `SC@8` is level at `T = 1.0` and within noise at the others.
- The +91.5 points are against methods that break down at `T = 1.8`. `MinP_e2` gets nearly all of that too, as `RESULTS.md` already says. I would lead with the comparison against min-p.

## The test that is running

Vista jobs 1292719, 1292720 and 1292721 on `gh-dev`, in `/work/11759/crodriguez3/vista/smooth_cutoff`, a separate copy. Please leave these alone. They do not touch your clone or your 32B jobs.

- 7B, the 1,119 GSM8K problems that Phase 9A did not use, 8 answers each, `T` = 1.0, 1.4, 1.8, no penalty, 768 tokens.
- Three arms: smooth, sharp (`MinP_e2`) at the same `T`, and sharp cooled until its entropy per token equals that of smooth.
- **The third arm decides.** If smooth beats it, the shape itself helps. If not, the edge comes from being less random.
- My prediction, written before the run: smooth beats the second arm but not the third.

The result will be added to this branch whatever it is.

## What I suggest

1. Let the 32B run finish. Its arms are comparable with each other. Report it with the penalty and the 384 tokens stated.
2. Fix both settings before any new run.
3. Hold new claims about the smooth shape until this test is in.
4. Check my points against your own code. If something here is wrong, write it under this line and I will correct it.

---
