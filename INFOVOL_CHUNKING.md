# Information volume decides the chunks

Branch `infovol-chunking`. Idea and criterion: C. C. Rodríguez, *The ABC of Model Selection: AIC, BIC and the New CIC* (2005), https://omega0.xyz/omega8008/CIC/me05.pdf. Built and tested by Claude Opus 5.6.

## Why
Before this branch the size of a chunk was set by hand: 8 for text (it started from bytes) and 4 in `_simplex_energy_on_bits`. Phase 1 agents had look-backs but no notion of a chunk. Volume entered only after the cut.

## What is new
| File | What it does |
|---|---|
| `observer_genesis/infovol.py` | Exact volume-uniform integral for chunks of n bits, with V = πᵏ/(k−1)!, k = 2ⁿ⁻¹; choice of size and starting point; regimes |
| `observer_genesis/infovol_kernel.c` | The whole society of clocked look-back agents, summed exactly |
| `observer_genesis/clocked_society.py` | Evolving agents (clock, starting point, look-backs, rule), one family per clock size |
| `observer_genesis/chunk_ladder.py` | Bits → letters → words → lines, one rule at every level |
| `verify_infovol.py` | Exact checks: quadrature, Monte Carlo, brute force over all agents, no look-ahead |
| `experiments/run_infovol_chunking.py` | All results below (`--part paper, encodings, societies, text, regimes`) |

Two choices differ from the paper:
- **The exact integral replaces CIC.** It has a closed form here. CIC is its large-sample expansion and fails when long chunks are allowed: n = 9, N = 800, sizes 1–12, parameters uniform in volume: CIC 0/100, exact 100/100.
- **Naming the chunk size costs a few bits.** Otherwise a short fair-coin stream prefers very long chunks by about 6 bits.

## Results (seeds not used during design)
**1. The 2005 experiment is reproduced.** n = 9, N = 100, sizes 2–9, uniform conditionals: AIC 0, BIC 0, CIC 100, exact 100 out of 100.

**2. Chunk sizes of unknown encodings.** Volume alone found the size in 20/20 streams at every length from 200 to 20,000 bytes for 8-bit text, 7-bit text, shuffled 8-bit text, 11-bit symbols, 2-bit symbols and a fair coin. For 5-bit letters it moves to pairs (10 bits) from 5,000 bytes on; judging with look-backs included restores 5 in 20/20. That second judge is unreliable for independent 2-bit symbols (picks 4 or 6 in up to half the streams).

**3. Evolving societies.** 9 worlds × 20 streams, 6,000 bits to learn from. Solved = held-out cost within 0.02 bits/bit of the true theory.

| Society | All 180 | The 100 with hidden chunks | Seconds |
|---|---|---|---|
| Clock, exact volume | **180** | **100** | 2.9 |
| Clock, BIC instead of volume | 177 | 97 | 2.6 |
| Clock, no "what is still unexplained?" clue | 147 | 75 | 0.9 |
| No clock, same effort | 80 | 0 | 6.4 |
| Phase 1 society | 72 | 2 | 2.9 |

**4. Text from raw bits.** Bits per letter on held-out text; nothing is said about bytes, letters or words. "Frozen" stops learning at the test text; "learning" goes on.

| Text | No clock (frozen) | Clock (frozen) | Clock + words (frozen) | Clock + words (learning) | PPMd (learning) | Earlier pure TOI | Best earlier TOI + neural |
|---|---|---|---|---|---|---|---|
| Aesop | 2.179 | 2.037 | 1.980 | 1.937 | 1.920 | 2.199 | 1.968 |
| Grimm | 1.942 | 1.861 | 1.809 | 1.692 | 1.687 | 2.011 | 1.819 |
| Sherlock | 2.027 | 1.931 | 1.876 | 1.785 | 1.789 | 2.085 | 2.026 |
| Noisy | 0.859 | 0.780 | 0.590 | 0.579 | 0.582 | 0.784 | **0.476** |
| MicroWorld | 0.341 | 0.340 | 0.249 | 0.247 | 0.269 | **0.169** | 0.170 |

The earlier models and PPMd were given bytes. The earlier hybrids adapt within each story, so they sit between the two modes. Same splits as before (gzip scores match). Repacking Aesop as 7-bit text and dropping its first 3 bits gives the same score to four decimals. End marks found by volume: the space first in every prose corpus; line end first in MicroWorld, then the space inside the lines; none in random letters.

**5. Regimes (Figure 2 of the paper).** Sound + JPEG + text + gzip, 40 KB, 20 streams: every true boundary found within 72 bytes. One or two extra cuts per stream, none more than 256 bytes outside the gzip part.

## Limits
- **Volume's own share is large only when chunks are large for the data.** With 2–4 bit chunks BIC does almost as well (table 3).
- **The text agents are about as good as PPMd, not better.** Exact summing over look-back agents is context-tree weighting (Willems, Shtarkov, Tjalkens 1995); learned pooling comes from the PAQ family. What is new here is that the clock, letters and words are found by volume.
- **Hand-made models still win on MicroWorld** (explicit laws about who holds what) **and neural hybrids on Noisy.**
- Droplet extinction (ν = ½) is used in the evolving society but was not tested against alternatives here. The exact sum uses ordinary probabilities.
- Regime sound was found as 8-bit chunks, though it is 16-bit: 10 KB is too little for 65,535 parameters.
- PPMd: `pyppmd` 1.3.3, order chosen on the training text, size(train + test) − size(train).

## Found in passing, not changed
`_simplex_energy_on_bits` adds log V to an integral that already contains it. In 120 runs of the bare version this changed no choice. Its fixed 4-bit chunks give "dimension 7" even for a biased coin.

## Next
1. Let a chunk have inner structure (sparse bitnets, with their own volumes), so 16-bit sound is affordable.
2. Give text agents the MicroWorld kind of memory: who holds what, now that words are found and not given.
