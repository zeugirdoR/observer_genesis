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
| `observer_genesis/sparse_bitnet.py`, `sparse_kernel.c` | Sparse nets: each bit of a chunk names its own few parents; dense and sparse agents compete |
| `verify_sparse_bitnet.py` | Checks of the volumes, of the sum over all sparse agents, and of parent finding |
| `verify_infovol.py` | Exact checks: quadrature, Monte Carlo, brute force over all agents, no look-ahead |
| `experiments/run_infovol_chunking.py` | All results below (`--part paper, encodings, societies, text, regimes, sparse`) |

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

## Sparse bitnets
A full table on 16 bits needs 65,535 numbers. A sparse agent lets each bit of the chunk choose a short ordered list of parents among the earlier bits of the stream, inside the chunk or before it. Time orders the arrows, so any choice is a legal net. Each new parent must pay for its own name, and splits only the contexts where it helps. All prunings of the lists are then summed exactly.
- **The starting point stops mattering.** Parents are distances back in the stream, so only the chunk size has to be found.
- **Volumes.** The closed form of Rodríguez 2004 (eq. 33) is exact for complete nets and for nets where no parent has parents, and a lower bound otherwise; `verify_sparse_bitnet.py` checks it by simulation. Do not use π¹⁺²ⁿ for lines and stars.

**Does the right volume find the right net?** 4 bits, all 64 nets scored, 1,000 trials per cell, percent of true nets found (`experiments/run_sparse_recovery.py`):

| Coins drawn from, samples | AIC | BIC | One coin per table row | Closed-form volume | Exact volume |
|---|---|---|---|---|---|
| Volume, 100 | 37.6 | 35.2 | 39.6 | 41.3 | 42.0 |
| Volume, 300 | 52.0 | 56.1 | 58.5 | 59.7 | 60.0 |
| Uniform, 100 | 24.2 | 21.6 | 27.9 | 25.9 | 25.5 |
| Uniform, 300 | 38.3 | 39.3 | 46.1 | 45.0 | 44.5 |

Volume beats BIC by 4 to 7 points. The coupling between nodes adds little over one coin of volume π per table row, so the fast agents use the latter: each bit can then choose alone.

**Dense against sparse.** The agent with the smallest bill on the training part (first 75%) is used on the rest. Bits paid per bit, still learning:

| Streams | Family chosen | True chunk size found | Mean cost | xz | Beats xz |
|---|---|---|---|---|---|
| 29 recordings, 16-bit | sparse 29 | 26 | 0.401 | 0.472 | 29 of 29 |
| 12 pictures, 24-bit colour | sparse 12 | 9 | 0.215 | 0.265 | 10 of 12 |
| 5 texts | dense 5 | 5 | 0.193 | 0.228 | 4 of 5 |
| Fair coin | no parents | 1 | 1.000 | 1.000 | |

The misses: two recordings read as 8-bit, one as 32, three pictures as 8. Agents allowed to look far back find the row above in pictures (180 chunks). Six of the recordings, all in the table, were used while designing.

## Limits
- **Volume's own share is large only when chunks are large for the data.** With 2–4 bit chunks BIC does almost as well (table 3).
- **The text agents are about as good as PPMd, not better.** Exact summing over look-back agents is context-tree weighting (Willems, Shtarkov, Tjalkens 1995); learned pooling comes from the PAQ family. What is new here is that the clock, letters and words are found by volume.
- **Hand-made models still win on MicroWorld** (explicit laws about who holds what) **and neural hybrids on Noisy.**
- Droplet extinction (ν = ½) is used in the evolving society but was not tested against alternatives here. The exact sum uses ordinary probabilities.
- Regime cutting still uses full tables, so its 16-bit sound is read as 8-bit chunks. Sparse nets are not in it yet.
- **Sparse nets are worse than dense look-backs on text** (Aesop, 60 KB: 2.59 against 2.23 bits per letter). The bill picks the right family; nothing yet combines them.
- An expert who is told "signed 16-bit numbers, linear prediction" still beats the sparse agents on 10 of the 14 recordings where it was tried. The agents see bits, not numbers.
- Looking far back helps on some pictures and hurts on others; the gains are small.
- Choosing parents greedily is the K2 idea of Cooper and Herskovits (1992).
- PPMd: `pyppmd` 1.3.3, order chosen on the training text, size(train + test) − size(train).

## Found in passing, not changed
`_simplex_energy_on_bits` adds log V to an integral that already contains it. In 120 runs of the bare version this changed no choice. Its fixed 4-bit chunks give "dimension 7" even for a biased coin.

## Next
1. Let bits form numbers: an agent that finds that a group of bits adds and subtracts, which is what the linear expert knows.
2. Give text agents the MicroWorld kind of memory: who holds what, now that words are found and not given.
