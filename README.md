# `observer_genesis` — Emergence of an Epistemic Observer & $(1+3)$ Spacetime from the Theory of Ignorance (`TOI`)

**Authors:** Carlos C. Rodríguez (`crod569@gmail.com`, [omega0.xyz](https://omega0.xyz)) & Antigravity  
**Status:** Active Research Repository · Phase 1 Verified (`SymPy` + `scipy.integrate.quad` + 9-World Controlled Ablations)

---

## Core Question

> Starting **only** from a raw finite string of bits $B = b_1 b_2 \dots b_N \in \{0,1\}^N$ — with no pre-given observables $\mathcal{X}$, no hypothesis manifold $\mathcal{M}$, no spatial topology, and no external clock — what is the **minimum set of postulates from the Theory of Ignorance (`TOI`)** that evolves a **generative-theory-producing observational system** (an *epistemic Observer*), and how does **$(1+3)$ epistemic spacetime** emerge from the evolutionary process itself?

Grounded in [omega0.xyz](https://omega0.xyz), *There Is No Time, Only Uncertainty* (`zeugirdoR/spacetime-from-ignorance`), *Beyond Bayes* (`me09X.pdf`), *A Geometric Theory of Ignorance* (`ignorance03.pdf`), and `Simmy` / `Meta-Simmy` (`zeugirdoR/simplification`).

---

## The Four Minimal Postulates

1. **Minimal Bit-Observer Substrate ($\mathcal{G}_0$):** An Observer $\mathcal{O} = (G, \theta)$ is a finite self-delimiting transducer DAG (`lag-taps + recurrent state bits + minimal Boolean gates`) paired with continuous Hellinger coordinates $\theta \in \mathcal{M}_G = \prod_{s \in \mathcal{S}_G} S^1_+(2)$ ($\mathrm{Vol}_g = \pi^{|\mathcal{S}_G|}$, vacuum seed $\mathcal{M}_0 = S^1_+(2)$). Every observer simultaneously functions as a **predictor**, **generative simulator**, and **measuring instrument** (Tri-Role Unity).
2. **Unnormalized Self-Dual Meta-Droplet ($\nu = \tfrac{1}{2}$) + Robbins–Monro Horizons:** Plausibility is never prematurely normalized. Primordial observers are sampled from the compact-support Meta-Droplet ($\pi_0(\mathcal{O}) = 2^{-L(\mathcal{O}\mid \mathcal{T}_{\mathrm{BB}})}$) and evolved via horizon-matched Coupled Parallel Tempering with Robbins–Monro (1951) adaptation, yielding exact Lorentzian $(1,d)$ lightcones ($c_{1/2} = 1$) and exact Popperian Horizon Extinction ($t = 0$).
3. **Competing Observers Observing Each Other:** Observers scrutinize both the immovable ground bitstring $B$ and each other via zero-variance conditional sufficiency Hellinger tests, free-running generative Turing roll-outs, and **state-conditioned peer residual probing** (shattering 2-body and 3-body XOR barriers invisible to isolated 1-lag observers).
4. **`Meta-Simmy` Two-Part MDL Blackboard Crystallization ($\mathcal{T}_{\mathrm{BB}}$):** Recurring lag-stencils and gate motifs across surviving observers are factored onto a shared Blackboard iff collective Two-Part MDL strictly decreases, enabling horizontal theory transfer and terminating cleanly at **TOI Conjecture 11.3** fixed points ($\operatorname{MetaSim}(\mathcal{T}_{\mathrm{BB}}^*) = \mathcal{T}_{\mathrm{BB}}^*$).

---

## Phase 1 Empirical Highlights

### 1. Strict 4-Way Controlled Ablation Across 9 Worlds (Held-Out OOS, 3 Seeds)

| Regime | Structured Worlds Mean OOS (bits/bit) | Structured Worlds Mean MDL (bits) | Null Controls (`FairCoin`, `Rule30`) $d_{\text{active}}$ |
|---|---:|---:|---:|
| **(A) `gibbs_isolated`** ($\nu \to 0$) | `0.5854` | `1314.6` | `1.00` (0 hallucinations) |
| **(B) `droplet_isolated`** ($\nu = 0.5$ + RM) | `0.5685` | `1273.4` | `1.00` (0 hallucinations) |
| **(C) `droplet_meta_simmy`** (+ Blackboard) | `0.5595` | `1253.6` | `1.00` (0 hallucinations) |
| **(D) `full_mutual_meta_simmy`** (+ Peer Scrutiny) | **`0.5131`** | **`1157.5`** | **`1.00` (0 hallucinations)** |

- **Non-Markovian `EvenProcess` (infinite Markov order):** Blindly invented the **1-gate cumulative parity invariant** `s_t = XOR(b_{t-1}, s_{t-1})` (`OOS = 0.6766±0.0000`, theoretical `2/3`) — strictly shorter than the textbook 2-gate reset automaton.
- **Multi-Body XOR Barriers (`CA_Rule90`, `Spatial2D`, `Spatial3D_XOR3`):** Peer state-conditioned scrutiny cut `CA_Rule90` MDL by **`-555.7` bits vs. Gibbs** (`3/3` seeds, 1-gate XOR) and cracked the 3-body `Spatial3D_XOR3` barrier (`-501.8` bits vs. isolated Droplet, synthesizing the exact 2-gate double-XOR circuit).
- **Online Non-Stationary Regime Shift:** `0/39` false extinctions during `BiasedCoin(0.8)`, first exact Horizon Extinction ($t(\mathcal{M}_0) = 0.0000$) on the very first 50-bit step after shift to `Markov1(0.88)`, and `39/39` (`100%`) sustained fission detection.

### 2. Epistemic Spacetime $(1+d)$ and $(1+3)$ Emergence

- **Track 2 (Blind Spatial Geometry from Raw 1D Bits):** **`6/6` exact** with zero dimension/stride hints — recovering `0D`, `1D`, `2D (1, 7)`, and **`3D (1, 4, 16)` (`1+3` spacetime, $c_{1/2}=1$)** across `AntiMaj`, `Ising`, and `XOR3` 3D fields.
- **Track 3A/3B (Unbiased Evolution Over $d \in \{1..8\}$ & Theorem 6.1 Leave-One-Out Pincer):** Bare TOI honestly tracks data complexity (`d=7` on rich data, `d=1..2` on vacuum) without faking `1+3`. Activating **just the two pure-TOI geometric stability laws** — attractive embedded Hellinger focusing ($\Delta_{\mathrm{Hell}} = d(d-2)/8 > 0$) + UV Droplet packing stability ($r_H^{4-D}$) — funnels **`24/24` (`100%`) observers to $d = 3$ ($D = 1+3$)** on **both** rich non-3D data and pure vacuum as $r_H \to 0$.
- **Track 3C (`0-Worlds` Co-Evolution, Zero External World):** Primordial observers generating and predicting each other's bitstreams spontaneously build a shared XOR/multi-lag culture (`BB = [(1, 2)]`), lifting mutual predictability from `0.0 -> 196.8` bits saved over $M_0$ at marginal entropy `0.97` bits/bit.

---

## Repository Layout

- [FOUNDATIONS.md](FOUNDATIONS.md) — Formal 4-postulate axiom system, No-Go theorems, and $(1+3)$ bridge.
- [RESULTS.md](RESULTS.md) — Complete verification and empirical ledger across all experiments.
- [AUDIT_LEDGER.md](AUDIT_LEDGER.md) — Hostile Referee #2 Anti-Kool-Aid audit, fixed bugs, and open frontiers.
- `observer_genesis/` — Python + NumPy + compiled `gcc -O3` C kernel (`toi_geometry.py`, `observer.py`, `fast_kernel.c`, `meta_simmy.py`, `bitstreams.py`, `spacetime_emergence.py`).
- `verify_foundations.py` — Exact `SymPy` proofs + quadrature (`< 1e-9`) + C-kernel & unit test suite.
- `experiments/` — Reproducible scripts (`run_ablation.py`, `run_spacetime_1plus3.py`, `run_regime_shift.py`) and JSON ledgers.

---

## Quick Reproducibility

```bash
# 1. Exact SymPy theorems, quadrature checks (<1e-9), C-kernel & unit tests
python3 verify_foundations.py

# 2. Online non-stationary regime shift & exact Horizon Extinction
python3 experiments/run_regime_shift.py

# 3. Epistemic Spacetime (1+d) and (1+3) emergence (Tracks 2, 3A/3B, 3C)
python3 experiments/run_spacetime_1plus3.py

# 4. Strict 4-way controlled ablation across all 9 diagnostic worlds (3 seeds, held-out OOS)
python3 experiments/run_ablation.py
```
