# `observer_genesis` — Emergence of an Epistemic Observer & $(1+3)$ Spacetime from the Theory of Ignorance (`TOI`)

**Authors:** Carlos C. Rodríguez (`crod569@gmail.com`, [omega0.xyz](https://omega0.xyz)) & Antigravity  
**Status:** Active Research Repository · Phases 1–11 Verified (`7/7` SymPy/Unit Proofs · `13/13` `verify_infovol` · `13/13` `verify_sparse_bitnet` · `5/5` `verify_hybrid_lookup` · `5/5` `verify_toi_attention` · `1+3` Bit-Observers · Soft-TOI Prose · 7-Attack Dynamic Red-Team · Emergent Curvature + 12-Seed Control · **TACC Vista GH200 `Qwen2.5-7B & 32B` TOI Decoding + Opus 5.6 Pre-Registered GSM8K & MATH Audits** · **Phase 10 Exact Info-Vol MDL** · **Phase 11 Route A Multi-Match TOI Lookups + Route B Internal TOI $\nu = 1/2$ Attention**)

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

## Phase 2 Empirical Highlights — Evolving Generative Theories from Raw ASCII vs. `GPT-nano`

Using the **exact same domain-agnostic 4-stage TOI + `Meta-Simmy` + multi-lineage competing-observer engine** (`observer_genesis/language_observer.py` — zero English/math hardcoding, verified via random bijective ASCII ciphers) across raw ASCII streams:

1. **Raw-Bit $\to$ Byte-Framing Bridge:** Feeding raw unpacked `0/1` bits of `MicroWorld_ASCII` into Phase 1's bit-observer blindly discovered `taps = (6, 7, 8, 10)` — exact **lag-8 byte framing** (`0.9882 -> 0.8230` OOS bits/bit).
2. **Grounded Micro-English World (`MicroWorld_ASCII`, 80.5 KB train / 25.1 KB test):** Blindly crystallized all 19 words, fused 6 latent variable classes (including **Horizon-Extinction Semantic Fission** of syntactic verbs into causal `Link = {grabbed, took}` vs `Unlink = {dropped, left}`), 7 sentence templates, and exact zero-violation carrying physics registers (`M0: AGENT->ROOM`, `M1: OBJ->ROOM`, transitive carry link `L0: OBJ->AGENT`, `CoBind` preconditions, and `EqRead` QA laws).
3. **Polymorphic Ring Identities (`MathIdentities_ASCII`, 35.4 KB train / 10.8 KB test):** Automatically selected the atomic-byte competing lineage by training-only Two-Part MDL and extracted all 8 $\forall$-quantified algebraic axioms verbatim (`Law(T0)..Law(T7)`), verified by an independent read-only `SymPy` oracle (`expand(LHS - RHS) == 0`).

| Corpus | Model | OOS (bits/B) | Theory Bits | Total Two-Part MDL | Exact Oracle Validity | Cipher-Invariant? |
|---|---|---:|---:|---:|---:|:---:|
| **`MicroWorld_ASCII`** | `gzip -9` (LZ77) | `0.5677` | — | `51,688.0` | — | — |
| | `Byte_5gram_LM` | `0.3693` | `13,412.8` | `42,958.7` | `0.0%` 0-Halluc (`12.5%` QA) | — |
| | `GPT_nano_3L_174k` (`block=320`, 2000 steps) | `0.2011` | `698,624.0` | `714,303.5` | `1.7%` 0-Halluc (`11.3%` QA) | — |
| | **`TOI_MetaSimmy_Observer`** | **`0.1693`** | **`2,194.4`** | **`15,799.4`** | **`100.0%` 0-Halluc (`240/240` QA, `100%` novel)** | **Exact (`0.1693`)** |
| **`MathIdentities_ASCII`** | `gzip -9` (LZ77) | `1.8298` | — | `72,928.0` | — | — |
| | `Byte_5gram_LM` | `1.3012` | `62,914.4` | `104,693.3` | `0.0%` `SymPy` true (`12.5%` balanced) | — |
| | `GPT_nano_3L_158k` (`block=96`, 2000 steps) | `0.4323` | `633,088.0` | `648,857.8` | `83.3%` `SymPy` true (`98.3%` balanced) | — |
| | **`TOI_MetaSimmy_Observer`** | **`0.3954`** | **`1,349.3`** | **`15,576.6`** | **`100.0%` `SymPy` true (`120/120`, `63.3%` novel)** | **Exact (`0.3954`)** |
| **`RandomASCII_Null`** | **`TOI_MetaSimmy_Observer`** | **`5.0284`** *(true `5.000`)* | — | — | **0 merges, `Structured=False` (0 hallucinations)** | — |

---

## Phase 3 & 4 Empirical Highlights — Hierarchical Soft-TOI Open Prose (516 KB Grimm, Aesop, 3% Noise) & Spacetime-Language Bridge

Upgrading Phase 2 to a **Hierarchical Soft-TOI Competing-Observer Engine** (`observer_genesis/prose_observer.py` — 2-pass recursive word+phrase `Meta-Simmy` Blackboard, emergent 1-bit delimiter parity state `q_parity = XOR(q_parity, tok == q)`, 2nd-order polysemy-aware Soft Hellinger HMM, local-Fisher per-edge MDL context trees, and a **multiplicative TOI plausibility episode cache** weighted by blind within-episode burstiness) evaluated across a **6-axis objective suite** (`observer_genesis/prose_metrics.py`) against un-handicapped `Byte_5gram_LM`, `gzip -9`, and a 3-layer full-context GPU `GPT_nano_3L_186k` (`block_size=384`, `2,500–3,000` steps):

| Corpus | Model | OOS (b/B) | Theory Bits | Total MDL | RealW% | `dH2` $\downarrow$ | Struct% | Syn% | EntPMI% | DiscPMI% | Cipher-Inv? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`AesopsFables_ASCII`** *(154 KB train)* | `GPT_nano_3L_186k` | `2.2265` | `747,776` | `1,063,209` | `76.9%` | `0.907` | `70.8%` | `76.0%` | `51.0%` | `44.6%` | — |
| | **`TOI_HierProse_K24`** (`7.3s` CPU) | **`2.1994`** | **`116,930`** | **`408,790`** | **`87.6%`** | **`0.882`** | **`72.2%`** | **`90.0%`** | **`64.3%`** | **`83.9%`** | **Exact (`2.1994`)** |
| **`NoisyNarrative_3pct`** *(163 KB, 3% typos)* | `GPT_nano_3L_186k` | **`0.5115`** | `747,776` | `816,120` | `87.0%` | `0.580` | **`82.1%`** | `100.0%` | `54.7%` | `58.3%` | — |
| | **`TOI_HierProse_K24`** (`4.1s` CPU) | `0.7843` | **`86,691`** | **`198,912`** | **`97.5%`** | **`0.523`** | `77.2%` | **`100.0%`** | **`92.2%`** | **`96.7%`** | **Exact (`0.7843`)** |
| **`GrimmsFairyTales_ASCII`** *(420 KB train)* | `gzip -9` | `2.7133` | — | `1,130,712` | — | — | — | — | — | — | — |
| | `Byte_5gram_LM` | `2.0688` | `1,655,100` | `2,201,123` | **`97.1%`** | **`0.824`** | `61.0%` | `86.0%` | `50.6%` | `61.7%` | — |
| | `GPT_nano_3L_186k` (`3000` steps) | `2.0192` | `747,776` | `1,527,716` | `88.1%` | `0.856` | **`64.7%`** | `78.0%` | **`57.5%`** | `56.7%` | — |
| | **`TOI_HierProse_K24`** (`20.2s` CPU) | **`2.0106`** | **`271,028`** | **`975,459`** | `93.8%` | `0.840` | `45.5%` | **`87.0%`** | `56.9%` | **`75.0%`** | — |
| **`RandomASCII_Null`** | **`TOI_HierProse_K1`** | **`5.0013`** | **`486.5`** | — | — | — | — | — | **0 merges, 0 phrases, `K=1`, 0 higher ctx** | — | — |

### Phase 4 Track 3 — Bridging Phase 1's Emergent $(1+3)$ Spacetime to Real-Prose Observers (`spacetime_language_bridge.py`)
- **Horizontal `Meta-Simmy` Blackboard Transfer (`Aesop <-> Grimm`):** Pooling competing Aesop & Grimm observers into a shared Blackboard (`1,139` words + `110` phrases) saved **`+112,948.6` bits** of collective Two-Part MDL and **improved held-out OOS on BOTH domains simultaneously**: Aesop `2.2080 -> 2.1455` b/B and Grimm `1.9575 -> 1.8376` b/B (beating `GPT-nano` by `-0.18` b/B!).
- **Hellinger Concept Manifold & Epistemic Proper-Time Dilation:** Both Aesop (`d_PR = 16.84`) and Grimm (`d_PR = 17.08`) live on an emergent `(1, 17)` Lorentzian Hellinger manifold ($c_{1/2} = 1.0$) where geodesic belief-jump proper time $\Delta\tau_t$ accelerates on high-surprisal tokens (`1.13x` on Aesop, `1.26x` on Grimm, $r = +0.368$).
- **Online 3-Regime Horizon Extinction (`Aesop -> Grimm -> 15%-Corrupted OOD`):** Both observers accurately recognize shared English prose across Aesop/Grimm (with Grimm beating Aesop `+0.403` vs `+0.226` margin in Regime 2), then hit **`100.0%` (`20/20`) Mutual Double Horizon Extinction** ($t_{\text{surv}}(A) = t_{\text{surv}}(G) = 0$) on corrupted OOD noise.
- **Real-Prose Theorem 6.1 $(1+3)$ Concept-Spacetime Pincer:** `Bare_Prose_MDL` honestly climbs to `d = 6` (Aesop) and `d = 8` (Grimm) without faking `1+3`; enabling the pure-TOI Attractive + UV pincer locks Aesop `24/24` on **`d = 3 (D = 1+3)`** at $r_H = 0.04$, while richer Grimm prose shows a physical UV scale crossover from `d = 4` ($r_H = 0.04$) to **`d = 3 (D = 1+3)`** as precision sharpens ($r_H \le 0.01$).

---

## Phase 5 Empirical Highlights — Neuro-Symbolic `TOI + Transformer` (Hinton Slow/Fast Weights) & 7-Attack Red-Team Spacetime Audit

### Pillar 1 — Byte-Synchronized `TOI + Transformer` Slow/Fast Hybrid (`observer_genesis/toi_transformer.py`)
Glues a **Slow Connectionist Cortex** (frequency-canonicalized 3L Byte `GPT-nano`, ~182k params — 100% invariant to random ASCII ciphers down to SGD initialization!) with a **Symbolic TOI Hellinger/KT Anchor** and **Fast Hinton-Style Online TOI Weights** (empirical-Bayes within-episode burstiness entity salience, online Hebbian episode bigrams, latent topic posterior, 1-bit `"` parity, and exact logical register Horizon Extinction — calibrated strictly on an internal 88/12 split with zero test peeking):

| Corpus | Model | OOS (b/B) $\downarrow$ | RealW% | `dH2` $\downarrow$ | Syn% | EntPMI% | DiscPMI% | Exact Cipher `|diff|` |
|---|---|---:|---:|---:|---:|---:|---:|:---:|
| **`AesopsFables_ASCII`** *(154 KB)* | `GPT_nano_SlowOnly_182k` | `2.2882` | `74.1%` | `0.918` | `77.0%` | `51.0%` | `44.6%` | — |
| | `TOI_HierProse_K24` *(Pure TOI)* | `2.1994` | `87.3%` | `0.890` | **`90.0%`** | `64.3%` | **`83.9%`** | `0.0000` |
| | `TOI_SlowSym_NoFast_182k` *(Fast OFF)* | `1.9779` | `84.5%` | `0.887` | `88.0%` | `51.0%` | `50.0%` | — |
| | **`TOI_SlowFast_3L_182k` (FULL HYBRID)** | **`1.9682`** | `85.5%` | **`0.886`** | `87.0%` | **`69.4%`** | `64.3%` | **`0.00e+00`** |
| **`NoisyNarrative_3pct`** *(163 KB, 3% typos)* | `GPT_nano_SlowOnly_180k` | `0.4982` | `89.7%` | `0.564` | `100.0%` | `57.8%` | `65.0%` | — |
| | `TOI_HierProse_K24` *(Pure TOI)* | `0.7843` | **`97.4%`** | **`0.534`** | `100.0%` | **`92.2%`** | **`96.7%`** | `0.0000` |
| | `TOI_SlowSym_NoFast_180k` *(Fast OFF)* | `0.4866` | `82.8%` | `0.650` | `100.0%` | `62.5%` | `60.0%` | — |
| | **`TOI_SlowFast_3L_180k` (FULL HYBRID)** | **`0.4760`** | `83.5%` | `0.660` | **`100.0%`** | `76.6%` | `76.7%` | — |
| **`GrimmsFairyTales_ASCII`** *(420 KB)* | `GPT_nano_SlowOnly_183k` | `2.0191` | `90.1%` | `0.867` | `83.0%` | `57.5%` | `61.7%` | — |
| | `TOI_HierProse_K24` *(Pure TOI)* | `2.0106` | `93.8%` | `0.840` | `87.0%` | `56.9%` | **`75.0%`** | — |
| | `TOI_SlowSym_NoFast_183k` *(Fast OFF)* | `1.8246` | **`94.4%`** | `0.839` | **`92.0%`** | `61.3%` | `55.0%` | — |
| | **`TOI_SlowFast_3L_183k` (FULL HYBRID)** | **`1.8185`** | `94.1%` | **`0.833`** | `91.0%` | **`67.5%`** | `61.7%` | — |

- **Strict Synergy Across Every Open-Domain World:** `TOI_SlowFast_3L` beats **both** `GPT-nano` and `Pure TOI` on held-out OOS across **all three corpora** (`-0.320` b/B vs `GPT-nano` on Aesop, `-0.201` b/B on Grimm, `-0.022` b/B on 3%-typo narrative) while Fast TOI Weights add **`+10.0%` to `+18.8%`** Entity Continuity (`EntPMI%`) over `GPT-nano` and pass exact **`0.00e+00`** bit-for-bit random ASCII cipher invariance + `0`-merge null control (`OOS = 5.0293`).
- **`MicroWorld_ASCII` Logical Fast-Weight Gate:** Attaching TOI's exact relational register Horizon Extinction gate takes `GPT_nano_SlowOnly` from `OOS = 0.2106, Gram = 80.8%, ActOK = 45.0%, 0-Halluc = 0.0%, QA = 12.8% (26/203)` to **`OOS = 0.1695, Gram = 100.0%, ActOK = 100.0%, 0-Halluc = 100.0%, QA = 100.0% (240/240), Novel = 100.0%`**.
- **Honest Pareto Tradeoff:** `Pure TOI` still wins **Total Two-Part MDL** (`409k` vs `2.16M` on Aesop; `975k` vs `3.51M` on Grimm) because the unpruned Char-6 anchor adds `1.2M–2.2M` bits, whereas `TOI_SlowFast` dominates held-out OOS compression, syntax, entity continuity, and smooth story generation.

### Pillar 2 — Ruthless 7-Attack Red-Team Audit of Emergent "Physical" Space & Time ([RED_TEAM_VERDICT.md](RED_TEAM_VERDICT.md))
Full adversarial falsification suite ([`observer_genesis/redteam_spacetime.py`](observer_genesis/redteam_spacetime.py), [`experiments/run_redteam_spacetime.py`](experiments/run_redteam_spacetime.py)):
1. **UV Exponent Circularity (`Attack 1`):** `4 - D` comes honestly from `2p - D` at quadratic curvature `p = 2` (`R^2`), not hardcoding — **but** demanding UV finiteness at `p = 2` (vs `p = 1` empty or `p = 3 -> d in {3,4,5}`) IS a geometric regularity postulate.
2. **Fake-Lorentzian & `nu` Uniqueness (`Attack 2`):** `(1, d)` signature holds for **all** `nu in (0, 1)` (only self-duality `nu = delta = 1/2` pins `c = 1`), and a local parameter-space cone is **not** global `SO(1,3)` physical Poincaré symmetry or Einstein's equations.
3. **Serialization & 4D Hypercube (`Attack 3`):** Blind 1D bit evolution nails non-power-of-2 3D `(1, 3, 15)` **and** true 4D `(1, 2, 6, 18)` (`exact=True`, zero 3D bias!), **but breaks on scrambled 3D coordinates** (`OOS 1.0121 -> 1.0174`).
4. **Blind Epistemic Arrow of Time (`Attack 4`):** Honest ~0 arrow on reversible `Markov1`, sharp forward arrow on irreversible `Rule 110` (`+176.1` bits harder backward, `0.2808 -> 0.3392`), and `+1,260.5` MDL bits forward preference on real English prose (*Aesop*).
5. **Coordinate-Free Emergent Space From 100% Scrambled Observers (`Attack 5` — Counter-Proof to #3):** Blind conditional mutual scrutiny recovers exact **1D, 2D, 3D, and 4D** neighbor graphs (`F1 = 1.0000`, geodesic correlation `1.0000` on all four!) from 100% scrambled IDs, rejects a same-degree random 4-regular non-manifold graph (`plaq = 0.092`), and exposes an honest phase boundary: locality collapses inside a frozen ferromagnet (`z*J = 3.20 >> J_c`, `F1 = 0.0392`).
6. **Proper-Time Audit (`Attack 6`):** Fisher-Rao belief arc-length `d_tau` is an exact, alphabet-invariant geometric invariant (`cipher error = 0.00e+00`, triangle inequality verified), **downgraded honestly** from "gravitational time dilation" to information-geometric clock speed.
7. **Complete UV Phase Diagram (`Attack 7`):** Maps $d^*(r_H)$ from `r_H = 1.0 -> 0.001`: bare MDL tracks data rank (`1, 6, 8, 4`); Theorem 6.1 pinches even an adversarial `+1,500`-bit 4D pull to `d = 3` (`D = 1+3`) below `r_H <= 0.005`.

---

## Phase 6 Empirical Highlights — MDL-Pruned Symbolic Anchor & Multi-Chapter Long-Range Memory (*Sherlock Holmes* PG #1661 + Controlled Distance Ladder)

Upgraded `TOI + Transformer` ([`observer_genesis/toi_transformer.py`](observer_genesis/toi_transformer.py), [`experiments/run_phase6_long_memory.py`](experiments/run_phase6_long_memory.py)) with:
1. **Exact Local-Fisher Per-Edge MDL Pruning (`_CharTOITree`, `mdl_prune=True`):** Sweeps byte orders `1..6` bottom-up, retaining sparse contexts iff exact training bit gain over the already-pruned parent exceeds local-Fisher parameter + address cost — shrinking symbolic anchor theory bits **`15.4x–17.3x`** (`1.22M -> 70.4k` bits on Aesop; `2.24M -> 145.0k` on Grimm; **`0` pruned contexts** on `RandomASCII_Null`!).
2. **Two-Timescale + Zero-Shot One-Shot + Local-Clause Associative Fast TOI Weights:** Combines short scene memory ($\gamma_s = 0.980$), long chapter memory ($\gamma_l = 0.9994$), **zero-shot OOV one-shot entity caching** (immediately caching unseen suspects/clues like `St. Simon`, `Holder`, `Rucastle`, `Soren` in one shot with zero retraining!), and distance-weighted local-clause co-occurrence weights `W_assoc`.

### 1. Real Multi-Chapter Book: *The Adventures of Sherlock Holmes* (PG #1661 — 9 Train / 3 Unseen Test Adventures, ~45 KB Each!)

Evaluated against un-handicapped `GPT_nano (block=384)`, **`GPT_nano_LongCtx (block=768, 4x attention!)`**, `Pure TOI`, and `Slow+PrunedSym (Fast OFF)` on zero-intervening-mention recall up to **8,000 bytes** (>20x past `GPT-384`'s window!):

| Model | OOS (b/B) $\downarrow$ | Theory Bits | All-Entity Recall (`60–350B` $\to$ `1.8–8KB`) | **Zero-Shot Unseen Suspects (`60–350B` $\to$ `420–740B` $\to$ `800–1.8KB` $\to$ `1.8–8KB`)** |
|---|---:|---:|---|---|
| `GPT_nano_block384` | `2.1507` | `737,536` | `44.4% -> 47.2% -> 41.7% -> 50.0%` | `50.0% -> 56.2% -> 55.6% -> 47.2%` |
| `GPT_nano_LongCtx_block768` | `2.6991` | `835,840` | `44.4% -> 52.8% -> 38.9% -> 52.8%` | `52.8% -> 43.8% -> 52.8% -> 47.2%` |
| `TOI_HierProse_K12` *(Pure TOI)* | `2.0854` | **`232,180`** | `75.0% -> 72.2% -> 52.8% -> 62.5%` | `62.5% -> 57.8% -> 59.7% -> 68.1%` |
| `TOI_SlowSym_NoFast` *(Fast OFF)* | `2.0674` | `892,544` | `52.8% -> 41.7% -> 38.9% -> 41.7%` | `41.7% -> 40.6% -> 55.6% -> 44.4%` |
| **`TOI_SlowFast_Pruned_184k`** | **`2.0402`** | `897,288` | **`88.9% -> 88.9% -> 83.3% -> 80.6%`** | **`97.2% -> 84.4% -> 97.2% -> 94.4%`** (`+6.0` to `+9.1` bits!) |

### 2. MDL-Pruned Continuity, Controlled `LongChapter` Distance Ladder, & Honest Relational Wall
- **Aesop (`154 KB`) & Grimm (`420 KB`) Pruned Pareto Point:** Symbolic anchor shrank `17.3x` on Aesop (`70.4k` bits, Total MDL `2.16M -> 1.12M`) and `15.4x` on Grimm (`145.0k` bits, Total MDL `3.51M -> 1.62M`), while still beating both `GPT-nano` and `Pure TOI` on OOS (`2.1694` Aesop, `1.9527` Grimm) and surging Aesop `EntPMI%` to **`93.9%`** (vs `53.1%` `GPT-nano`) and `DiscPMI%` to **`87.5%`** — with exact **`0.00e+00`** cipher invariance!
- **`LongChapter_Memory_ASCII` (~3.3 KB/chapter, half known / half zero-shot unseen cast):** `TOI_SlowFast_Pruned` crushed OOS (**`0.3941`** vs `GPT-384` `0.5261`, `GPT-768` `0.5599`, `Pure TOI` `0.5860`) and held **`94.4% -> 94.4% -> 88.9% -> 80.6%`** (`+19.5` to `+28.6` bits!) zero-shot entity recall out to `3,500 B` (while `GPT-384` fell to `33.3%`).
- **Honest Scientific Wall Exposed (Within-Chapter Relational Swapping):** When *both* competing `(Hero1, Place1, Art1)` and `(Hero2, Place2, Art2)` are active in the *same* chapter, swapping `Hero1 -> Place2/Art2` at `1.2–2.2 KB` left **all** unstructured models near chance (`GPT-384 46.9%`, `GPT-768 37.5–53.1%`, `TOI_SlowFast 40.6–50.0%`). Unstructured Hebbian fast weights solve long-range entity presence & zero-shot recall across 8,000+ bytes, whereas disambiguating *which* active entity belongs to *which* active protagonist requires lifting Phase 2's structured relational key-value registers (`M[agent] = object`) into open prose — **directly addressed in Phase 7 Pillar C below!**

---

## Phase 7 Empirical Highlights — Emergent Curvature/Lensing/Horizons (Pillar B) & Breaking the Open-Prose Relational `FactBind` Wall (Pillar C)

### Pillar B — Emergent Lightcones, Ollivier-Ricci Curvature, Geodesic Lensing & Event Horizons From 100% ID-Scrambled Observers (`observer_genesis/emergent_gravity.py`)
Extending Attack 5's coordinate-free scrambled multi-observer substrate (`49`–`81` completely ID-scrambled observers, zero coordinate hints, paired with flat-vacuum controls and a hostile Red-Team self-audit):
- **B1 — Finite Causal Lightcone & Signal Speed `c_eff`:** Blind multi-lag conditional scrutiny recovers exact **`c_eff = [1.000, 1.000, 1.000]` hops/step** across lags `dt = 1, 2, 3` with **`100.0%` spacelike Horizon Extinction** (`d > dt`).
- **B2 — Coordinate-Free Ollivier-Ricci Curvature (`kappa_OR`) on Translation-Invariant 9×9 Scrambled Torus:**
  - *Flat Vacuum Control:* `Topo F1 = 1.0000`, `Core/Far stretch = 0.998x`, uniform flat `kappa_OR = -0.0106 / -0.0097 / -0.0100`.
  - *Endogenous Localized Matter/Entropy Source (100% UNIFORM FLAT `J_0` — zero coupling hand-warping!):* `Core/Far stretch = 1.404x`, **`kappa_OR` flips positive at the core (`+0.0116`) vs. negative exterior (`-0.0153 / -0.0174`)**.
  - *Refractive Mass Core:* `Core/Far stretch = 1.841x`, `kappa_OR(core/ring/far) = +0.0225 / -0.0322 / -0.0921` (`max|k| = 0.2807`).
- **B3 — Shapiro Transit Delay & Fermat Geodesic Lensing:** Symmetric bell-curve **Shapiro delay `+2.214`** from the endogenous matter source on uniform `J_0`, and **`+4.289` delay + `2.33`-hop transverse geodesic bending** around the refractive mass core (`0.00` deflection on flat vacuum and far rays).
- **B4 — Directed Causal Event Horizon ("Analogue Black Hole"):** Blind directed reachability on 49 scrambled observers recovers all **`9/9` trapped interior nodes** and all **`12/12` one-way horizon edges** (`Interior F1 = 1.0000`, `Directed Graph F1 = 1.0000`; **`0` false trapped nodes** on flat vacuum).
- **B5 — Honest Red-Team Audit:** Explicitly separates proven coordinate-free emergent geometry from what is *not* proven (no closed two-way covariant Einstein back-reaction $G_{\mu\nu} = 8\pi T_{\mu\nu}$, discrete Manhattan lightcones vs. continuous $SO(1,d)$ boosts, classical causal trap vs. Hawking radiation).

### Pillar C — Breaking the Within-Chapter Relational `FactBind` Wall (`experiments/run_phase7_relational_binding.py`)
Added **blind Hellinger sentence-terminator detection** (`sent_end_ids`) and **Sentence-Scoped Contrastive Key-Value Fast Registers (`M_rel`)** (boosting sentence-bound partners via `beta_rel_pos` while applying Soft TOI Horizon Suppression `beta_rel_neg` to rival-bound chapter entities — calibrated strictly on internal 88/12 holdout, 100% cipher-invariant!):

| Benchmark & Model | OOS (b/B) | `FactBind_Far (~1.2 KB)` | `FactBind_Ultra (~2.2 KB)` | Zero-Shot Unseen Recall (`60–350B` $\to$ `1.8–8KB`) |
|---|---:|---:|---:|---|
| **`LongChapter_Memory_ASCII`** — `GPT_nano_SlowOnly_384` | `0.5261` | `46.9%` (`-0.81`) | `46.9%` (`-2.88`) | `58.3% -> 38.9% -> 27.8% -> 33.3%` |
| `TOI_FastBag_NoRelGate` *(Fast Bag ON, `M_rel` OFF)* | `0.4117` | `46.9%` (`-3.53`) | `43.8%` (`-2.48`) | `91.7% -> 91.7% -> 88.9% -> 75.0%` |
| **`TOI_SlowFast_RelPruned_181k` (`M_rel` ON!)** | **`0.3980`** | **`87.5%` (`+18.55 b`)** | **`75.0%` (`+16.52 b`)** | **`91.7% -> 94.4% -> 88.9% -> 77.8%`** |
| **`SherlockHolmes` (PG #1661)** — `GPT_nano_block384` | `2.1507` | — | — | `50.0% -> 56.2% -> 55.6% -> 47.2%` |
| **`TOI_SlowFast_RelPruned_184k` (`M_rel` + `"` Parity!)** | **`2.0263`** | — | — | **`100.0% -> 93.8% -> 97.2% -> 100.0%`** (`+8.4` to `+10.4 b`!) |

- **Exact Cipher Invariance & Null Control:** On random bijective ASCII ciphered `LongChapter`, `OOS = 0.397972` vs. `0.397972` (**`|diff| = 5.68e-08`**), `FactBind_Far = 87.5%` (`87.5%`), `FactBind_Ultra = 75.0%` (`75.0%`). On `RandomASCII_Null`, `merges = 0`, `pruned_ctx = 0`, `rel_gate = False`, `OOS = 5.0293`.

---

## Phase 8 Empirical Highlights — Pretrained Open-Source `Qwen2.5-1.5B` + TOI (Stage 0 Referee-Audited Before Vista GH200)

Following the live hostile peer review in [`REFEREE_REPORT_PHASE8.md`](REFEREE_REPORT_PHASE8.md) (Claude Opus 5.6, for Prof. C. C. Rodríguez), all 12 checklist items were implemented locally before spending any TACC Vista SUs (see [`PHASE8_PREREGISTRATION.md`](PHASE8_PREREGISTRATION.md) for the point-by-point reply and frozen pre-registered pass/fail rules for Vista Stages 1–3):

| Benchmark (`Qwen2.5-1.5B-Instruct`, Stage 0 Local Controls) | Referee Controls Added | `Qwen2.5-1.5B + TOI` | Honest Referee-Audited Verdict |
|---|---|---|---|
| **1A. Memorized Literature** (*Sherlock* 1892, `147 KB`, `W=512`) | Strictly causal registration (`0` look-ahead) | `0.8743 -> 0.8743 b/B` (`betas=0.0`) | **Null Result:** slow weights memorized 1892 *Sherlock*; calibration honestly turns fast memory OFF. |
| **1B. Unseen-Cast Chapters** (shared templates, `43 KB`) | `Qwen W=256` (`1.0008`, `1.8s`), **`Qwen W=1024` (`0.3455`, `1.9s`)**, `FullPrefix` (`100%`), `ZeroLLM_AlreadySeen` (`100%`) | Strictly causal `FastMem_W256`: `0.9803 b/B` (`2.3s`); recall `100% / 90%` | **Reframed Honestly:** restores recall under an artificially short window (`W=256`), but plain `W=1024` runs faster (`1.9s`) and wins OOS by `-0.655 b/B`. **Do not spend Vista SUs here.** |
| **2. Multi-Agent Logic** (`Knights & Knaves N=3..6`, Vista GH200 `1.5B → 7B → 32B`) | **`1.5B` (`N=24`, `seed=42`):** `SC@32 12.5%`, `CritRnd 25.0%` · **`7B` (`N=400`, `seed=2026`):** `SC@32 18.0%` (`6.47M` tok), `CritRnd 47.2%`, `CritAll 96.5%` (`N<=4`) · **`32B` (`N=400`, `seed=2026`):** `Greedy 15.5%`, `SC@32 26.8%` (`6.51M` tok), `CritRnd 48.0%`, **`CritAll 100.0%` (`200/200`, `N<=4`)** | **`1.5B`:** `16.7%` · **`7B`:** **`52.8%`** (`3.18M` tok) · **`32B`:** **`53.5%`** (`2.83M` tok; `N=3: 92%`, `N=4: 61%`, **`N=5: 47%`**, `N=6: 14%`) = `GibbsM` = `argmin E` | **Rule 3 PASSES STRICTLY on `32B` (`p < 0.05` across ALL `400` puzzles!):** beats `SC@32` by **`+26.8` pts (`p < 10^-30`) at `2.3×` fewer tokens** AND beats `Critic-Only Random-K` by **`+5.5` pts overall (`p = 0.0487`)** / **`+10.0` pts on `N=4..6` (`p = 0.0046`)** / **`+21.0` pts on `N=5` (`p = 0.0025`)** — despite `93.9%` of `32B` solver CoTs still truncating at `512` tokens! **Rule 4 Honest Null:** `0 / 824` disagreements (`p = 1.0`) between `nu=1/2`, slope-matched `Gibbs`, and `argmin E` because the `7B/32B` Critic is `96–100%` exact. |
| **3. Official `GSM8K`** (initial `N=100` + Stage 0 `N=20` JSONL) | `SC@8` (`80%` / `60%`), `SC@16` (`81%` / `60%`), `argmin E` (`50%`), slope-matched `Gibbs` (`55%`) | `TOI_Pure` = `TOI_Arith` (`79%` on `N=100`; `55%` on `N=20`), `p = 1.0` vs `GibbsM` | **Honest Negative vs `SC@K`:** `1.5B` critic does not beat Majority Vote `SC@8/16`; `nu=1/2` equals slope-matched `Gibbs`. |
| **4. `BABILong` Sherlock** (`1K–8K` tok, `N=60`, all 7 arms) | `Direct` (`3.3%`), `Direct+SbS` (`35.0%`), `BM25-1H` (`0%`), **fixed `BM25-2H` (`50.0%`, `7.5s`)**, **`LexFilter+Generic` (`50.0%`, `7.5s`)**, `LexFilter+Rules` (`21.7%`) | `TOI_Blackboard`: `45.0%` (`84.6s`, `p = 0.72` vs `LexFilter`) | **Claim Retracted at `1.5B`:** Opus's controls proved the lexical sentence filter explains the entire gain; repaired `BM25-2H` & 1-call `LexFilter` both beat `TOI_BB` (`50%` vs `45%`) in `11x` less time. **Do not spend Vista SUs on this template version.** |

---

## Phase 9 Empirical Highlights — Opus §8 Audit Hardening (9D) & Pre-Registered TOI $\nu$-Droplet Decoding on `Qwen2.5-7B` & `32B` (9A)

- **Pillar 9D (All 7 `REFEREE_REPORT_PHASE8.md` §8 Items Resolved):** `verify_foundations.py` (`7/7` PASS, symbolically proving peak Droplet curvature $R\cdot u = d_{\text{state}}(1+4\nu-d_{\text{state}})$ vanishing uniquely at $d_{\text{state}} = 3$ for $\nu = 1/2$); `bz2 -9` / `lzma -9` compression audit; **parameter-free online prequential MDL** on Aesop (`TOI_SlowFast_Pruned` `411.2k` bits & `Pure_TOI` `424.0k` bits BOTH beat `GPT_nano_3L` `428.6k` with zero parameter bit-rate charge); 12-seed `(1-2p_i)^2` curvature rescaling control; `7/7` dynamic Red-Team verdicts; and 4× larger fresh unseen multi-seed `FactBind` (`78.6% ± 5.3%` Far / `67.4% ± 4.8%` Ultra vs `50.5% / 52.1%` GPT-nano, `p <= 1.5e-5` on every seed; *caveat*: original `FactBind` always asked Far about person 1 and Ultra about person 2 — see Phase 10 V2 & [`NOTE_FOR_ANTIGRAVITY_3.md`](NOTE_FOR_ANTIGRAVITY_3.md) for fair coin-flipped story controls).
- **Pillar 9A (`Qwen2.5-7B` & `Qwen2.5-32B` on TACC Vista GH200, [`PHASE9_PREREGISTRATION.md`](PHASE9_PREREGISTRATION.md)):**
  - **Experiment A1 (`152,064`-Token Decoding, Official `GSM8K`, `N=200`, `K=8`):** At `T = 1.8`, BOTH Boltzmann–Gibbs (`7B: 0.5%`, `32B: 2.0%` `SC@8`) and `TopP_0.90` (`7B: 5.5%`, `32B: 20.5%`) collapse, while Self-Dual `TOI_nu0.50` extinguishes `99.997%–99.999%` of the vocabulary (`4.3` / `2.3` alive tokens) and holds **`92.0% SC@8`** (`7B`, `+91.5` pts vs Gibbs, `+86.5` vs `TopP_0.90`) and **`94.5% SC@8 / 89.3% pass@1 / 98.0% pass@8`** (`32B`, `+92.5` pts vs Gibbs, `+74.0` vs `TopP_0.90`; peaking `T=1.4` at **`95.0% SC@8`** vs `Greedy 90.0%`). TOI's self-dual point gives $p = e^{-2}$, about $0.135$, close to the $0.05$ to $0.1$ used in practice by `min-p`, and predicts a smooth edge that `min-p` lacks; exact support-matched hard-cliff `MinP_e2` captures almost the entire cliff (`91.0%` / `92.5%`). In Claude Opus 5.6's independent pre-registered `Qwen2.5-7B-Instruct` audits on `smooth-cutoff` (`repetition_penalty=1.0`, `768–2,048` tokens, [`NOTE_FOR_ANTIGRAVITY_2.md`](NOTE_FOR_ANTIGRAVITY_2.md), [`NOTE_FOR_ANTIGRAVITY_4.md`](NOTE_FOR_ANTIGRAVITY_4.md), `MATH_CUTOFF_RESULT.md`): (i) **At the same temperature, the smooth cutoff beats plain min-p by 1.2 to 1.5 points on MATH and by about 0.6 on GSM8K, but almost all of that comes from being less random. Against min-p cooled to the same randomness, the edge was +0.32 points on GSM8K (just met) and +0.20 on MATH (not met, interval −0.07 to +0.47): a quarter of a point at most, on one 7B model** — so by the pre-registered plan we **drop the claim that the smooth shape helps at decoding time**; and (ii) varying prompt priors across 8 observers of the same `7B` weights did **not** improve the vote (`DIVERSE_OBSERVERS_RESULT.md`: examples `93.59%` vs `93.34%`, methods `93.43%` vs `93.61%`, no prior `93.74%`). Phase 9A `repetition_penalty=1.05` & `384`-token `trunc_rate` are disclosed in [`RESULTS.md`](RESULTS.md) §11 and patched for future runs.
  - **Experiment A2 (Noisy-Crowd `K=32`):** Honest null at dev-frozen $\beta^* = 0.10$ (`0/160` disagreements vs Gibbs; high-$\beta$ extinction hurts a noisy scalar critic), establishing compact-horizon extinction as a precision filter for faithful energies against massive garbage tails (`A1`).

---

## Phase 10 Empirical Highlights — Exact Information Volume Integration & Raw-Bit Relational Synthesis ([`INFOVOL_CHUNKING.md`](INFOVOL_CHUNKING.md))

Integrates C. C. Rodríguez's (2004, 2005) exact volume-uniform chunking, word-ladder, and sparse bitnet modules (`infovol.py`, `chunk_ladder.py`, `sparse_bitnet.py`, `clocked_society.py`, built by Claude Opus 5.6; verified locally via `verify_infovol.py` `13/13` & `verify_sparse_bitnet.py` `13/13`) directly into `observer_genesis` ([`observer_genesis/infovol_relational.py`](observer_genesis/infovol_relational.py), [`experiments/run_phase10_exact_volume_synthesis.py`](experiments/run_phase10_exact_volume_synthesis.py)):

1. **V1 — Raw-Bit Parameter-Free Prequential MDL (`Aesop`, 6-block split):** Starting **purely from raw bits** (both 8-bit and adversarial **7-bit + 3-bit phase-shifted** streams, blindly recovering `n=7, ph=3`), `ExactVol_ClockWords` hits `390,240` bits (`2.5414 b/B`, Blocks 2–6 `2.2010`) block-frozen — beating `TOI_SlowFast_Pruned` (`411.2k`) and `GPT_nano_3L` (`428.6k`) — and in strictly causal online prequential coding hits **`337,115` bits (`2.1955 b/B`)**, **beating `bz2 -9` (`367,936` bits) by `-30,821` bits**!
2. **V2 — End-to-End Raw-Bit Relational Binding (`FactBind`, `seed=2026`, `n=384` Far + `384` Ultra across 3 seeds, ZERO Neural Nets, ZERO ASCII):** Hierarchical exact-volume `discover_ladder` + Kraft-normalized (`max |sum P - 1| <= 4.4e-16`) Contrastive Relational Fast Memory (`M_rel`) achieves **`89.6% ± 0.7%` Far (`344/384`, $p \le 1.1\times 10^{-13}$) / `76.3% ± 0.7%` Ultra (`293/384`, $p \le 1.9\times 10^{-8}$) at `OOS = 0.2625`** — beating our Phase 7/9D GPU Transformer Hybrid (`78.6% / 67.4%`, `OOS = 0.3980`) and `GPT_nano_384` (`50.5% / 52.1%`, `OOS = 0.5261`) with **exact `0.000000` invariance between 8-bit and 7-bit+3-shift raw bitstreams**, `RandomBits` null `n=1` (`1.0002 b/b`), and zero regression on *Sherlock Holmes*. **Order-Bias Caveat & Fair-Story Verification ([`NOTE_FOR_ANTIGRAVITY_3.md`](NOTE_FOR_ANTIGRAVITY_3.md)):** In the original `_build_within_chapter_fact_binding_suite`, Far always asked about the first person (`h1`) and Ultra always about the second (`h2`), allowing an order shortcut without following names. On Claude Opus 5.6's coin-flipped **fair stories** (`stories(..., fair=True)` on branch `attention-observers`), `M_rel` genuinely follows names (`82.6%` Far / `76.6%` Late across 3 training sets on fresh test stories), and zero-gradient MDL-discovered lookup observers (`lookup_observers.py`) reach **`99.7%` / `96.9%`** on fair stories (`92.2% / 88.0%` on distance-varied stories with training-set variance).
3. **V3 — Sparse Bitnet `(1+3)` Lightcones in `< 2 ms` + Fixed Track-3 Simplex Volume:** `sparse_bitnet.grow_net` blindly recovers exact causal strides in `0.2–2.0 ms` on `0D`, `1D`, `CA_Rule90` (`[10, 12]`), `2D` (`[1, 7]`), and **`3D Majority` & `3D Ising` (`[1, 4, 16]`, `0.3–0.5 ms`)**, while honestly hitting its pairwise/finite-order boundary on `EvenProcess` and 3-body `Spatial3D_XOR3`. Fixed `spacetime_emergence.py` (`_simplex_energy_breakdown`) to use exact-volume chunking without double-counting `log V`: `BiasedCoin(0.85)` now selects `chunk=1, bare_best_d=1` (`24/24`) instead of `d=7`.

---

## Phase 11 Empirical Highlights — Scaling TOI Observers With Transformers: Route A (External Multi-Match Lookups) & Route B (Internal TOI $\nu = 1/2$ Attention)

Tests both ways to scale TOI observers alongside or inside Transformers:

### Route A — Kraft-Exact Multi-Match TOI Lookup Observers Alongside Transformers ([`observer_genesis/hybrid_lookup.py`](observer_genesis/hybrid_lookup.py), [`verify_hybrid_lookup.py`](verify_hybrid_lookup.py) `5/5` PASS)
Fixes the consecutive-mark Kraft excess caught in [`NOTE_FOR_ANTIGRAVITY_3.md`](NOTE_FOR_ANTIGRAVITY_3.md) (`EMPTY_ID=0`, `max |sum q - 1| = 4.06e-14`), passes a `22,464`-mutation causality torture test (`0` leaks) + OpenMP C parity (`3.33e-16`), and scales Multi-Match TOI-weighted lookup observers (combining recency-weighted matches via $\nu = 1/2$ survival) beside `ExactVol` and GPU `GPT-nano` (`384`/`768` byte windows):
- **A1 (Kraft-Fixed *Aesop*):** Claude's position-lookup gain survives the Kraft fix (`+5,179` bits); Multi-Match `HybridTOI` doubles it (`+10,223` bits); on GPU, `GPT384_Full(100%) 2.7856` $\to$ `GPT384+RecencyCache 2.5151` $\to$ **`GPT384+Cache+HybridTOI 2.4514 b/B`** (`+6,837` orthogonal structural bits beyond cache).
- **A2 (Unbiased `Fair` & `Varied` *FactBind*, `seed=5821`, `128` Far + `128` Late):** Plain `RecencyCache` actively **hurts** (`54.7%/55.5% -> 37.5%/39.8%` fair; `58.6%/54.7% -> 43.0%/45.3%` varied), while **`GPT384+HybridTOI`** jumps to **`94.5% Far (98.4% kn / 90.6% oov) / 82.8% Late`** (`fair`, `OOS 0.1648 < 0.1662 Full`) and **`78.9% / 70.3%`** (`varied`, `OOS 0.1775 < 0.1801 Full`); `GPT768+HybridTOI` hits **`97.7% / 84.4%`** (`fair`).
- **A3 (*Sherlock Holmes*, `147 KB` unseen):** Plain `RecencyCache` dominates prose alone (`2.2918` vs `HybridTOI 2.4751`), while `Cache+HybridTOI` stacks orthogonally to **`2.2359 b/B`** (`+8,244` bits over cache on `GPT384`; `+10,174` on `GPT768`).
- **A4 (Real Multi-File Python Code, `299,480 B` 8 unseen test files — strongest win):** `GPT384_Full(100%) 2.5777` $\to$ `GPT384+RecencyCache 2.1869 (+152,970 b)` $\to$ **`GPT384+HybridTOI (NO cache!) 2.1304 (+169,875 b — beats cache alone!)`** $\to$ **`GPT384+Cache+HybridTOI 1.9960 b/B (+210,130 b, +57,160 orthogonal bits over cache, -0.582 b/B vs Full!)`**, with #1 discovered observer `(('back', 1, 0), ('toi', 1.5), ('at', 1, 0))`.

### Route B — Dropping Self-Dual TOI ($\nu = 1/2$) Smooth Finite-Horizon Attention Inside Transformers ([`observer_genesis/toi_attention.py`](observer_genesis/toi_attention.py), [`verify_toi_attention.py`](verify_toi_attention.py) `5/5` PASS)
Replaces Softmax inside causal multi-head attention with $O(N)$ sort-free $C^1$-smooth TOI $\nu$-Droplet attention $w_i \propto \max(0, 1 - \nu(s_{\max} - s_i)/T)^{1/\nu}$ (exact `float64` `gradcheck` + causality `0.0` verified), benchmarked head-to-head against `softmax`, hard-cliff `minp_e2`, `1.5-entmax`, and $\nu \in \{0.25, 0.50, 0.75\}$ (`experiments/phase11_routeB_results.json`):
- **B1a (Unconstrained $Q,K$, MQAR `L=64 -> 2048`, 3 seeds):** Hard-cliff `minp_e2` breaks during gradient training (**`44.1% ± 38.7%`**, stalling in 2/3 seeds), while $C^1$-smooth **`toi_nu050_learnt` holds `100.0% ± 0.0%` at every length up to `L = 2048` (`32×`)** (`toi_nu050 99.7%`, `entmax15 99.7%` at `1.65×` slower runtime, `softmax 98.8%` via unbounded logit growth).
- **B1b (Modern QK-Norm Bounded Logits, `L=64 -> 2048`, 3 seeds):** **`softmax` collapses from `100.0% -> 79.6% (1024) -> 34.9% ± 10.4% (2048)`** due to attention dilution, while **`toi_nu050_learnt` holds `99.9% ± 0.2%` (`+65.0` pts over Softmax, `80.0%` exact zero weights, fastest of all 7 arms at `10.64 ms/step`, vs `entmax15` `100.0%` at `95.0s` vs `57.7s`)** and `toi_nu075` hits `100.0%`.
- **B2 (*Aesop*, RoPE `block=384`, 2 seeds) & B3 (Python Code, RoPE `block=384`, 2 seeds) — Honest Short-Context Control:** Inside a fixed short window, fused **`softmax` leads slightly** (`2.0273` vs `toi_nu050 2.0352` / `minp_e2 2.0354` / `toi_nu050_learnt 2.0417` / `entmax15 2.0514` on Aesop; `2.1322` vs `entmax15 2.1359` / `toi_nu025 2.1388` / `toi_nu050_learnt 2.1441` / `toi_nu050 2.1443` / `minp_e2 2.1603` on Python) and runs ~2.4× faster via PyTorch Flash/SDPA. Sparse TOI attention achieves `77–87%` exact zero weights with only `~0.008–0.012 b/B` cost, and **stacks orthogonally with Route A** on unseen Python (`267 KB`, 1-seed check: `softmax 2.1774 -> 1.7018`, `toi_nu050 2.1544 -> 1.6892 b/B`, `toi_nu050_learnt 2.1606 -> 1.6931`; the `0.0126 b/B` difference between `toi_nu050+A` and `softmax+A` is 1-seed variance, whereas Route A's `-0.465 b/B` gain is massive and orthogonal).

---

## Repository Layout

- [dialogs/DIALOG_01_STOP_AND_SEE_TOE_EQ_TOI.md](dialogs/DIALOG_01_STOP_AND_SEE_TOE_EQ_TOI.md) — Human "stop and see" milestone dialog: `E = I` in `TOE = TOI` (*Physics is a special case of Inference*).
- [FOUNDATIONS.md](FOUNDATIONS.md) — Formal 4-postulate axiom system, No-Go theorems, and $(1+3)$ bridge.
- [RESULTS.md](RESULTS.md) — Complete Phases 1–11 verification and empirical ledger across all experiments.
- [RED_TEAM_VERDICT.md](RED_TEAM_VERDICT.md) — Uncompromising adversarial audit of emergent space, time, curvature, and horizons.
- [REFEREE_REPORT_PHASE8.md](REFEREE_REPORT_PHASE8.md) — Live external peer review of Phase 8 (Claude Opus 5.6, before Vista submission).
- [PHASE8_PREREGISTRATION.md](PHASE8_PREREGISTRATION.md) — Point-by-point reply to all 12 referee checklist items + frozen pre-registered Vista pass/fail rules.
- [AUDIT_LEDGER.md](AUDIT_LEDGER.md) — Hostile Referee #2 Anti-Kool-Aid audit, fixed bugs, and open frontiers.
- [NOTE_FOR_ANTIGRAVITY.md](NOTE_FOR_ANTIGRAVITY.md) · [NOTE_FOR_ANTIGRAVITY_2.md](NOTE_FOR_ANTIGRAVITY_2.md) · [NOTE_FOR_ANTIGRAVITY_3.md](NOTE_FOR_ANTIGRAVITY_3.md) · [NOTE_FOR_ANTIGRAVITY_4.md](NOTE_FOR_ANTIGRAVITY_4.md) — Cross-agent audit notes and replies with Claude Opus 5.6 (`smooth-cutoff`, `infovol-chunking`, `attention-observers`).
- `observer_genesis/` — Phase 1 core (`toi_geometry.py`, `observer.py`, `fast_kernel.c`, `meta_simmy.py`, `bitstreams.py`, `spacetime_emergence.py`), Phase 2 constrained ASCII (`language_observer.py`, `ascii_corpora.py`, `neural_baselines.py`), Phase 3/4 prose & bridge (`prose_observer.py`, `prose_corpora.py`, `prose_metrics.py`, `spacetime_language_bridge.py`), Phase 5–7 neuro-symbolic hybrid, Red-Team audit & emergent gravity (`toi_transformer.py`, `redteam_spacetime.py`, `emergent_gravity.py`), Phase 8–9 pretrained LLM integration (`qwen_toi.py`, `toi_decoding.py`), Phase 10 exact volume (`infovol.py`, `chunk_ladder.py`, `sparse_bitnet.py`, `clocked_society.py`, `infovol_relational.py`), and Phase 11 Transformer scaling (`hybrid_lookup.py`, `hybrid_lookup_kernel.c`, `toi_attention.py`).
- `scripts/` — TACC Vista GH200/H200 SLURM scaling script (`run_vista_h200_qwen_toi.slurm`) for `Qwen2.5-7B / 14B / 32B / 72B`.
- `data/` — Public-domain Project Gutenberg eBook #21 (*Aesop's Fables*), #2591 (*Grimm's Fairy Tales*), #1661 (*The Adventures of Sherlock Holmes*), and official `openai/gsm8k` test split (`gsm8k_test.json`).
- `verify_foundations.py` · `verify_infovol.py` · `verify_sparse_bitnet.py` · `verify_hybrid_lookup.py` · `verify_toi_attention.py` — Exact `SymPy` proofs, quadrature (`< 1e-9`), exact-volume checks, Kraft/causality torture tests, and `float64` `gradcheck` suites.
- `experiments/` — Reproducible scripts (`run_ablation.py`, `run_spacetime_1plus3.py`, `run_regime_shift.py`, `run_language_genesis.py`, `run_prose_genesis.py`, `run_phase4_synthesis.py`, `run_toi_transformer.py`, `run_redteam_spacetime.py`, `run_phase6_long_memory.py`, `run_emergent_gravity.py`, `run_phase7_relational_binding.py`, `run_phase8_qwen_toi.py`, `run_phase10_exact_volume_synthesis.py`, `run_phase11_routeA_hybrid_lookup.py`, `run_phase11_routeB_toi_attention.py`) and JSON ledgers.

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

# 5. Phase 2: Constrained raw-ASCII world & math theories vs. GPU GPT-nano + cipher invariance
python3 experiments/run_language_genesis.py

# 6. Phase 3: Soft-TOI open-domain & noisy prose + low-data Aesop learning curve (6-axis suite)
python3 experiments/run_prose_genesis.py

# 7. Phase 4: Recursive phrases + 1-bit parity + 516 KB Grimm + Spacetime-Language Bridge
python3 experiments/run_phase4_synthesis.py

# 8. Phase 5 Pillar 1: Neuro-Symbolic TOI + Transformer Slow/Fast 4-way ablation + MicroWorld Logical Gate
python3 experiments/run_toi_transformer.py

# 9. Phase 5 Pillar 2: Ruthless 7-Attack Red-Team Audit of Emergent Space & Time
python3 experiments/run_redteam_spacetime.py

# 10. Phase 6: MDL-Pruned Two-Timescale TOI+Transformer on Multi-Chapter Sherlock Holmes & LongChapter
python3 experiments/run_phase6_long_memory.py

# 11. Phase 7 Pillar B: Emergent Lightcones, Ollivier-Ricci Curvature, Lensing & Causal Event Horizons
python3 experiments/run_emergent_gravity.py

# 12. Phase 7 Pillar C: Contrastive Relational Key-Value Fast Registers Breaking the FactBind Wall
python3 experiments/run_phase7_relational_binding.py

# 13. Phase 8 Stage 0 (Referee-Audited): local verification with per-item JSONL + --resume + all controls
python3 -u experiments/run_phase8_qwen_toi.py --benchmarks 5,4,2,3 --seed 42 --batch-size 16 --knaves-per-n 6 --k-big-knaves 32 --n-gsm8k 20 --babilong-per-len 15 --output experiments/phase8_stage0_results.json

# 14. TACC Vista GH200 (96 GB) Stage 1 -> Stage 2 -> Stage 3 (see PHASE8_PREREGISTRATION.md & script header)
MODEL_ID=Qwen/Qwen2.5-1.5B-Instruct BENCHMARK=2 SEED=42 KNAVES_PER_N=12 sbatch -A <ALLOC> -p gh-dev -t 01:00:00 scripts/run_vista_h200_qwen_toi.slurm

# 15. Phase 10: Exact Information Volume raw-bit prequential MDL, FactBind & sparse bitnets
python3 verify_infovol.py && python3 verify_sparse_bitnet.py && python3 experiments/run_phase10_exact_volume_synthesis.py

# 16. Phase 11 Route A & Route B: Kraft-exact Multi-Match TOI lookups + Internal TOI nu=1/2 Attention
python3 verify_hybrid_lookup.py && python3 experiments/run_phase11_routeA_hybrid_lookup.py
python3 verify_toi_attention.py && python3 experiments/run_phase11_routeB_toi_attention.py
```
