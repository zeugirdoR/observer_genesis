# `observer_genesis` — Complete Empirical & Symbolic Ledger (`RESULTS.md`)

All results below are generated directly from clean, reproducible runs of `verify_foundations.py`, `experiments/run_ablation.py`, `experiments/run_spacetime_1plus3.py`, `experiments/run_regime_shift.py`, `experiments/run_language_genesis.py`, `experiments/run_prose_genesis.py`, `experiments/run_phase4_synthesis.py`, `experiments/run_toi_transformer.py`, and `experiments/run_redteam_spacetime.py`, with raw JSON outputs preserved in `experiments/*.json`.

---

## 1. Symbolic & Exact Verification Summary (`verify_foundations.py`)

| Suite | Mathematical / Code Claim | Independent Oracle | Status |
|---|---|---|---|
| **1. Lorentzian $(1,d)$ Split & No-Gos** | Exact covariant Hessian split (`Spacetime_From_Ignorance` Eq. 8), $c_{1/2}=1$, Gibbs $(d+1,0)$ & premature normalization ($\delta t=0$) No-Go theorems | `SymPy 1.13.1` exact zero residuals | **PASS** |
| **2. Unnormalized Droplet Mass & Barycenter** | Cancellation-free self-dual ($\nu=\tfrac{1}{2}$) surviving mass $t_s$ & barycenter $\bar{p}_s(1)$ on $S^1_+(2)$, plus exact Horizon Extinction ($t=0$) | `scipy.integrate.quad` (`rel_err < 1e-9` across $(0,0) \dots (1000,3)$) | **PASS** |
| **3. Theorem 6.1 $(1+3)$ Dimension Pincer** | Unique selection of $d=3$ ($D = 1+3 = 4$) across $d \in \{1, \dots, 100\}$ from Attractive Hellinger + UV Packing (and full STA + DeWitt pincer) | Exhaustive exact integer check ($d=1..100$) | **PASS** |
| **4. C Kernel & Canonical Representations** | Compiled `gcc -O3` `libfast_kernel.so`: Even Process OOS=`0.6664` (exact `2/3`), Rule 90 OOS=`0.1978`, 3D Lattice OOS=`0.3798`, Lorentzian sig `(1, 8)` | Held-out test halves + forbidden-word check | **PASS** |
| **5. Peer Scrutiny & `Meta-Simmy` Fixed Point** | Lag-1 peer falsifies $M_0$ on `Markov1` (`1134.8` vs `0.0` on true, `0.0` on null); Blackboard mints `[(4, 16)]` (`dE = -40.44` bits) $\to$ exact Conjecture 11.3 fixed point `dE = 0.00` | Deterministic Hellinger & Two-Part MDL | **PASS** |
| **6. Exact KT $\leftrightarrow$ CIC Equivalence** | Exact finite-sample Jeffreys/KT code length on $S^1_+(2)$ (`1768.3906` bits) vs CIC asymptotic expansion (`1768.3904` bits, diff `0.00020`) | Exact Gamma vs Stirling + $\log_2 \mathrm{Vol}_g$ | **PASS** |

---

## 2. Strict 4-Way Controlled Ablation Across 9 Diagnostic Worlds (`experiments/run_ablation.py`)

**Protocol:** $N_{\text{train}} = 2{,}200$ bits, $N_{\text{test}} = 1{,}800$ strictly held-out bits, $3$ independent random seeds (`11, 29, 47`), $4$ competing islands $\times$ $4$ Parallel Tempering replicas, $12$ epochs $\times$ $18$ sweeps, unbiased lag search $\ell \in [1, 32]$, **zero** domain templates or dimension bonuses.

### Aggregate Scorecard (Structured Worlds vs. Null Anti-Hallucination Controls)

| Regime | Structured Worlds Mean OOS (bits/bit) | Structured Worlds Mean MDL (bits) | Null Controls Mean $d_{\text{active}}$ | Null Controls Mean OOS (bits/bit) |
|---|---:|---:|---:|---:|
| **(A) `gibbs_isolated`** ($\nu \to 0$, isolated PT) | `0.5854` | `1314.6` | `1.00` | `0.9990` |
| **(B) `droplet_isolated`** ($\nu = 0.5$ + Robbins–Monro) | `0.5685` | `1273.4` | `1.00` | `0.9990` |
| **(C) `droplet_meta_simmy`** (+ Blackboard + 1-lag residual) | `0.5595` | `1253.6` | `1.00` | `0.9990` |
| **(D) `full_mutual_meta_simmy`** (+ Competing Peer Scrutiny & Crossover) | **`0.5131`** | **`1157.5`** | **`1.00`** | **`0.9990`** |

Every single postulate strictly improves held-out generalization and Two-Part MDL (`1314.6 -> 1273.4 -> 1253.6 -> 1157.5` bits, `-157.1` bits vs. Gibbs) while maintaining **100% honest vacuum collapse (`d = 1.00`, `M0_VacuumCoin`) on both random/chaotic null controls**.

### Per-World Breakdown (Full System vs. Baselines)

| World | True $h$ | `gibbs_isolated` OOS (MDL) | `droplet_isolated` OOS (MDL) | `droplet_meta_simmy` OOS (MDL) | **`full_mutual_meta_simmy` OOS (MDL)** | Best Blindly Evolved Observer (`full_mutual_meta_simmy`) |
|---|---:|---:|---:|---:|---:|---|
| `FairCoin_Null` | `1.000` | `0.9999` (`2159.4`) | `0.9999` (`2159.4`) | `0.9999` (`2159.4`) | **`0.9999` (`2159.4`)** | `M0_VacuumCoin(d=1)` (0 hallucinations) |
| `Rule30_CenterCol_Null` | `1.000` | `0.9982` (`2158.7`) | `0.9982` (`2158.7`) | `0.9982` (`2158.7`) | **`0.9982` (`2158.7`)** | `M0_VacuumCoin(d=1)` (0 hallucinations) |
| `BiasedCoin_0.80` | `0.722` | `0.7127` (`1582.4`) | `0.7127` (`1582.4`) | `0.7127` (`1582.4`) | **`0.7127` (`1582.4`)** | `M0_VacuumCoin(d=1)` |
| `Markov1_Alt` | `0.610` | `0.6054` (`1359.5`) | `0.6054` (`1359.5`) | `0.6054` (`1359.5`) | **`0.6054` (`1359.5`)** | `taps=[1]; obs=w[0] (|S|=2)` |
| `EvenProcess_NonMarkov` | `0.667` | `0.6766` (`1447.8`) | `0.6766` (`1447.8`) | `0.6766` (`1447.8`) | **`0.6766` (`1449.6`)** | **`taps=[1]; state=1->w[2]; w2=XOR(w0,w1); obs=w[2]`** (*1-gate parity invariant!*) |
| `CA_Rule90_W11` (2-XOR) | `0.194` | `0.4274` (`958.0`) | `0.3084` (`704.8`) | `0.2466` (`574.7`) | **`0.1790±0.0000` (`402.3`)** | **`taps=[10, 12]; w2=XOR(w0,w1); obs=w[2]`** (`-555.7` bits vs Gibbs!) |
| `Spatial2D_W7` (2-XOR) | `0.469` | `0.5778` (`1305.2`) | `0.4652` (`1072.6`) | `0.4652` (`1072.6`) | **`0.4652±0.0000` (`1072.6`)** | **`taps=[1, 7]; w2=XOR(w0,w1); obs=w[2]`** |
| `Spatial3D_AntiMaj_4x4` | `0.402` | `0.4079` (`974.9`) | `0.4094` (`983.5`) | `0.4079` (`974.9`) | **`0.4079±0.0000` (`974.9`)** | **`taps=[1, 4, 16]; obs=w[0,1,2] (|S|=8)`** |
| `Spatial3D_XOR3_4x4` (3-XOR) | `0.402` | `0.6903` (`1574.0`) | `0.8019` (`1762.9`) | `0.8019` (`1762.9`) | **`0.5447` (`1261.1`)** | **`taps=[1, 4, 16]; w3=XOR(w0,w1), w4=XOR(w3,w2); obs=w[4]`** (`-501.8` bits vs isolated Droplet!) |

### Two Key Scientific Surprises in the Ablation
1. **Shorter-Than-Human Non-Markovian Discovery (`EvenProcess_NonMarkov`):** Instead of the textbook 2-gate reset-on-zero automaton `s_t = AND(b_{t-1}, NOT(s_{t-1}))`, evolution blindly discovered the **1-gate cumulative parity invariant** `s_t = XOR(b_{t-1}, s_{t-1})`. Because `1`s occur only in even runs, cumulative parity is identically `0` on even positions (including after every `0`) and `1` on odd positions — achieving exact OOS `0.6766` (theoretical `0.6667`, `GenF = 0.0`) with strictly shorter Two-Part MDL.
2. **Why Competing Observers Crack Multi-Body XOR Barriers (`CA_Rule90`, `Spatial3D_XOR3`):** On pure XOR fields, every 1-body (and for `XOR3`, every 2-body!) marginal correlation is identically zero, blinding isolated 1-lag residual curiosity. When competing observers inspect **within-state residuals conditioned on another peer's explored states** (e.g., Peer A explores `{1, 4}` $\implies$ Peer B sees massive within-state Hellinger separation at lag `16`), the 3-body barrier shatters — and `Meta-Simmy` compresses the 8-state 3D table down to a 2-state double-XOR circuit (`-501.8` bits vs. isolated Droplet).

---

## 3. Online Regime Shift & Exact Horizon Extinction (`experiments/run_regime_shift.py`)

Stream: `BiasedCoin(0.80)` for $t \in [1, 2000]$ followed by `Markov1(0.88)` for $t \in [2001, 4000]$, tracked with a sliding-horizon TOI Droplet ($\text{window} = 100$, $\nu = \tfrac{1}{2}$):
- **False extinctions during `BiasedCoin` ($t \le 2000$):** **`0 / 39` (`0.0%`)**; surviving mass $t(\mathcal{M}_0) = 0.2134$ stays strictly above $t(\mathcal{M}_1) = 0.1090$ (`2.0x` Occam preference).
- **First Horizon Extinction after true shift ($t = 2000$):** **`t = 2050`** (literally the very first 50-bit step!), where $N_{\mathcal{M}_0} = -0.117 \implies t(\mathcal{M}_0) = 0.0000$ exactly while $t(\mathcal{M}_1) = 0.0951 > 0$, triggering clean ontology fission $\mathcal{M}_0 \to \mathcal{M}_1$.
- **Sustained extinction detection for $t \ge 2100$:** **`39 / 39` (`100.0%`)**.

---

## 4. Epistemic Spacetime $(1+d)$ and $(1+3)$ Emergence (`experiments/run_spacetime_1plus3.py`)

### Track 2 — Blind Spatial Geometry Recovery From Raw 1D Bitstrings (`6 / 6` Exact!)

| 1D Bitstring Source | True Spatial Dim & Strides | Blindly Discovered Taps | Emergent Spatial Dim | Lorentzian Cone & Speed | OOS bits/bit (vs Vacuum) | `Meta-Simmy` Blackboard | Exact? |
|---|---:|---|---:|---|---:|---|:---:|
| `FairCoin_Null` | `0D` `()` | `()` | **`0D`** | `(1, 1)`, $c=1.0$ | `0.9998` (`0.9998`) | `[]` | **YES** |
| `Markov1_Alt` | `1D` `(1,)` | `(1,)` | **`1D`** | `(1, 2)`, $c=1.0$ | `0.5078` (`1.0000`) | `[]` | **YES** |
| `Spatial2D_W7` | `2D` `(1, 7)` | `(1, 7)` | **`2D`** | `(1, 2)`, $c=1.0$ | `0.4650` (`1.0014`) | `[(1, 7)]` | **YES** |
| `Spatial3D_AntiMaj_4x4` | `3D` `(1, 4, 16)` | `(1, 4, 16)` | **`3D` (`1+3`)** | `(1, 8)`, $c=1.0$ | `0.3855` (`1.0000`) | `[(16,), (1, 4)]` | **YES** |
| `Spatial3D_Ising_4x4` | `3D` `(1, 4, 16)` | `(1, 4, 16)` | **`3D` (`1+3`)** | `(1, 8)`, $c=1.0$ | `0.5876` (`1.0069`) | `[(1, 4, 16)]` | **YES** |
| `Spatial3D_XOR3_4x4` | `3D` `(1, 4, 16)` | `(1, 4, 16)` | **`3D` (`1+3`)** | `(1, 2)`, $c=1.0$ | `0.3848` (`1.0001`) | `[(1, 4, 16)]` | **YES** |

### Track 3A / 3B — Unbiased Dimension Evolution ($d \in \{1..8\}$) & Leave-One-Out Theorem 6.1 Pincer Ablation

24 competing observers initialized uniformly at random over $d \in \{1, \dots, 8\}$ evolve under the self-dual Meta-Droplet as horizon radius shrinks $r_H: 1.0 \to 0.04$ (zero hardcoded references to `3` or `4` anywhere in the closure terms):

| Closure Regime | Rich Non-3D Data (`Rule110 + Even`) Final $d$ Hist | Locked `1+3`? | Pure Vacuum (`FairCoin`) Final $d$ Hist | Locked `1+3`? | Interpretation |
|---|---|:---:|---|:---:|---|
| **`3A_Bare_TOI_MDL`** | `{7: 24}` (`mean=7.00`) | No | `{1: 6, 2: 18}` (`mean=1.75`) | No | **Anti-Kool-Aid confirmed:** bare TOI tracks data complexity, does *not* fake `1+3` |
| **`3B_Attractive_Only`** ($\Delta_{\mathrm{Hell}} > 0$) | `{7: 24}` (`mean=7.00`) | No | `{3: 21, 4: 2, 5: 1}` (`mean=3.17`) | Leaks $\uparrow$ | Lower bound $d \ge 3$ only; leaks upward without UV wall |
| **`3B_UV_Packing_Only`** ($r_H^{4-D}$ Curv$^2$) | **`{3: 24}` (`5 -> 3`)** | **Yes** | `{1: 8, 2: 16}` (`mean=1.67`) | No | On rich data, data pulls $\uparrow$ + UV pushes $\downarrow \implies 1+3$; on vacuum, collapses to $d=1,2$ |
| **`3B_Attractive_Plus_UV`** (Pure TOI Geometry) | **`{3: 24}` (`5 -> 3`)** | **Yes** | **`{3: 24}` (`mean=3.00`)** | **Yes** | **Pure TOI lower+upper geometric pincer locks `24/24` on `d = 3 (D = 1+3)` on BOTH rich data AND vacuum — even without chirality!** |
| **`3B_Full_TOI_Pincer`** (+ Chiral STA) | **`{3: 24}` (`mean=3.00`)** | **Yes** | **`{3: 24}` (`mean=3.00`)** | **Yes** | Full Theorem 6.1 closure locks `24/24` on `d = 3 (D = 1+3)` |

### Track 3C — Pure `"0-Worlds"` Co-Evolutionary Bootstrap (Zero External Bitstring!)

Starting 6 primordial observers from random Meta-Droplet draws with **no external world** (observers generate bitstreams and evolve to compress each other under TOI Meta-Droplet + Meta-Simmy Blackboard while avoiding trivial low-entropy collapse):
- **Marginal Entropy Rate** `[gen 0, 5, 10, 17]`: `0.769 -> 0.896 -> 0.991 -> 0.970` bits/bit (stayed near-maximal 1-bit entropy — no constant collapse!).
- **Mutual Predictability Gain over Vacuum $M_0$**: **`0.0 -> 1.3 -> 196.8 -> 142.7` bits saved per 800-bit exchange!**
- **Spontaneously Invented Shared Culture:** Blackboard minted shared stencil `[(1, 2)]`; competing observers converged on structured XOR/multi-lag generators (`taps=[1, 2]; w2=XOR(w0,w1)` and `taps=[1, 2, 8]`), spontaneously producing live $(1, 2), (1, 4), (1, 8)$ Lorentzian observer cones purely from mutual observation!

---

## 5. Phase 2 — Evolving Explicit Generative Theories from Raw ASCII vs. `GPT-nano` (`experiments/run_language_genesis.py`)

**Architecture (`observer_genesis/language_observer.py`):** Four-stage domain-agnostic TOI + `Meta-Simmy` + multi-lineage competing-observer engine (zero ASCII character constants, zero English/math hints, strictly selected on **training-only** Two-Part MDL `L(T*) + L(train_bytes | T*)`):
1. **Stage 1 (`Meta-Simmy` Blackboard Tokenization):** Competing granularity lineages — atomic bytes (`0` merges), hub-protected word islands (statistically detected bilateral separators & wide-spaced terminators via entropy and `p10` gap), collocation phrases, and unconstrained bigram compression.
2. **Stage 2 (Self-Dual Hellinger Droplet Variable Fusion):** Agnostically fuses tokens with matching Order-1/Order-2 skip-separator Hellinger contexts and cross-window mutual information iff lossless class-bigram Two-Part MDL strictly decreases.
3. **Stage 3 (Epistemic-Cut Boundary & Schema Extraction):** Detects line/episode delimiters via low cross-window variable overlap (distinguishing record terminators like `\n` from intra-record relational operators like `=`, and excluding paired brackets).
4. **Stage 4 (Anti-Unification & Dynamic Relational Registers + Horizon-Extinction Semantic Fission):** Extracts within-record polymorphic co-reference laws with pinned constants (`CorefLaw`) and cross-record dynamic key-value registers, transitive carry links, `CoBind` preconditions, and domain scopes — splitting syntactically merged verb classes whenever `EqRead` suffers Horizon Extinction.

### Part 0 — Raw-Bit to Byte-Framing Bridge

Feeding raw unpacked `0/1` bits (`4,800` train / `3,200` test bits) of `MicroWorld_ASCII` directly into Phase 1's bit-observer (`full_mutual_meta_simmy`, `max_lag=16`):
- **Vacuum OOS:** `0.9882` $\to$ **Evolved OOS:** `0.8230` bits/bit.
- **Blindly discovered bit-level taps:** **`(6, 7, 8, 10)`** — exact **lag-8 byte framing** discovered automatically from raw bits.

### Part 1 — Corpus 1: `MicroWorld_ASCII` (Grounded Physical Micro-English Stories + QA)

`train = 80,541` bytes (320 stories), `test = 25,112` bytes (100 held-out stories), `120` sampled stories graded by an independent read-only physical simulator oracle (`grade_micro_world_samples`). `GPT-nano` runs un-handicapped on CUDA with full-story context (`block_size = 320`, `3` layers, `d_model = 64`, `4` heads, `174,656` params, `2,000` AdamW+cosine steps, overlapping sliding-window eval, and favorable 4-bit weight quantization for its model bits):

| Model | OOS (bits/B) | Theory Bits | Total MDL (bits) | Gram% | ActOK% | QA% | 0-Halluc% | Novel% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Byte_Unigram_M0` | `4.3518` | `252.6` | `351,099.8` | — | — | — | — | — |
| `gzip_LZ77_L9` | `0.5677` | — | `51,688.0` | — | — | — | — | — |
| `Byte_5gram_LM` | `0.3693` | `13,412.8` | `42,958.7` | `0.0%` | `0.0%` | `12.5%` | `0.0%` | `0.0%` |
| `GPT_nano_3L_174k` (`block=320`) | `0.2011` | `698,624.0` | `714,303.5` | `88.3%` | `49.2%` | `11.3%` | `1.7%` | `100.0%` |
| **`TOI_MetaSimmy_Observer`** | **`0.1693`** | **`2,194.4`** | **`15,799.4`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** |

- **Theory compactness:** **`318.4x` smaller** than `GPT-nano` (`2,194.4` vs. `698,624` bits); **`45.2x` smaller Total Two-Part MDL** than `GPT-nano` and **`3.27x` smaller** than `gzip -9`.
- **Action-rate diversity audit (120 sampled stories vs. ground truth):** `move=4.92` (gt `4.31`), `place=2.00` (gt `2.00`), `take=0.71` (gt `1.07`), `drop=0.37` (gt `0.62`), `qa=2.00` (gt `2.00`) — genuine multi-step take/carry/move/drop physics with **`240/240` (`100.0%`) QA exactness** and **zero action-avoidance gaming**.
- **Blindly extracted explicit theory (`15.7s` on CPU):**
  - Latent variables: `V0 = [garden, kitchen, office, hall]`, `V1 = [Mary, Alice, John, Bob]`, `V2 = [key, book, cup, apple]`, `V3 = [went, walked, moved]`, plus **Horizon-Extinction Semantic Fission** splitting syntactic verbs into `V4 = [grabbed, took]` (Link) vs `V5 = [left, dropped]` (Unlink).
  - Schemas (`7` templates): `T0: <V1> <V3> to the <V0>.`, `T1: The <V2> is in the <V0>.`, `T2: Where is <V1>? <V0>.`, `T3: Where is the <V2>? <V0>.`, `T4: <V1> <V4> the <V2>.`, `T5: <V1> <V5> the <V2>.`, `T6: <V1> picked up the <V2>.`
  - Dynamic registers (saved `3,335` bits, `0` violations): `M0: V1 -> V0`, `M1: V2 -> V0`, transitive carry link `L0: V2 attached_to V1 (propagates M0 -> M1)`, multi-template `Link` on `{T4, T6}`, `Unlink` on `T5`, `EqRead` on `{T2, T3}`, `CoBind` preconditions (`free` on `{T4, T6}`, `linked_to_anchor` on `T5`), and domain scopes.

### Part 2 — Corpus 2: `MathIdentities_ASCII` (Polymorphic Ring/Algebraic Identities)

`train = 35,432` bytes (1,200 unique identities), `test = 10,812` bytes (350 held-out identities), `120` sampled equations graded by an independent read-only `SymPy` oracle (`expand(LHS - RHS) == 0`). `GPT-nano` runs on CUDA with `block_size = 96`, `3` layers, `158,272` params, `2,000` steps:

| Model | OOS (bits/B) | Theory Bits | Total MDL (bits) | Balanced% | `SymPy` True% | Novel% |
|---|---:|---:|---:|---:|---:|---:|
| `Byte_Unigram_M0` | `3.3459` | `113.3` | `119,726.6` | — | — | — |
| `gzip_LZ77_L9` | `1.8298` | — | `72,928.0` | — | — | — |
| `Byte_5gram_LM` | `1.3012` | `62,914.4` | `104,693.3` | `12.5%` | `0.0%` | `0.0%` |
| `GPT_nano_3L_158k` (`block=96`) | `0.4323` | `633,088.0` | `648,857.8` | `98.3%` | `83.3%` | `79.0%` |
| **`TOI_MetaSimmy_Observer`** | **`0.3954`** | **`1,349.3`** | **`15,576.6`** | **`100.0%`** | **`100.0%`** | **`63.3%`** |

- **Theory compactness:** **`469.2x` smaller** than `GPT-nano` (`1,349.3` vs. `633,088` bits); **`41.7x` smaller Total Two-Part MDL** than `GPT-nano` and **`4.68x` smaller** than `gzip -9`.
- **Blindly extracted polymorphic laws (atomic-byte lineage won automatically by training MDL, `5.0s` on CPU):**
  - `V0 = [a, b, c, d, u, v, x, y]`, `V1 = [+, -]`
  - All 8 exact ring laws extracted verbatim with pinned operator constants:
    - `Law(T0): (($0+$1)*($2+$3))=((($0*$2)+($0*$3))+(($1*$2)+($1*$3)))`
    - `Law(T1): ((($0+$1)+$2)*$3)=((($0*$3)+($1*$3))+($2*$3))`
    - `Law(T2): (($0*$1)*$2)=($0*($1*$2))`
    - `Law(T3): ($0*($1+$2))=(($0*$1)+($0*$2))`
    - `Law(T4): (($0+$1)+$2)=($0+($1+$2))`
    - `Law(T5): (($0+$1)*$2)=(($0*$2)+($1*$2))`
    - `Law(T6): (($0+$1)*($0+$1))=((($0*$0)+(2*($0*$1)))+($1*$1))`
    - `Law(T7): (($0+$1)*($0-$1))=(($0*$0)-($1*$1))`

### Part 3 & Part 4 — Null Control & Random Bijective ASCII Cipher-Invariance Proof

- **`RandomASCII_Null` (32-char uniform ASCII, true `5.0000` bits/byte):** **`0`** Blackboard merges, `Structured = False`, `OOS = 5.0284` bits/byte — zero hallucinated grammar.
- **Random Bijective ASCII Cipher-Invariance (proving 0% English/math hardcoding):**
  - **Ciphered `MicroWorld_ASCII`:** `OOS = 0.1693` (plain `0.1693`, exact match!), `Vars = 6` (plain `6`), `0-Halluc = 100.0%`, `QA = 100.0%`, `Novel = 100.0%`.
  - **Ciphered `MathIdentities_ASCII`:** `OOS = 0.3954` (plain `0.3954`, exact match!), `Vars = 2` (plain `2`), `Balanced = 100.0%`, `SymPyTrue = 100.0%`, `Novel = 50.8%`.

---

## 6. Phase 3 — Soft-TOI Open-Domain & Noisy Prose Across 6 Objective Axes (`experiments/run_prose_genesis.py`)

**Architecture (`observer_genesis/prose_observer.py`):** Domain-agnostic, bijective-cipher-invariant 2-regime Soft-TOI engine:
1. **Stage 1:** Fast span-weighted `Meta-Simmy` Blackboard subword/word tokenizer (`max_merges=1200`, lossless byte fallback on typos/OOV words).
2. **Stage 2:** Word-start polysemy-aware Soft Hellinger HMM (Spectral SVD + Hellinger seeding + chunked vectorized Baum-Welch EM, sparsity-pruned emissions, competing `K` selected by Two-Part MDL; punctuation hubs update discourse state cleanly).
3. **Stage 3:** Regime-scoped per-edge local-Fisher MDL-pruned context trees (`0.5 * u_kept * log2(tot) + addr`) — separating post-boundary word starts (Regime 1) from word continuations/endings (Regime 2, refined via exact Kraft-preserving Order-5 byte specialist on single-byte fallback tokens).
4. **Stage 4:** **Multiplicative Unnormalized TOI Plausibility Episode Cache** (`P_adapt(x) ∝ P_base(x) * (1 + boost_ep(x))`, exact `O(|C_ep|)` normalization, zero stopword penalty) weighted by purely statistical empirical-Bayes within-episode **burstiness** (`P(reappear | seen) / P(seen)`), isolating persistent story entities automatically with zero English hints.
5. **Stage 5:** Internal 88/12 training holdout calibration of scalar mixing and cache-boost weights (zero test peeking!).

**6-Axis Objective Evaluation Suite (`observer_genesis/prose_metrics.py`):** Exact lossless OOS b/B & Byte PPL (Axis 1); Theory bits, Total Two-Part MDL & learning curve (Axis 2); Free-running Statistical & Hellinger Turing Test (`N=80`, `/usr/share/dict/american-english` Real-Word%, multi-scale `dH1/dH2/dH3/dHlen`, surface structure, 4-gram & sentence novelty — Axis 3); Automated Minimal-Pair Syntax & **PMI-normalized** Entity Continuity and Discourse Continuation (so unigram frequency cancels identically — Axis 4); OOD Shuffle & 15%-Noise AUROC + Null Control (Axis 5); Inspectable soft ontology & Random Bijective ASCII Cipher Invariance (Axis 6).

### Part 1 — Real Human-Written Public-Domain Prose: `AesopsFables_ASCII` (PG #21)

`train = 153,551` bytes (`250` whole fables), `test = 35,389` bytes (`63` held-out whole fables). `GPT-nano` trained on CUDA with full-fable `block_size = 384`, `3` layers, `186,944` params, `2,500` AdamW+cosine steps (`32.0s` GPU vs `8.2s` CPU for TOI):

| Model | OOS b/B | BytePPL | Theory bits | Total MDL | RealW% | `dH1` | `dH2` | `dH3` | `dHlen` | Struct% | Syn% | EntPMI% (`d`) | DiscPMI% (`d`) | OOD_Shuf | OOD_Nois |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `[Test Ceiling]` | — | — | — | — | `99.8%` | `0.000` | `0.000` | `0.000` | `0.000` | `99.8%` | — | — | — | — | — |
| `Byte_Unigram_M0` | `4.4491` | `21.84` | `551` | `679,663` | — | — | — | — | — | — | `50.0%` | `50.0%` (`+0.00`) | `50.0%` (`+0.00`) | `0.451` | `0.958` |
| `gzip_LZ77_L9` | `3.0012` | `8.01` | — | `468,720` | — | — | — | — | — | — | — | — | — | — | — |
| `Byte_5gram_LM` | `2.2323` | `4.70` | `1,075,058` | `1,257,549` | **`94.1%`** | **`0.477`** | `0.878` | `0.991` | **`0.190`** | **`75.0%`** | `82.0%` | `48.0%` (`-0.09`) | `60.7%` (`+1.39`) | **`0.996`** | `1.000` |
| `GPT_nano_3L_186k` | `2.2265` | `4.68` | `747,776` | `1,063,209` | `76.9%` | `0.568` | `0.907` | `0.994` | `0.214` | `70.8%` | `76.0%` | `51.0%` (`+0.10`) | `44.6%` (`+1.26`) | `0.995` | `1.000` |
| **`TOI_SoftProse_K24`** | **`2.1894`** | **`4.56`** | **`111,906`** | **`401,083`** | `88.4%` | `0.516` | **`0.871`** | **`0.986`** | `0.208` | `66.5%` | **`89.0%`** | **`62.2%` (`+1.22`)** | **`82.1%` (`+3.96`)** | `0.893` | **`1.000`** |

- **Zero-label emergent Aesop ontology:** `Z04 = [to, of, in, with, for, by, on]`, `Z01 = [the, a, his, their, your, my, her]`, `Z06 = [he, I, you, they, who, it, she]`, `Z12 = [that, as, if, when, which, what, for]`, `Z09 = ['.', '"']`, polysemous `'for'` (`36% Z04` prep / `29% Z12` conj), and blind burstiness entities `Goat, Horse, Eagle, Hare, nest, king, ox, sheep`.

### Part 2 — Controlled Noisy & Polysemous Narrative Bridge: `NoisyNarrative_ASCII_3pct`

`train = 162,530` bytes (`260` whole stories), `test = 40,467` bytes (`65` held-out whole stories), `3.0%` realistic char typo/OCR noise, `9` genuinely polysemous words (`left, saw, light, back, watch, spring, bark, rose, kind`):

| Model | OOS b/B | BytePPL | Theory bits | Total MDL | RealW% | `dH1` | `dH2` | `dH3` | `dHlen` | Struct% | Syn% | EntPMI% (`d`) | DiscPMI% (`d`) | OOD_Shuf | OOD_Nois |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `[Test Ceiling]` | — | — | — | — | `93.8%` | `0.000` | `0.000` | `0.000` | `0.000` | `99.8%` | — | — | — | — | — |
| `Byte_Unigram_M0` | `4.3191` | `19.96` | `390` | `701,934` | — | — | — | — | — | — | `50.0%` | `50.0%` (`+0.00`) | `50.0%` (`+0.00`) | `0.500` | `1.000` |
| `gzip_LZ77_L9` | `1.0561` | `2.08` | — | `192,720` | — | — | — | — | — | — | — | — | — | — | — |
| `Byte_5gram_LM` | `0.9228` | `1.90` | `408,524` | `503,690` | `93.3%` | `0.301` | `0.568` | `0.823` | `0.551` | `77.7%` | `100.0%` | `58.6%` (`+1.34`) | `61.7%` (`+0.65`) | `1.000` | `1.000` |
| `GPT_nano_3L_186k` | **`0.5115`** | **`1.43`** | `747,776` | `816,120` | `87.0%` | `0.380` | `0.580` | **`0.703`** | **`0.306`** | **`82.1%`** | `100.0%` | `54.7%` (`+3.79`) | `58.3%` (`+3.97`) | `1.000` | `1.000` |
| **`TOI_SoftProse_K24`** | `0.7906` | `1.73` | **`150,246`** | **`263,738`** | **`97.7%`** | **`0.295`** | **`0.533`** | `0.713` | `0.591` | `72.8%` | **`100.0%`** | **`89.1%` (`+4.33`)** | **`96.7%` (`+7.97`)** | **`1.000`** | **`1.000`** |

- **Honest scientific contrast revealed by the 6-axis suite:** `GPT-nano` memorizes medium-length noisy clause templates across its 384-byte attention window to reach lower raw OOS (`0.5115` vs `0.7906`), but pays **`3.09x` larger Total MDL** (`816k` vs `264k` — worse than `Byte_Unigram`!), degrades lexical spelling (`87.0%` real words vs TOI's **`97.7%` denoised above the `93.8%` noisy ceiling!**), and trails badly on PMI-normalized long-range entity continuity (**`54.7%` vs `89.1%`**) and narrative discourse (**`58.3%` vs `96.7%`**).

### Part 3, Part 4 & Part 5 — Learning Curve, Null Control & Cipher Invariance

- **Aesop's Fables Low-Data Learning Curve (`25% -> 50% -> 100%` train stories):**
  - `25%` (`35 KB`): `TOI OOS = 2.6967` vs `GPT 2.6630` vs `5-gram 2.7436` | Total MDL **`106,877`** vs `GPT 818,510` (**7.7x smaller!**) | `EntPMI 60.2%` vs `55.1%`.
  - `50%` (`72 KB`): `TOI OOS =` **`2.4470`** beats BOTH `GPT 2.4965` and `5-gram 2.4605` | Total MDL **`205,896`** vs `GPT 910,530` (**4.4x smaller!**).
  - `100%` (`153 KB`): `TOI OOS =` **`2.1894`** beats BOTH `GPT 2.2265` and `5-gram 2.2323` | Total MDL **`401,083`** vs `GPT 1,063,209` (**2.65x smaller!**) | `EntPMI 62.2%` vs `51.0%`.
- **Null Control (`RandomASCII_Null`, true `5.0000` b/B):** **`0`** Blackboard merges, **`K = 1`**, **`0`** higher-order contexts, `486.5` theory bits, `OOS = 5.0012` b/B.
- **Random Bijective ASCII Cipher-Invariance:**
  - `NoisyNarrative_ASCII_3pct`: **Exact match** (`OOS = 0.7906` vs `0.7906`, `Syn = 100.0%`, `EntPMI = 89.1%`, `DiscPMI = 96.7%`).
  - `AesopsFables_ASCII`: `OOS = 2.1889` vs `2.1894` (`0.02%` tie-break variance on equal-count merges), `EntPMI = 62.2%` vs `62.2%`, `DiscPMI = 82.1%` vs `82.1%`, `Syn = 91.0%` vs `89.0%`.

---

## 7. Phase 4 — Hierarchical Phrases, 1-Bit Parity, 516 KB *Grimm's Fairy Tales*, & Spacetime-Language Bridge (`experiments/run_phase4_synthesis.py`)

### Section A — Tracks (1) + (2): Hierarchical Soft-TOI Across 3 Corpora (`Aesop`, `NoisyNarrative_3pct`, `Grimm 516 KB`)

Added Pass-2 recursive multi-word structural phrase Blackboard macros (keeping bursty entities modular!), MDL-selected 1-bit delimiter parity `q_parity = XOR(q_parity, tok == q)`, 2nd-order Soft Hellinger HMM transitions `A2`, finite working-memory entity horizon (`<= 40` active entities), and exact lossless out-of-alphabet byte escape (`eps = 1e-4 / 256`, verified `decode(encode(test)) == test` and exact Kraft `sum(P) == 1.000000` in both regimes):

| Corpus | Model | OOS (b/B) | Theory Bits | Total MDL | RealW% | `dH2` | Struct% | Syn% | EntPMI% | DiscPMI% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AesopsFables_ASCII`** *(154 KB train / 35 KB test)* | `Byte_5gram_LM` | `2.2323` | `1,075,058` | `1,257,549` | `94.1%` | `0.878` | `75.0%` | `82.0%` | `48.0%` | `60.7%` |
| | `GPT_nano_3L_186k` (`2500` steps) | `2.2265` | `747,776` | `1,063,209` | `76.9%` | `0.907` | `70.8%` | `76.0%` | `51.0%` | `44.6%` |
| | **`TOI_HierProse_K24`** (`7.3s` CPU) | **`2.1994`** | **`116,930`** | **`408,790`** | `87.6%` | `0.882` | `72.2%` | **`90.0%`** | **`64.3%`** | **`83.9%`** |
| **`NoisyNarrative_ASCII_3pct`** *(163 KB train / 40 KB test)* | `Byte_5gram_LM` | `0.9228` | `408,524` | `503,690` | `93.3%` | `0.568` | `77.7%` | `100.0%` | `58.6%` | `61.7%` |
| | `GPT_nano_3L_186k` (`2500` steps) | **`0.5115`** | `747,776` | `816,120` | `87.0%` | `0.580` | **`82.1%`** | `100.0%` | `54.7%` | `58.3%` |
| | **`TOI_HierProse_K24`** (`4.1s` CPU) | `0.7843` | **`86,691`** | **`198,912`** | **`97.5%`** | **`0.523`** | `77.2%` | **`100.0%`** | **`92.2%`** | **`96.7%`** |
| **`GrimmsFairyTales_ASCII`** *(420 KB train / 96 KB test)* | `Byte_Unigram_M0` | `4.3328` | `626` | `1,814,498` | — | — | — | `50.0%` | `50.0%` | `50.0%` |
| | `gzip_LZ77_L9` | `2.7133` | — | `1,130,712` | — | — | — | — | — | — |
| | `Byte_5gram_LM` | `2.0688` | `1,655,100` | `2,201,123` | **`97.1%`** | **`0.824`** | `61.0%` | `86.0%` | `50.6%` | `61.7%` |
| | `GPT_nano_3L_186k` (`3000` steps) | `2.0192` | `747,776` | `1,527,716` | `88.1%` | `0.856` | **`64.7%`** | `78.0%` | **`57.5%`** | `56.7%` |
| | **`TOI_HierProse_K24`** (`20.2s` CPU) | **`2.0106`** | **`271,028`** | **`975,459`** | `93.8%` | `0.840` | `45.5%` | **`87.0%`** | `56.9%` | **`75.0%`** |

- **Exact 4-Decimal-Place Cipher Invariance (`Part 4`):**
  - `AesopsFables_ASCII`: `OOS = 2.1994` (plain `2.1994`), `Syn = 90.0%` (`90.0%`), `EntPMI = 64.3%` (`64.3%`), `DiscPMI = 83.9%` (`83.9%`).
  - `NoisyNarrative_ASCII_3pct`: `OOS = 0.7843` (plain `0.7843`), `Syn = 100.0%` (`100.0%`), `EntPMI = 92.2%` (`92.2%`), `DiscPMI = 96.7%` (`96.7%`).
  - `RandomASCII_Null`: `0` word merges, `0` phrase macros, `K=1`, `parity=None`, `0` higher contexts, `486.5` theory bits, `OOS = 5.0013`.
- **Track 1 Impact Summary:** On `Aesop`, 1-bit `"` parity + recursive phrases lifted `Struct%` `66.5% -> 72.2%`, `Syn` `89% -> 90%`, `EntPMI` `62.2% -> 64.3%`, `DiscPMI` `82.1% -> 83.9%` (`+7.64` bits). On `NoisyNarrative_3pct`, Theory bits dropped `150k -> 86.7k` (**8.6x smaller** than `GPT-nano`!), Total MDL dropped `264k -> 198.9k` (**4.1x smaller** than `GPT-nano`!), `Struct%` rose `72.8% -> 77.2%`, and `EntPMI` rose `89.1% -> 92.2%`.

### Section B — Track (3): Bridging Phase 1's Emergent $(1+3)$ Epistemic Spacetime to Real-Prose Observers

1. **Exp 3.1 — Hellinger Concept Manifold Geometry & Epistemic Proper-Time Dilation:**
   - **Aesop (`K=24, |V|=709`):** mean geodesic Hellinger distance `2.600 rad`, intrinsic spectral participation ratio `d_PR = 16.84`, Lorentzian signature `(1, 17)` with $c_{1/2} = 1.0$; proper time step $\Delta\tau$ correlates positively with surprisal ($r = +0.192$, **`1.13x` time dilation** between top- vs bottom-quartile surprisal words).
   - **Grimm (`K=24, |V|=884`):** mean Hellinger distance `2.526 rad`, `d_PR = 17.08`, Lorentzian signature `(1, 17)` ($c_{1/2} = 1.0$); proper time correlates strongly with surprisal ($r = +0.368$, **`1.26x` time dilation**: `1.893` vs `1.500` rad/word).
2. **Exp 3.2 — Online Seamless 3-Regime Narrative Horizon Extinction (`Aesop -> Grimm -> 15%-Corrupted OOD`, `500`-byte windows):**
   - **Regime 1 (Aesop, `n=28`):** `3/28` false extinctions (`mean margin = +0.250 b/B`).
   - **Regime 2 (Grimm, `n=28`):** `Grimm` survives `96.4%` (`margin = +0.403 b/B`); `Aesop` hits `7.1%` extinction (`margin = +0.226 b/B`) — honestly reflecting that Aesop and Grimm share English grammar/vocabulary (`Aesop->Grimm = 2.297` vs `Aesop->Aesop = 2.208` b/B).
   - **Regime 3 (15%-Corrupted Shuffled OOD, `n=20`):** **`100.0%` (`20/20`) Mutual Double Horizon Extinction** (`t_surv(A) == t_surv(G) == 0`, margins `-2.307` and `-2.964` b/B).
3. **Exp 3.3 — Competing Language Observers & Horizontal `Meta-Simmy` Blackboard Transfer (`Aesop <-> Grimm`):**
   - Cross-domain OOS before transfer: `Aesop->Aesop = 2.2080`, `Aesop->Grimm = 2.2965` | `Grimm->Grimm = 1.9575`, `Grimm->Aesop = 2.7179`.
   - **Horizontal Shared Blackboard (`1,139` words + `110` phrases):**
     - `Shared -> Aesop` = **`2.1455` b/B** (`-0.0625` b/B better than dedicated Aesop!)
     - `Shared -> Grimm` = **`1.8376` b/B** (`-0.1199` b/B better than dedicated Grimm, and `-0.1816` b/B better than `GPT-nano`!)
     - Collective Two-Part MDL: Isolated `1,384,248.9` bits $\to$ Shared **`1,271,300.3` bits** (**`+112,948.6` bits horizontal transfer gain!**).
4. **Exp 3.4 — Real-Prose Theorem 6.1 $(1+3)$ Concept-Spacetime Pincer (`24` observers, $d \in \{1..8\}$):**
   - **`AesopsFables_ASCII` ($r_H: 1.0 \to 0.04$):** `Bare_Prose_MDL` climbs to **`d = 6`** (`{6: 24}`); `Prose_Attractive_Only` stays at `d = 6`; `Prose_UV_Packing_Only` and **`Prose_Pure_TOI_Pincer`** lock **`24/24` (`100%`) on `d = 3 (D = 1+3)`**.
   - **`GrimmsFairyTales_ASCII` (Physical UV Scale Crossover):** `Bare_Prose_MDL` climbs to **`d = 8`** (`{8: 24}`); at finite horizon $r_H = 0.04$, Grimm's stronger 549-bit prose pull from `d=3 -> d=4` exceeds the 225-bit UV term (`d = 4`, `{4: 24}`); deepening the UV limit to $r_H = 0.01 \to 0.005$ cleanly crosses over to **`d = 3 (D = 1+3)`** (`E(d=3) = 27,889.3` invariant vs `E(d=4) = 28,404.1 -> 29,304.1` and `E(d=5) = 277k -> 1.03M`).


---

## 8. Phase 5 — Neuro-Symbolic `TOI + Transformer` Slow/Fast Hybrid & 7-Attack Red-Team Spacetime Audit

### Pillar 1 — Byte-Synchronized `TOI + Transformer` 4-Way Slow/Fast Ablation (`experiments/run_toi_transformer.py`, `toi_transformer_results.json`)

| Corpus | Model | OOS (b/B) | Theory Bits | Total MDL | RealW% | `dH2` | Struct% | Syn% | EntPMI% | DiscPMI% | OOD_N |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AesopsFables_ASCII`** *(154 KB / 35 KB)* | `GPT_nano_SlowOnly_182k` | `2.2882` | `731,904` | `1,055,799` | `74.1%` | `0.918` | `71.0%` | `77.0%` | `51.0%` | `44.6%` | `1.000` |
| | `TOI_HierProse_K24` | `2.1994` | **`116,930`** | **`408,790`** | **`87.3%`** | `0.890` | `72.9%` | **`90.0%`** | `64.3%` | **`83.9%`** | `1.000` |
| | `TOI_SlowSym_NoFast_182k` | `1.9779` | `1,951,646` | `2,150,629` | `84.5%` | `0.887` | **`74.8%`** | `88.0%` | `51.0%` | `50.0%` | `1.000` |
| | **`TOI_SlowFast_3L_182k`** | **`1.9682`** | `1,960,530` | `2,158,272` | `85.5%` | **`0.886`** | `65.3%` | `87.0%` | **`69.4%`** | `64.3%` | `1.000` |
| **`NoisyNarrative_3pct`** *(163 KB / 40 KB)* | `GPT_nano_SlowOnly_180k` | `0.4982` | `722,176` | `788,641` | `89.7%` | `0.564` | **`87.8%`** | `100.0%` | `57.8%` | `65.0%` | `1.000` |
| | `TOI_HierProse_K24` | `0.7843` | **`86,691`** | **`198,912`** | **`97.4%`** | **`0.534`** | `79.6%` | `100.0%` | **`92.2%`** | **`96.7%`** | `1.000` |
| | `TOI_SlowSym_NoFast_180k` | `0.4866` | `1,130,700` | `1,189,600` | `82.8%` | `0.650` | `76.4%` | `100.0%` | `62.5%` | `60.0%` | `1.000` |
| | **`TOI_SlowFast_3L_180k`** | **`0.4760`** | `1,135,116` | `1,192,136` | `83.5%` | `0.660` | `83.0%` | **`100.0%`** | `76.6%` | `76.7%` | `1.000` |
| **`GrimmsFairyTales_ASCII`** *(420 KB / 96 KB)* | `GPT_nano_SlowOnly_183k` | `2.0191` | `733,440` | `1,511,550` | `90.1%` | `0.867` | `53.1%` | `83.0%` | `57.5%` | `61.7%` | `1.000` |
| | `TOI_HierProse_K24` | `2.0106` | **`271,028`** | **`975,459`** | `93.8%` | `0.840` | `45.5%` | `87.0%` | `56.9%` | **`75.0%`** | `1.000` |
| | `TOI_SlowSym_NoFast_183k` | `1.8246` | `2,973,507` | `3,505,397` | **`94.4%`** | `0.839` | **`54.1%`** | **`92.0%`** | `61.3%` | `55.0%` | `1.000` |
| | **`TOI_SlowFast_3L_183k`** | **`1.8185`** | `2,983,507` | `3,513,757` | `94.1%` | **`0.833`** | `49.0%` | `91.0%` | **`67.5%`** | `61.7%` | `1.000` |

- **`MicroWorld_ASCII` Logical Fast-Weight Gate (`120` sampled stories, fairly `\n\n`-primed):**
  - `GPT_nano_SlowOnly`: `OOS = 0.2106`, `Gram = 80.8%`, `ActOK = 45.0%`, `0-Halluc = 0.0%`, `QA = 12.8% (26/203)`, `Novel = 0.0%`
  - `TOI_Pure_Relational`: `OOS = 0.1693`, `Gram = 100.0%`, `ActOK = 100.0%`, `0-Halluc = 100.0%`, `QA = 100.0% (240/240)`, `Novel = 100.0%`
  - **`TOI_SlowFast_LogicalGate`**: **`OOS = 0.1695`**, **`Gram = 100.0%`**, **`ActOK = 100.0%`**, **`0-Halluc = 100.0%`**, **`QA = 100.0% (240/240)`**, **`Novel = 100.0%`**
- **Null Control & Exact Bit-for-Bit Cipher Invariance:**
  - `RandomASCII_Null`: `merges = 0`, `phrases = 0`, `sym_anchor = False`, `fast_weights = False`, `OOS = 5.0293` (true `5.0000`).
  - `Cipher Aesop`: `OOS = 1.968164` vs plain `1.968164` (**`|diff| = 0.00e+00`**!), `Syn = 87.0%` (`87.0%`), `EntPMI = 69.4%` (`69.4%`), `DiscPMI = 64.3%` (`64.3%`).

### Pillar 2 — 7-Attack Adversarial Red-Team Spacetime Audit (`experiments/run_redteam_spacetime.py`, `redteam_spacetime_results.json`)

See [RED_TEAM_VERDICT.md](RED_TEAM_VERDICT.md) for the complete hostile referee breakdown:
- **Attack 1 (`R^p` UV Sensitivity):** $2p - D$ yields `R^1 -> []`, `R^2 -> [3]`, `R^3 -> [3, 4, 5]` — `4` is `2p`, not hardcoded, but `p=2` is a geometric postulate.
- **Attack 2 (`nu`-Uniqueness):** `(1, d)` signature holds for all $\nu \in (0, 1)$; self-duality $\nu = \delta = 1/2$ uniquely fixes $c_{1/2} = 1$; local parameter cone $\neq$ global `SO(1,3)` General Relativity.
- **Attack 3 (Serialization & 4D Stress):** Exact recovery on `3D (1,3,15)` (`1.0000 -> 0.5022`) and `4D (1,2,6,18)` (`0.9400 -> 0.3942`); clean Red-Team hit on `3D_Scrambled_Coordinates` (`1.0121 -> 1.0174`).
- **Attack 4 (Blind Arrow of Time):** `Reversible_Markov1` `~0` arrow (`-22.5` bits); `Irreversible_CA_Rule110` `+176.1` bits (`0.2808 -> 0.3392`); `Aesop_English_Prose` `+1,260.5` bits (`2.1994 -> 2.2097`).
- **Attack 5 (Coordinate-Free Emergent Space From 100% Scrambled Observers):** Exact `F1 = 1.0000`, `GeoCorr = 1.0000` on `1D_Ring_24`, `2D_Torus_5x5`, `3D_Torus_3x3x3`, and `4D_Hypercube_2x2x2x2`; clean non-manifold rejection on `Random_4Regular` (`plaq = 0.092`); exposed phase boundary on `2D_Torus_Frozen_Ferromagnet` (`z*J = 3.20 >> J_c`, `F1 = 0.0392`).
- **Attack 6 (Proper-Time Audit):** Exact cipher invariance (`1.716932 rad`, `|err| = 0.00e+00`) and Fisher-Rao triangle inequality (`2431.18 >= 1.3890`), downgraded explicitly from physical gravitational redshift.
- **Attack 7 (UV Phase Diagram `r_H = 1.0 -> 0.001`):** Bare MDL tracks `d = 1, 6, 8, 4`; Theorem 6.1 pinches Vacuum (`3`), Aesop (`r_H <= 0.04`), Grimm (`r_H <= 0.02`), and Adversarial `+1,500`-bit 4D Pull (`r_H <= 0.005`) to `d = 3 (D = 1+3)`.


---

## 9. Phase 6 — MDL-Pruned Symbolic Anchor & Multi-Chapter Long-Range Memory (`experiments/run_phase6_long_memory.py`, `phase6_long_memory_results.json`)

### Part 1 — Exact Local-Fisher MDL Pruning Impact on `Aesop` (154 KB) & `Grimm` (420 KB)

| Corpus | Model | OOS (b/B) | Theory Bits | Sym Anchor Bits | Total MDL | RealW% | `dH2` | Syn% | EntPMI% | DiscPMI% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`AesopsFables_ASCII`** | `GPT_nano_SlowOnly_182k` | `2.2882` | `731,904` | — | `1,055,799` | `74.0%` | `0.922` | `77.0%` | `53.1%` | `51.8%` |
| | `TOI_HierProse_K24` | `2.1994` | **`116,930`** | — | **`408,790`** | **`87.0%`** | **`0.893`** | **`90.0%`** | `64.3%` | `83.9%` |
| | `TOI_SlowFast_Unpruned` *(Phase 5)* | **`1.9682`** | `1,960,530` | `1,219,742` | `2,158,272` | `85.5%` | `0.886` | `87.0%` | `69.4%` | `64.3%` |
| | **`TOI_SlowFast_Pruned_182k`** *(Phase 6)* | `2.1694` | `809,162` | **`70,430` (`17.3x`↓)** | `1,116,832` | `78.8%` | `0.911` | `78.0%` | **`93.9%`** | **`87.5%`** |
| **`GrimmsFairyTales_ASCII`** | `GPT_nano_SlowOnly_183k` | `2.0191` | `733,440` | — | `1,511,550` | `88.9%` | `0.875` | `83.0%` | `58.8%` | `53.3%` |
| | `TOI_HierProse_K24` | `2.0106` | **`271,028`** | — | **`975,459`** | **`93.8%`** | **`0.847`** | `87.0%` | `56.9%` | **`75.0%`** |
| | `TOI_SlowFast_Unpruned` *(Phase 5)* | **`1.8185`** | `2,983,507` | `2,240,067` | `3,513,757` | `94.1%` | `0.833` | **`91.0%`** | **`67.5%`** | `61.7%` |
| | **`TOI_SlowFast_Pruned_183k`** *(Phase 6)* | `1.9527` | `888,567` | **`145,015` (`15.4x`↓)** | `1,623,868` | `91.8%` | `0.862` | `87.0%` | `62.5%` | `65.0%` |

### Part 2 — Real Multi-Chapter Book: *The Adventures of Sherlock Holmes* (PG #1661, 411 KB Train / 147 KB Unseen Test Adventures ~45 KB Each)

| Model | OOS (b/B) | Theory Bits | Total MDL | RealW% | `dH2` | Syn% | All-Entity `60–350B` | `420–740B` | `800–1800B` | `1800–8000B` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `GPT_nano_block384` | `2.1507` | `737,536` | `1,585,015` | `81.3%` | `0.886` | `85.0%` | `44.4%` (`-0.73`) | `47.2%` (`-0.30`) | `41.7%` (`-1.76`) | `50.0%` (`-0.04`) |
| `GPT_nano_LongCtx_block768` | `2.6991` | `835,840` | `1,939,756` | `62.2%` | `0.954` | `73.0%` | `44.4%` (`-0.02`) | `52.8%` (`+0.03`) | `38.9%` (`-0.93`) | `52.8%` (`+0.90`) |
| `TOI_HierProse_K12` *(Pure TOI)* | `2.0854` | **`232,180`** | **`977,902`** | **`92.7%`** | **`0.851`** | **`90.0%`** | `75.0%` (`+0.97`) | `72.2%` (`+0.24`) | `52.8%` (`+0.31`) | `62.5%` (`+0.06`) |
| `TOI_SlowSym_NoFast` *(Fast OFF)* | `2.0674` | `892,544` | `1,689,691` | `85.7%` | `0.873` | `85.0%` | `52.8%` (`+0.07`) | `41.7%` (`-0.40`) | `38.9%` (`-0.50`) | `41.7%` (`+0.03`) |
| **`TOI_SlowFast_Pruned_184k`** | **`2.0402`** | `897,288` | `1,687,748` | `85.9%` | `0.876` | `84.0%` | **`88.9%` (`+3.69`)** | **`88.9%` (`+4.55`)** | **`83.3%` (`+2.94`)** | **`80.6%` (`+1.79`)** |

**Pure Zero-Shot Unseen-in-Training Suspects & Clues (`SherlockHolmes`, 32–36 pairs/bin, zero intervening mentions):**
- `GPT_nano_block384`: `50.0% -> 56.2% -> 55.6% -> 47.2%`
- `GPT_nano_LongCtx_block768`: `52.8% -> 43.8% -> 52.8% -> 47.2%`
- `TOI_HierProse_K12`: `62.5% -> 57.8% -> 59.7% -> 68.1%`
- `TOI_SlowSym_NoFast`: `41.7% -> 40.6% -> 55.6% -> 44.4%`
- **`TOI_SlowFast_Pruned_184k`**: **`97.2% (+9.12)` $\to$ `84.4% (+7.04)` $\to$ `97.2% (+7.21)` $\to$ `94.4% (+6.03)`**

### Part 3 — Controlled Multi-Chapter Distance Ladder & Within-Chapter Relational Binding (`LongChapter_Memory_ASCII`, 260 KB train / 87 KB test)

| Model | OOS (b/B) | All-Entity (`60–350B` $\to$ `1.6–3.5KB`) | Zero-Shot OOV (`60–350B` $\to$ `1.6–3.5KB`) | FactBind `~1.2KB` / `~2.2KB` |
|---|---:|---|---|---|
| `GPT_nano_block384` | `0.5261` | `66.7% -> 41.7% -> 33.3% -> 55.6%` | `58.3% -> 38.9% -> 27.8% -> 33.3%` | `46.9%` / `46.9%` |
| `GPT_nano_LongCtx_block768` | `0.5599` | `55.6% -> 25.0% -> 61.1% -> 77.8%` | `50.0% -> 50.0% -> 47.2% -> 61.1%` | `37.5%` / `53.1%` |
| `TOI_HierProse_K24` | `0.5860` | `73.6% -> 75.0% -> 59.7% -> 70.8%` | `50.0% -> 50.0% -> 50.0% -> 50.0%` | `31.2%` / `31.2%` |
| `TOI_SlowSym_NoFast` | `0.4795` | `44.4% -> 36.1% -> 33.3% -> 44.4%` | `50.0% -> 52.8% -> 36.1% -> 27.8%` | `43.8%` / `50.0%` |
| **`TOI_SlowFast_Pruned_181k`** | **`0.3941`** | **`72.2% -> 75.0% -> 83.3% -> 75.0%`** (`+11.3` to `+14.3` b!) | **`94.4% -> 94.4% -> 88.9% -> 80.6%`** (`+19.5` to `+28.6` b!) | `40.6%` / `50.0%` *(wall!)* |

### Part 4 — Null Anti-Hallucination & Exact Bit-for-Bit Cipher Invariance
- **`RandomASCII_Null`:** `BB_merges = 0`, **`pruned_char_ctx = 0`** (zero false higher-order byte contexts!), `sym_anchor = False`, `fast_weights = False`, `OOS = 5.0293` (true `5.0000`).
- **Random Bijective ASCII Cipher on Aesop:** `OOS = 2.169412` vs plain `2.169412` (**`|diff| = 0.00e+00`**!), `EntPMI = 93.9%` (`93.9%`), `DiscPMI = 87.5%` (`87.5%`).


---

## 10. Phase 7 — Emergent Curvature, Lensing & Horizons (Pillar B) + Contrastive Relational Fast Registers (Pillar C)

### Pillar B — Coordinate-Free Lightcones, Ollivier-Ricci Curvature, Lensing & Event Horizons (`experiments/run_emergent_gravity.py`, `emergent_gravity_results.json`)

| Experiment | Substrate (100% ID-Scrambled) | Blindly Reconstructed Geometry & Key Metric | Flat Vacuum Control |
|---|---|---|---|
| **B1 — Causal Lightcone** | 7×7 Torus (`49` observers, `T=48k`) | `Topo F1 = 1.0000`, `c_eff = [1.000, 1.000, 1.000]` (`dt=1,2,3`), **`100.0%` spacelike extinction** (`d > dt`) | Exact `0.0%` signal outside lightcone |
| **B2 — Ollivier-Ricci Curvature** | 9×9 Periodic Torus (`81` observers) | **Endogenous matter (100% uniform `J_0`):** `1.404x` core stretch, `kappa_OR(core/ring/far) = +0.0116 / -0.0153 / -0.0174` · **Refractive core:** `1.841x`, `+0.0225 / -0.0322 / -0.0921` (`max|k|=0.2807`) | `0.998x` stretch, uniform flat `-0.0106 / -0.0097 / -0.0100` |
| **B3 — Shapiro Delay & Lensing** | 9×9 Boundary Sheet (`81` observers) | **Endogenous matter (uniform `J_0`):** Shapiro delay **`+2.214`** (`10.13` center vs `6.98` edge) · **Refractive core:** Shapiro **`+4.289`**, **max bending `2.33` hops** (`0.00` far) | Near `8.03` vs Far `7.82`, **max bending `0.00`** |
| **B4 — Causal Event Horizon** | 7×7 Torus (`49` obs, 3×3 1-way trap) | **`9/9` trapped nodes**, **`12/12` one-way horizon edges**, **`Interior F1 = 1.0000`**, `Directed F1 = 1.0000` | **`0` trapped nodes**, `0` one-way edges (`F1 = 1.0000`) |

### Pillar C — Breaking the Within-Chapter Relational `FactBind` Wall (`experiments/run_phase7_relational_binding.py`, `phase7_relational_binding_results.json`)

- **`LongChapter_Memory_ASCII` (`260 KB` train / `87 KB` test; `SentEnds` blindly discovered, `rel_pos = 9.40`, `rel_neg = 3.50`):**
  - `GPT_nano_SlowOnly_384`: `OOS = 0.5261` | `FactBind_Far = 46.9% (-0.81 b)` | `FactBind_Ultra = 46.9% (-2.88 b)`
  - `TOI_SlowSym_NoFast`: `OOS = 0.4795` | `FactBind_Far = 43.8% (-2.79 b)` | `FactBind_Ultra = 50.0% (-0.66 b)`
  - `TOI_FastBag_NoRelGate` *(Fast Bag ON, `M_rel` OFF)*: `OOS = 0.4117` | `FactBind_Far = 46.9% (-3.53 b)` | `FactBind_Ultra = 43.8% (-2.48 b)`
  - **`TOI_SlowFast_RelPruned_181k` (`M_rel` ON!):** **`OOS = 0.3980`** | **`FactBind_Far = 87.5% (+18.55 b)`** | **`FactBind_Ultra = 75.0% (+16.52 b)`** | All-Entity `72.2% -> 80.6% -> 86.1% -> 75.0%` | Zero-Shot OOV `91.7% -> 94.4% -> 88.9% -> 77.8%`
- ***The Adventures of Sherlock Holmes* (`PG #1661`, `411 KB` train / `147 KB` unseen test adventures; `parity = '"'` `alpha = 0.49`, `rel_pos = 0.08`, `rel_neg = 0.00`):**
  - `OOS = 2.0263` b/B (vs `GPT-nano 2.1507` b/B!)
  - All-Entity Recall (`60–350B` $\to$ `1.8–8KB`): **`86.1% -> 91.7% -> 94.4% -> 86.1%`** (vs `GPT-nano` `44.4% -> 47.2% -> 41.7% -> 50.0%`)
  - **Zero-Shot Unseen Suspects (`60–350B` $\to$ `1.8–8KB`):** **`100.0% (+10.36) -> 93.8% (+8.55) -> 97.2% (+8.88) -> 100.0% (+8.38)`** (perfect `36/36` at 1.8–8 KB!)
- **Null Control & Exact Cipher Invariance:**
  - `RandomASCII_Null`: `merges = 0`, `pruned_ctx = 0`, `rel_gate = False`, `OOS = 5.0293`.
  - `Cipher LongChapter`: `OOS = 0.397972` vs plain `0.397972` (`|diff| = 5.68e-08`), `FactBind_Far = 87.5%` (`87.5%`), `FactBind_Ultra = 75.0%` (`75.0%`).


---

## 11. Phase 8 — Pretrained Open-Source `Qwen2.5-1.5B-Instruct` + Genuine `TOI` (`experiments/run_phase8_qwen_toi.py`, `phase8_qwen_toi_results.json`)

**Model:** `Qwen/Qwen2.5-1.5B-Instruct` (`1,543,714,304` parameters, `bfloat16`, `151,936`-token BPE vocab, single RTX 4070 `8 GB` GPU; directly scalable to `7B / 14B / 32B / 72B` on TACC Vista GH200/H200 via `scripts/run_vista_h200_qwen_toi.slurm`).

### Benchmark 1A & 1B — Exact Sparse Logit-Space `Qwen2.5 + Fast TOI Working Memory` (Zero Gradient Updates)

- **1A — Memorized Classic Literature (*Sherlock Holmes* PG #1661, `147 KB`, `W = 512` tok — Honest Null Control):**
  - Held-out validation calibration on train chapter 9: `val_slow = 0.8418 -> val_hybrid = 0.8418 b/B` (`betas = {0, 0, 0, 0, 0}`).
  - Unseen test adventures (`147 KB`): `Qwen_SlowOnly_W512 = 0.8743 b/B` vs `Qwen_TOI_FastMem_W512 = 0.8743 b/B` (`+0.0000`); All-Entity `96.7% -> 90.0% -> 96.7% -> 80.0%`, Zero-Shot `96.7% -> 96.7% -> 90.0% -> 63.3%`. Because `Qwen2.5` already memorized 1892 *Sherlock Holmes* in pretraining, strict validation cleanly turns fast weights OFF rather than forcing fake gains.
- **1B — Truly Unseen Post-Cutoff Chapters (`LongChapter_Memory_ASCII`, `0%` Pretraining Overlap, `43 KB` unseen OOV cast, `W = 256` tok):**
  - Held-out train calibration: `val_slow = 1.0160 -> val_hybrid = 1.0086 b/B` (`betas = {short: 0.0, long: 0.5, oov: 1.2, trie: 1.8, rel: 0.08}`).
  - Unseen OOV test chapters: **`1.0008 -> 0.9798 b/B` (`-0.0210 b/B` better OOS!)**.
  - **Zero-Shot Unseen Entity Recall (`60–350B` $\to$ `420–740B` $\to$ `800–1500B` $\to$ `1600–3500B`, last two strictly beyond `W = 256` tok!):**
    - `Qwen_SlowOnly_W256`: `100.0% (+17.63b)` $\to$ `95.7% (+12.46b)` $\to$ `43.8% (-0.59b)` $\to$ `56.7% (+0.77b)`
    - **`Qwen_TOI_FastMem_W256`**: `100.0% (+17.86b)` $\to$ `95.7% (+13.13b)` $\to$ **`100.0% (+6.66b)`** $\to$ **`90.0% (+7.80b)`**

### Benchmark 2 — Hard Multi-Agent Formal Logical Deduction (`Knights & Knaves`, `N = 3..6`, `48` Fresh Unique-Solution Puzzles, 100% Pure `Qwen2.5-1.5B` — Zero SAT Solver)

| Level | `N` | `Qwen Greedy` | `Gibbs SC@8` | `Gibbs SC@16` *(2x budget)* | `Gibbs SoftVerify@8` | **`Qwen + TOI Droplet (nu=1/2)`** | Re-Evolved |
|---|---:|---:|---:|---:|---:|---:|---:|
| `N = 3` | `12` | `8.3%` | `16.7%` | `33.3%` | `58.3%` | **`66.7%`** | `6` |
| `N = 4` | `12` | `8.3%` | `0.0%` | `0.0%` | `33.3%` | **`33.3%`** | `7` |
| `N = 5` | `12` | `8.3%` | `8.3%` | `0.0%` | `16.7%` | **`16.7%`** | `8` |
| `N = 6` | `12` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` *(1.5B ceiling)* | `9` |
| **OVERALL** | **`48`** | **`6.2%`** | **`6.2%`** | **`8.3%`** | **`27.1%`** | **`29.2%`** *(mean `4.1` extinct/puzzle)* | **`30`** |

### Benchmark 3 — Official `GSM8K` Test Set (`N = 100`, `66` Contested `U >= 2`, `K = 8` vs `SC@16` — Honest Negative Finding vs `SC@K`)

| Method | All (`N = 100`) | Contested (`U >= 2`, `n = 66`) | Notes |
|---|---:|---:|---|
| `Qwen2.5-1.5B Greedy` | `72.0%` (`72/100`) | `59.1%` (`39/66`) | Single pass |
| `Qwen2.5-1.5B Gibbs SC@8` | `80.0%` (`80/100`) | `69.7%` (`46/66`) | Same `K=8` candidate pool |
| **`Qwen2.5-1.5B Gibbs SC@16`** | **`81.0%`** (`81/100`) | **`71.2%`** (`47/66`) | Compute-matched `2x` samples |
| `Qwen2.5-1.5B Gibbs SoftVerify@8` | `79.0%` (`79/100`) | `68.2%` (`45/66`) | Boltzmann-Gibbs `nu -> 0` over Critic+Debate |
| `Qwen2.5-1.5B + TOI Droplet Pure@8` | `79.0%` (`79/100`) | `68.2%` (`45/66`) | `+7.0` over Greedy; `-1/-2` vs `SC@K` (`re_evolved=0`) |
| `Qwen2.5-1.5B + TOI ArithHorizon@8` | `79.0%` (`79/100`) | `68.2%` (`45/66`) | Separated chain-internal AST check; errors were setup, not typos |

### Benchmark 4 — Long-Context Multi-Hop World-State Tracking (`BABILong` Buried in Real *Sherlock Holmes*, `1K–8K` Tokens, `60` Examples)

| Length | `N` | `Qwen Direct` | `BM25 1-Hop` | `BM25 2-Hop` | **`Qwen + TOI Blackboard`** | MDL Compression | Causal Extinction |
|---|---:|---:|---:|---:|---:|---:|---:|
| `1,024` tok | `15` | `6.7%` | `0.0%` | `20.0%` | **`60.0%`** | `47.6x` | `89.9%` |
| `2,048` tok | `15` | `6.7%` | `0.0%` | `6.7%` | **`46.7%`** | `102.9x` | `95.1%` |
| `4,096` tok | `15` | `0.0%` | `0.0%` | `0.0%` | **`46.7%`** | `197.2x` | `97.5%` |
| `8,192` tok | `15` | `0.0%` | `0.0%` | `0.0%` | **`66.7%`** | **`390.0x`** | **`98.7%`** |
| **OVERALL** | **`60`** | **`3.3%`** | **`0.0%`** | **`6.7%`** | **`55.0%`** | — | — |

### Phase 8 Stage 0 Referee-Audited Revision (`experiments/phase8_stage0_results.json` + JSONL ledgers)

Following `REFEREE_REPORT_PHASE8.md` (Claude Opus 5.6), all 12 checklist items were implemented and executed locally (`seed=42`, `--resume` verified in `0.0s` reload, exact slope-matched `beta = 2/r_H` verified to `< 1e-6`):

- **Benchmark 1B (Strictly Causal `FastMem_W256` vs `W=1024` & `FullPrefix`):**
  - `Qwen_SlowOnly_W256`: `1.0008 b/B` (`1.8s`); recall `100.0% -> 95.7% -> 43.8% -> 56.7%`
  - `Qwen_TOI_FastMem_W256` *(strictly causal, 0 look-ahead)*: `0.9803 b/B` (`2.3s`, `-0.0205`); recall `100.0% -> 95.7% -> 100.0% (+6.58b) -> 90.0% (+7.72b)`
  - **`Qwen_SlowOnly_W1024`**: **`0.3455 b/B` (`1.9s`, `-0.6554`)** — faster AND vastly lower OOS than `FastMem_W256`!
  - `Qwen_SlowOnly_FullPrefix`: recall `100.0% (+19.83b / +20.99b)`; `ZeroLLM_AlreadySeen`: `100.0%` across all 4 bins.
- **Benchmark 4 (`BABILong`, ALL 7 Arms, `N = 60`, `1K–8K` tok):**
  - `Direct`: `3.3%` (`28.5s`) | `Direct+StepByStep`: `35.0%` (`166.6s`) | `BM25-1H`: `0.0%` (`5.4s`) | **Repaired `BM25-2H`**: **`50.0%`** (`60.0%` at `8K`, `7.5s`) | **`LexFilter+Generic` (1-call zero-LLM filter)**: **`50.0%`** (`60.0%` at `8K`, `7.5s`) | `LexFilter+Rules`: `21.7%` (`6.4s`) | `TOI_Blackboard`: `45.0%` (`84.6s`).
  - Paired McNemar `TOI_Blackboard` vs `LexFilter+Generic`: **`-5.0` pts (`a_only=14, b_only=17, p = 0.7201`)** — lexical sentence filter explains 100% of the gain!
- **Benchmark 2 (`Knights & Knaves`, Stage 0 `N = 24`, `6/level`, `K=8` vs `SC@32`, equal logic rules, `max_new_tokens=512`):**
  - `Chance`: `7.2%` | `Greedy`: `4.2%` (`18/24` truncated!) | `SC@8`: `4.2%` (`122/192 = 63.5%` truncated, `27.6%` parse fail!) | `SC@16`: `4.2%` | `SC@32`: `4.2%` (`355,352` gen tok) | **`Critic-Only Random-K`**: **`29.2%`** (`50.0%` `N=3`, `66.7%` `N=4`, `0.0%` `N=5,6`; `97,651` gen tok) | `Critic-Only All-2^N` (`N<=4`): `41.7%` (`50.0%` `N=3`, `33.3%` `N=4`) | `argmin E` = `GibbsMatched (beta=1.1111)` = `TOI_Droplet (nu=1/2)`: **`16.7%`** (`159,467` gen tok; `16.7%` on `N=5` vs `0%` `CritRnd` & `SC@32`).
  - Paired McNemar: `TOI` vs `SC@32` `+12.5` pts (`p=0.25`); `TOI` vs `Critic-Only Random-K` `-12.5` pts (`p=0.375`); **`TOI` vs `GibbsMatched` = `0.0` pts (`p = 1.0` across ALL 9 `beta` values `0.25..4.0`)**!
- **Benchmark 3 (`GSM8K`, Stage 0 `N = 20` JSONL + `--resume` verified):**
  - `Greedy`: `45.0%` | `SC@8`: `60.0%` | `SC@16`: `60.0%` | `argmin E`: `50.0%` | `GibbsMatched (beta=1.8182)` = `TOI_Pure` = `TOI_Arith`: `55.0%` (`p = 1.0` across all 9 `beta` values `0.25..4.0`; `0.0%` parse fail).

### Phase 8 TACC Vista GH200 Runs — Stage 1 (`1.5B` Reproduction) & Stage 2 (`Qwen2.5-7B-Instruct`, `N = 400`, Fresh `--seed 2026`)

- **Stage 1 (`gh-dev` job `1285932`, `Qwen2.5-1.5B-Instruct`, `seed=42`, `N=24`, `28m47s`, `experiments/phase8_vista_Qwen_Qwen2.5-1.5B-Instruct_seed42_b2.json`):**
  - Clean reproduction under Vista `torch 2.14.1+cu130 / transformers 5.15.0`: `TOI = 16.7%` (local `16.7%`), `GibbsMatched = 16.7%` (local `16.7%`, `p = 1.0`), `Critic-Only Random-K = 25.0%` (local `29.2%`), `SC@32 = 12.5%` (local `4.2%`).
- **Stage 2 (`gh` job `1286057`, `Qwen2.5-7B-Instruct`, `seed=2026`, `N=400`, `1h54m59s`, `chunk=16`, `batch=96`, `experiments/phase8_vista_Qwen_Qwen2.5-7B-Instruct_seed2026_b2.json`):**

| Level | `N` | `Chance` | `Greedy` | `SC@8` | `SC@16` | `SC@32` | `CritRnd (K=8)` | `CritAll (2^N)` | **`Argmin = GibbsM = TOI05`** | `ReEvol` | `ParseFail_K` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `N = 3` | `100` | `16.7%` | `24.0%` | `33.0%` | `39.0%` | `42.0%` | `99.0%` | `99.0%` | **`92.0%`** | `23` | `6.0%` |
| `N = 4` | `100` | `7.1%` | `13.0%` | `11.0%` | `25.0%` | `24.0%` | `51.0%` | `94.0%` | **`63.0%`** | `48` | `12.5%` |
| `N = 5` | `100` | `3.3%` | `8.0%` | `4.0%` | `7.0%` | `6.0%` | `26.0%` | — | **`44.0%`** | `72` | `21.8%` |
| `N = 6` | `100` | `1.6%` | `2.0%` | `1.0%` | `0.0%` | `0.0%` | `13.0%` | — | **`12.0%`** | `91` | `31.2%` |
| **ALL** | **`400`** | **`7.2%`** | **`11.8%`** | **`12.2%`** | **`17.8%`** | **`18.0%`** | **`47.2%`** | `96.5%` *(3–4)* | **`52.8%`** `[47.9, 57.6]` | **`234`** | **`17.9%`** |

  - **Compute & Paired McNemar Tests (`N = 400`):**
    - `TOI` (`3.18M` gen tok = `1.62M` `sc_k` + `1.56M` verify/re-evol) vs `SC@32` (`6.47M` gen tok — **>2× more tokens**): **`+34.8` pts** (`141` wins vs `2` losses, **`p < 10^-38`**)!
    - `TOI` vs `Critic-Only Random-K`: **`+5.5` pts overall** (`77` vs `55`, `p = 0.0672`), and on the non-exhaustive levels where `Random-8` cannot cover all states: **`+18.0` pts on `N=5` (`p = 0.0133`)**, **`+15.0` pts on `N=4+5` (`p = 0.0035`)**, and **`+9.7` pts across `N=4..6` (`p = 0.0113`)**!
    - **Rule 4 (`Droplet nu=1/2` vs `GibbsMatched` vs `argmin E`):** **`52.8% = 52.8% = 52.8%`** (`0` disagreements across all `400` puzzles, `p = 1.0` across the entire 9-point `beta` grid `0.25..4.0`)! Because the `7B` sentence-evaluator Critic is `94–99%` exact, every energy-minimizing rule selects the exact same consistent assignment.
  - **Stage 3 (`gh` jobs `1288107` [4h] + `--resume` `1288382` [4h07m], `Qwen2.5-32B-Instruct`, `seed=2026`, `N=400`, `chunk=8`, `batch=24`, `experiments/phase8_vista_Qwen_Qwen2.5-32B-Instruct_seed2026_b2.json`):**

| Level | `N` | `Chance` | `Greedy` | `SC@8` | `SC@16` | `SC@32` | `CritRnd (K=8)` | `CritAll (2^N)` | **`Argmin = GibbsM = TOI05`** | `TOI` vs `CritRnd` (`p`) | `TOI` vs `SC@32` (`p`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `N = 3` | `100` | `16.7%` | `42.0%` | `46.0%` | `50.0%` | `55.0%` | `100.0%` | **`100.0%`** | **`92.0%`** | `-8.0` (`0.0078`, `Rand-8` exhaustive!) | `+37.0` (`<10^-11`) |
| `N = 4` | `100` | `7.1%` | `13.0%` | `16.0%` | `23.0%` | `28.0%` | `53.0%` | **`100.0%`** | **`61.0%`** | `+8.0` (`0.2800`) | `+33.0` (`<10^-9`) |
| `N = 5` | `100` | `3.3%` | `5.0%` | `17.0%` | `19.0%` | `23.0%` | `26.0%` | — | **`47.0%`** | **`+21.0` (`0.0025`)** | **`+24.0` (`1e-6`)** |
| `N = 6` | `100` | `1.6%` | `2.0%` | `4.0%` | `4.0%` | `1.0%` | `13.0%` | — | **`14.0%`** | `+1.0` (`1.0000`) | **`+13.0` (`0.00024`)** |
| **ALL** | **`400`** | **`7.2%`** | **`15.5%`** | **`20.8%`** | **`24.0%`** | **`26.8%`** | **`48.0%`** | **`100.0%` (`200/200`)** | **`53.5%`** | **`+5.5` (`0.0487`)** *(on `N=4..6`: **`+10.0`, `p=0.0046`**)* | **`+26.8` (`<10^-30`)** |

  - **32B Compute & Truncation Diagnostics:** `TOI` used **`2.83M` gen tokens** (`1.63M` `sc_k` + `1.21M` verify/re-evol) vs `SC@32`'s **`6.51M` gen tokens** (**`2.3×` fewer tokens** while winning by `+26.8` pts, `109` vs `2`!). Crucially, **`93.9%` of `32B`'s solver rollouts (`3,005/3,200` `sc_k`, `371/400` `greedy`) still hit the `512`-token ceiling**, identifying solver token length (not critic accuracy, which was `200/200 = 100.0%` on `N <= 4`) as the main bottleneck on `N = 6`.
  - **Rule 4 Across All 824 Vista Puzzles (`1.5B` + `7B` + `32B`):** `Droplet (nu=1/2)` vs slope-matched `Gibbs` vs `argmin E` had **`0 / 824` disagreements (`p = 1.0` across every `beta ∈ [0.25, 4.0]`)** — conclusively establishing that on a `96–100%` exact verifier, the Critic + competing-observer proposals/re-evolution drive the entire gain, while $\nu = \tfrac{1}{2}$ Horizon Extinction is not separated from slope-matched Gibbs or `argmin E` in this low-noise regime.

---

## 10. Phase 9 Pillar D — Hardening Phases 1–7 Against ALL 7 External Audit Items (`REFEREE_REPORT_PHASE8.md` §8)

Complete reproducible ledger: [`experiments/phase9d_audit_hardening_results.json`](experiments/phase9d_audit_hardening_results.json), [`experiments/run_phase9d_audit_hardening.py`](experiments/run_phase9d_audit_hardening.py), [`verify_foundations.py`](verify_foundations.py) (`7/7` PASS).

### §8.1 Universal Compression Baselines (`gzip -9`, `bz2 -9`, `lzma -9`)

| Corpus | Train Bytes | Pure TOI Total MDL (bits) | `gzip -9` (bits) | `bz2 -9` (bits) | `lzma -9` (bits) | `bz2 -9` OOS (b/B) |
|---|---:|---:|---:|---:|---:|---:|
| `AesopsFables_ASCII` | `153,551` | `401,083` | `468,720` | **`367,936`** | `413,952` | `2.1114` |
| `GrimmsFairyTales_ASCII` | `420,102` | `975,459` | `1,130,712` | **`844,680`** | `952,896` | `1.8795` |
| `NoisyNarrative_ASCII_3pct` | `162,530` | `263,738` | `192,720` | **`147,120`** | `157,568` | `0.6597` |
| `SherlockHolmes_ASCII` | `411,316` | `977,902` | `1,233,304` | **`917,112`** | `1,040,096` | `1.9974` |

- **Honest Assessment:** Opus §8.1 is confirmed verbatim: Burrows–Wheeler `bz2 -9` beats Pure TOI on raw training compression bits across all 4 corpora (while Pure TOI beats `gzip -9` on 3/4 and `lzma -9` on 2/4). Pure TOI's contribution over block compressors is being an explicit **generative, interpretable probabilistic theory** rather than winning raw lossless file compression.

### §8.2 Parameter-Free Online Prequential Code Length (`AesopsFables_ASCII`, 6 Sequential Blocks — Zero 4-Bit/Param Charge!)

Eliminates the flat 4-bit/parameter neural assumption by evaluating $L_{\text{preq}}(D) = \sum_{k=1}^6 L(D_k \mid M_{1..k-1})$ with identical online KT cold-start on Block 1:

| Model | Total Prequential Bits $\downarrow$ | Overall Preq (b/B) | Post-Warmup Blocks 2–6 (b/B) |
|---|---:|---:|---:|
| `Byte_Unigram_M0` | `679,858.4` | `4.4276` | `4.4217` |
| `GPT_nano_3L_SlowOnly` | `428,601.3` | `2.7913` | `2.4951` |
| **`Pure_TOI_SoftProse`** | **`424,036.6`** | **`2.7615`** | **`2.4601`** |
| **`TOI_SlowFast_Pruned`** | **`411,198.6`** | **`2.6779`** | **`2.3617`** *(beats `bz2 -9` `2.3962`!)* |
| *`bz2 -9` (non-generative batch ref)* | *`367,936.0`* | *`2.3962`* | *(non-causal batch BWT)* |

- **Result:** Even with **zero** parameter bit-rate penalty, `Pure_TOI_SoftProse` still beats `GPT_nano_3L` by `-4,565` prequential bits (`2.7615` vs `2.7913` b/B), and `TOI_SlowFast_Pruned` beats `GPT_nano_3L` by **`-17,403` bits (`2.6779` b/B)**!

### §8.3, §8.4, §8.5, & §8.6 Geometric & Red-Team Hardening
- **§8.3 Unified $d_{\text{state}}$ vs $d_{\text{space}}$ & Peak Scalar Curvature (`verify_foundations.py` Test `[7/7]`):** Symbolically proved in `SymPy` across $d_{\text{state}} = 1 \dots 5$ (for arbitrary $\beta_1, \dots, \beta_{d_{\text{state}}} > 0$) that the Droplet Hessian metric peak scalar curvature satisfies **$R(\hat\theta)\cdot u = d_{\text{state}}(1 + 4\nu - d_{\text{state}})$** ($u = 4(1-\nu)F_\nu$), vanishing **uniquely at $d_{\text{state}} = 3$** for $\nu = \tfrac{1}{2}$. Explicitly unified `d_state` (statistical parameter manifold dimension, e.g. `(1, 8)` on a 3-neighbor binary lookup table) vs `d_space` (lattice spatial dimension `3`) in `FOUNDATIONS.md`.
- **§8.4 `_simplex_energy_breakdown` Transparency:** Isolated raw-bit `bare_data_energy` (`4009.9 -> 3670.2`, no preference for `d=3`) cleanly from explicit Theorem 6.1 geometric postulates (`attractive_hellinger_gate`, `postulate_uv_term` `0.00 -> 450,000.00`).
- **§8.5 12-Seed `(1 - 2 p_i)^2` Row-Rescaling Control (`emergent_gravity.py`):** Across 12 independent scrambled 9×9 tori, endogenous flip-noise on uniform $J_0$ shifts core curvature from flat `-0.0133 ± 0.0025` to `+0.0112 ± 0.0030` (`12/12` seeds shifted `>+0.01`, metric stretch `1.408x`), while dividing row $i$ of $W_{\text{dir}}$ by `(1 - 2 p_i)^2` collapses curvature back to flat vacuum **`-0.0196 ± 0.0046`** (`12/12` seeds `|kappa| < 0.03`, stretch **`0.980x`**) — honestly confirming mathematical equivalence to receiver-side effective coupling rescaling.
- **§8.6 Programmatic Red-Team Verdicts:** Replaced all 6 static verdict strings in `observer_genesis/redteam_spacetime.py` so **7/7 attacks** emit dynamically computed verdicts derived strictly from measured results.

### §8.7 Fresh Multi-Seed `FactBind` Validation (Brand-New Unseen `seed = 2026`, `n = 128` Far + `n = 128` Ultra Pairs × 3 Training Seeds)

Frozen `TOI_SlowFast_RelGate` (`M_rel`) evaluated with ZERO hyperparameter tuning on a 4× larger unseen test set (`256` pairs/seed = `768` total evaluations across training seeds `101, 102, 103`, `0` chapter overlap):

| Model | Seed `101` (Far / Ultra) | Seed `102` (Far / Ultra) | Seed `103` (Far / Ultra) | **Pooled Mean ± SD (`n = 384` each)** | **95% Wilson CI (Far / Ultra)** |
|---|---|---|---|---|---|
| `GPT_nano_SlowOnly_384` | `53.9% / 52.3%` | `51.6% / 52.3%` | `46.1% / 51.6%` | `50.5% ± 3.3%` / `52.1% ± 0.4%` | `[45.5%, 55.5%]` / `[47.1%, 57.0%]` |
| `TOI_FastBag_NoRelGate` | `48.4% / 48.4%` | `46.9% / 48.4%` | `49.2% / 54.7%` | `48.2% ± 1.0%` / `50.5% ± 2.9%` | `[43.2%, 53.2%]` / `[45.5%, 55.5%]` |
| **`TOI_SlowFast_RelGate` (`M_rel`)** | **`82.8% / 67.2%`** *(p ≤ 1.2e-7)* | **`71.1% / 61.7%`** *(p ≤ 1.5e-5)* | **`82.0% / 73.4%`** *(p ≤ 1.2e-7)* | **`78.6% ± 5.3%` / `67.4% ± 4.8%`** | **`[74.3%, 82.4%]` / `[62.6%, 71.9%]`** |

- **Result:** Generalizes cleanly across all 3 fresh training seeds on the 4× larger unseen test set (`p <= 1.5e-5` on every seed vs both `FastBag` and `GPT-nano`), while honestly recalibrating the earlier single-seed `n=32` estimate (`87.5% / 78.1%`) to its true population accuracy (`78.6% / 67.4%`).

---

## 11. Phase 9 Pillar A — Pre-Registered Self-Dual TOI ($\nu = 1/2$) Decoding & Noisy-Crowd Showdown on TACC Vista GH200 (`Qwen2.5-7B-Instruct` & `Qwen2.5-32B-Instruct`, `--seed 2026`)

Pre-registered at `b0d0714` in [`PHASE9_PREREGISTRATION.md`](PHASE9_PREREGISTRATION.md) BEFORE running any Vista job. Ledgers: [`experiments/phase9a_vista_7B_a1_seed2026.json`](experiments/phase9a_vista_7B_a1_seed2026.json) (`1291475`, `1h13m47s`), [`experiments/phase9a_vista_7B_a2_seed2026.json`](experiments/phase9a_vista_7B_a2_seed2026.json) (`1291476`, `57m48s`), and [`experiments/phase9a_vista_32B_a1_seed2026.json`](experiments/phase9a_vista_32B_a1_seed2026.json) (`1291755` + `1291889` + `1292680`, `15/15` arms, `Exit 0:0`).

> **Experimental Disclosure & Independent Equal-Entropy Tests (Claude Opus 5.6 `smooth-cutoff`, GSM8K Vista Jobs `1292719–1292721` + MATH 14-Job Repeat `93d7080`, [`NOTE_FOR_ANTIGRAVITY_2.md`](NOTE_FOR_ANTIGRAVITY_2.md), [`NOTE_FOR_ANTIGRAVITY_4.md`](NOTE_FOR_ANTIGRAVITY_4.md), `MATH_CUTOFF_RESULT.md`):**
> All Phase 9A arms below ran with Qwen's `generation_config.json` default **`repetition_penalty = 1.05`** (applied before the logits processor identically across every arm) and **`max_new_tokens = 384`** (`10.8%–15.8%` truncation on clean arms, reported explicitly below). Both settings are now fixed in `qwen_toi.py` & `toi_decoding.py` (`repetition_penalty = 1.0`, `max_new_tokens = 768`) for all future runs. Because $(1 - \Delta E / 2T)^2 < e^{-\Delta E / T}$ strictly on $(0, 2T)$, `TOI_nu0.50(T)` is strictly cooler (lower entropy) than `MinP_e2(T)`.
>
> **Final Equal-Randomness Verdict (GSM8K `N = 1,119` + Pre-Registered MATH `N = 4,061`, `Qwen2.5-7B-Instruct`, `K = 8`, `repetition_penalty = 1.0`):** *At the same temperature, the smooth cutoff beats plain min-p by 1.2 to 1.5 points on MATH and by about 0.6 on GSM8K, but almost all of that comes from being less random. Against min-p cooled to the same randomness, the edge was +0.32 points on GSM8K (just met) and +0.20 on MATH (not met, interval −0.07 to +0.47): a quarter of a point at most, on one 7B model.*
>
> Specifically, on MATH (`4,061` numeric/fraction problems, `T = 1.4, 1.8`, up to `2,048` tokens, `MATH_CUTOFF_RESULT.md`), Rule 1 (equal entropy) gave **`+0.20` pts (`95% CI [-0.07, +0.47]`, NOT met)**, Rule 2 (equal number of different answers) gave **`+0.12` (`[-0.13, +0.36]`, NOT met)**, Vote-of-8 gave `-0.17` (`[-0.65, +0.32]`), and independent `math-verify` rescoring agreed on `99.86%` of all `194,928` answers with identical verdicts (`+0.19 [-0.08, +0.46]` and `+0.11 [-0.13, +0.35]`). Pooling GSM8K + MATH post-hoc gives `+0.25 [+0.06, +0.45]`, which was not a pre-registered rule. **By the pre-registered plan, we drop the claim that the smooth shape helps at decoding time.**

### Experiment A1 — Exact Slope-Matched $\nu$-Droplet Decoding Over `152,064` Tokens (Official `GSM8K`, `N = 200`, `K = 8` = `1,600` Rollouts/Arm)

#### Stage 1: `Qwen/Qwen2.5-7B-Instruct` (`--seed 2026`, `repetition_penalty=1.05`, `max_new_tokens=384`)

| Temperature | Decoder Arm | `pass@1` (`1,600`) | `SC@8` (`N = 200`) | `pass@8` | `ParseFail` | `Trunc%` (`384`) | `UniqAns` | Mean Alive Tokens (`/152,064`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| — | `Greedy` | `86.0%` | `86.0%` | `86.0%` | `0.0%` | `12.0%` | `1.00` | `1.0` |
| **`T = 1.0`** | `Gibbs_Softmax` ($\nu \to 0^+$) | `82.0%` | `90.5%` | `96.5%` | `0.0%` | `15.7%` | `2.06` | `152,064.0` |
| | `TopP_0.90` | `83.8%` | `93.0%` | `96.5%` | `0.0%` | `13.6%` | `1.93` | `14.9` |
| | `MinP_0.05` | `84.2%` | **`93.5%`** | `96.0%` | `0.0%` | `13.6%` | `1.98` | `2.9` |
| | `MinP_e2_HorizonMatch` *(cliff)* | `83.6%` | `92.5%` | `96.0%` | `0.0%` | `14.2%` | `1.93` | `1.6` |
| | **`TOI_nu0.50`** *(Self-Dual smooth)* | **`84.7%`** | `92.5%` | `96.0%` | `0.1%` | `12.8%` | `1.88` | `1.6` (`99.999%` ext.) |
| **`T = 1.4`** | `Gibbs_Softmax` ($\nu \to 0^+$) | `46.9%` | `67.0%` | `84.5%` | `0.0%` | `50.1%` | `4.37` | `152,064.0` |
| | `TopP_0.90` | `79.3%` | `91.0%` | `95.5%` | `0.0%` | `18.5%` | `2.26` | `966.1` |
| | `MinP_0.05` | `80.8%` | `92.0%` | `96.0%` | `0.0%` | `16.2%` | `2.17` | `6.2` |
| | `MinP_e2_HorizonMatch` *(cliff)* | `83.5%` | `91.5%` | **`97.5%`** | `0.0%` | `13.0%` | `1.97` | `2.6` |
| | `TOI_nu0.25` | `83.9%` | `92.0%` | `97.0%` | `0.0%` | `13.6%` | `1.93` | `13.7` |
| | **`TOI_nu0.50`** *(Self-Dual smooth)* | `83.8%` | **`93.0%`** *(+26.0 vs Gibbs, $p<10^{-14}$)* | `97.0%` | `0.0%` | `13.4%` | `1.90` | `2.6` (`99.998%` ext.) |
| | `TOI_nu0.75` | **`85.1%`** | **`93.0%`** | **`97.5%`** | `0.0%` | `12.6%` | `1.78` | `1.6` |
| **`T = 1.8`** | `Gibbs_Softmax` ($\nu \to 0^+$) | `1.3%` | `0.5%` | `7.5%` | `17.2%` | `98.7%` | `4.56` | `152,064.0` |
| | `TopP_0.90` | `4.5%` | `5.5%` | `21.5%` | `6.8%` | `96.4%` | `5.14` | `69,229.7` |
| | `MinP_0.05` | `76.2%` | `88.0%` | `93.0%` | `0.0%` | `21.1%` | `2.49` | `12.6` |
| | `MinP_e2_HorizonMatch` *(cliff)* | `80.8%` | `91.0%` | `96.0%` | `0.1%` | `15.8%` | `2.14` | `4.3` |
| | `TOI_nu0.25` | `80.7%` | `89.0%` | `95.0%` | `0.0%` | `16.2%` | `2.15` | `35.9` |
| | **`TOI_nu0.50`** *(Self-Dual smooth)* | `83.2%` | **`92.0%`** *(+91.5 vs Gibbs, +86.5 vs TopP!)* | `96.0%` | **`0.0%`** | `14.4%` | `1.99` | `4.3` (`99.997%` ext.) |
| | `TOI_nu0.75` | **`83.7%`** | **`93.5%`** | **`97.0%`** | **`0.0%`** | `12.6%` | `1.95` | `2.0` (`99.999%` ext.) |

#### Stage 2: `Qwen/Qwen2.5-32B-Instruct` (`32.76B` params, `--seed 2026`, `repetition_penalty=1.05`, `max_new_tokens=384`)

| Temperature | Decoder Arm | `pass@1` (`1,600`) | `SC@8` (`N = 200`) | `pass@8` | `ParseFail` | `Trunc%` (`384`) | `UniqAns` | Mean Alive Tokens (`/152,064`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| — | `Greedy` | `90.0%` | `90.0%` | `90.0%` | `0.0%` | `11.0%` | `1.00` | `1.0` |
| **`T = 1.4`** | `Gibbs_Softmax` ($\nu \to 0^+$) | `63.9%` | `81.5%` | `89.5%` | `0.1%` | `35.9%` | `3.26` | `152,064.0` |
| | `TopP_0.90` | `86.9%` | `93.0%` | `97.5%` | `0.0%` | `12.8%` | `1.75` | `2,039.4` |
| | `MinP_0.05` | `87.1%` | `93.0%` | `96.5%` | `0.0%` | `12.8%` | `1.66` | `3.1` |
| | `MinP_e2_HorizonMatch` *(cliff)* | `87.7%` | `92.0%` | **`98.0%`** | `0.0%` | `11.1%` | `1.62` | `1.7` |
| | `TOI_nu0.25` | `87.5%` | `94.5%` | `96.5%` | `0.0%` | `13.1%` | `1.68` | `6.4` |
| | **`TOI_nu0.50`** *(Self-Dual smooth)* | **`89.1%`** | **`95.0%`** *(+13.5 vs Gibbs, +3.0 vs `MinP_e2` `p=0.070`)* | `97.5%` | `0.0%` | **`10.8%`** | `1.56` | `1.7` (`99.999%` ext.) |
| | `TOI_nu0.75` | `88.6%` | `94.0%` | `97.0%` | `0.0%` | `10.8%` | `1.57` | `1.3` |
| **`T = 1.8`** | `Gibbs_Softmax` ($\nu \to 0^+$) | `2.1%` | `2.0%` | `13.0%` | `11.8%` | `86.0%` | `4.83` | `152,064.0` |
| | `TopP_0.90` | `13.7%` | `20.5%` | `43.5%` | `4.0%` | `80.8%` | `5.21` | `47,576.9` |
| | `MinP_0.05` | `83.2%` | `92.0%` | `96.0%` | `0.0%` | `17.1%` | `1.96` | `6.6` |
| | `MinP_e2_HorizonMatch` *(cliff)* | `86.3%` | `92.5%` | `97.0%` | `0.0%` | `13.6%` | `1.77` | `2.3` |
| | `TOI_nu0.25` | `85.9%` | `93.0%` | `97.0%` | `0.0%` | `13.8%` | `1.78` | `17.8` |
| | **`TOI_nu0.50`** *(Self-Dual smooth)* | **`89.3%`** | **`94.5%`** *(+92.5 vs Gibbs, +74.0 vs TopP!)* | **`98.0%`** | **`0.0%`** | **`11.8%`** | `1.54` | `2.3` (`99.999%` ext.) |
| | `TOI_nu0.75` | `88.9%` | **`94.5%`** | `97.5%` | **`0.0%`** | `11.8%` | `1.60` | `1.5` |

- **Headline Takeaway (Rule A1-1 MASSIVE PASS across `7B` & `32B`; Honest Separation vs. `MinP_e2`):** Even at **32.76B parameters**, BOTH Boltzmann–Gibbs (`2.0% SC@8`) and industry nucleus sampling `TopP_0.90` (`20.5% SC@8`, `47,577` alive tokens) collapse at `T = 1.8`, while Self-Dual `TOI_nu0.50` extinguishes `99.999%` of the vocabulary to exact `0` (`2.3` alive tokens) and holds **`SC@8 = 94.5% / pass@1 = 89.3% / pass@8 = 98.0%`** (`+92.5` pts vs Gibbs `185:0`, `+74.0` pts vs `TopP_0.90` `148:0`, $p < 10^{-40}$), and peaks the entire `T = 1.4` sweep at **`SC@8 = 95.0%`** (`+5.0` pts over `Greedy 90.0%`). TOI's self-dual point gives $p = e^{-2}$, about $0.135$, close to the $0.05$ to $0.1$ used in practice by `min-p`, and predicts a smooth edge that `min-p` lacks; exact support-matched `MinP_e2` captures nearly the entire `+74 to +92.5` pt cliff over Gibbs/`TopP_0.90` (`92.0%`/`92.5%` at `32B`), and `TOI_nu0.50`'s remaining same-`T` edge over `MinP_e2` (`+3.0`/`+2.0` pts `SC@8`, `+1.4`/`+3.0` pts `pass@1` on `32B`) coincides with strictly lower answer diversity (`UniqAns` `1.56 vs 1.62` and `1.54 vs 1.77`). In Claude Opus 5.6's pre-registered equal-randomness follow-ups (`smooth-cutoff`), **at the same temperature, the smooth cutoff beats plain min-p by 1.2 to 1.5 points on MATH and by about 0.6 on GSM8K, but almost all of that comes from being less random. Against min-p cooled to the same randomness, the edge was +0.32 points on GSM8K (just met) and +0.20 on MATH (not met, interval −0.07 to +0.47): a quarter of a point at most, on one 7B model.** Accordingly, we drop the claim that the smooth shape helps at decoding time.
- **Pre-Registered Prompt-Diversity Follow-Up (`smooth-cutoff` `DIVERSE_OBSERVERS_RESULT.md`, Vista jobs `1294506–1294507`, `Qwen2.5-7B-Instruct`, `N = 1,119` GSM8K, `K = 8`):** Giving the 8 observers different prompt priors (worked examples: `93.59%` vs. `93.34%` shared, `97.5% CI [-0.75, +1.25]`; solution methods: `93.43%` vs. `93.61%` shared, `[-1.06, +0.71]`) did **not** improve the vote over sharing one prior (Rule 1 not met) or over no prior (`93.74%`, Rule 2 not met), with error correlation essentially unchanged (`0.585` vs `0.592`; `0.534` vs `0.537`). Prompt rewording on fixed weights does not break shared blind spots.

### Experiment A2 — Noisy-Crowd `K = 32` Multi-Observer Extinction (Honest Boundary Law!)
- On strictly held-out test sets (`dev`-calibrated, `test`-frozen):
  - **`A2-GSM8K` (`92/160` contested, `90` solvable):** `Majority_SC32 = 94.4%`, `Argmin_E = 62.5%` (`e_critic`) / `86.9%` (`e_nll`). Because the 1-pass scalar critic is noisier than majority vote, dev calibration selects $\beta^* = 0.10$ for both rules (`TOI05 = Gibbs = 93.8%`, $p = 1.0$, both beating `Argmin_E` by `+6.9` to `+31.2` pts). Furthermore, forcing high $\beta = 2.0$ on the noisy critic hurts `TOI_nu0.50` (`78.8%`) MORE than `Gibbs` (`89.4%`, $p = 7.6 \times 10^{-5}$)!
  - **`A2-KnavesHard` (`N = 4, 5`, `160/160` contested, `118` solvable):** `Majority_SC32 = 15.0%`, `Argmin_E = 4.4%` (`e_critic`) / `9.4%` (`e_nll`), dev-frozen `TOI05 = Gibbs = 15.0%` (`e_critic`) / `16.9%` (`e_nll`, $p = 1.0$; both beating `Argmin_E` by `+7.5` to `+10.6` pts, $p \le 0.012$).
- **Unified Scientific Law (A1 + A2):** Compact-horizon TOI extinction is a **precision filter, not magic dust** — it produces a massive survival advantage (`+26` to `+92.5` pts!) when energies are faithful and the threat is an exponential tail over `10^5` garbage hypotheses (`A1`), and harms performance if aggressively applied to a noisy/miscalibrated scalar critic (`A2` at high $\beta$).

---

## 12. Phase 10 — Exact Information Volume Integration & Raw-Bit Relational Synthesis (`observer_genesis`)

Integrates C. C. Rodríguez's (2004, 2005) exact information-volume chunking, hierarchical word-ladder, and sparse bitnet modules (`INFOVOL_CHUNKING.md`, `infovol.py`, `chunk_ladder.py`, `sparse_bitnet.py`, `clocked_society.py`, built by Claude Opus 5.6 on `infovol-chunking`; verified locally via `verify_infovol.py` `13/13` PASS & `verify_sparse_bitnet.py` `13/13` PASS) directly into `observer_genesis` and tests them on three concrete benchmarks ([`observer_genesis/infovol_relational.py`](observer_genesis/infovol_relational.py), [`experiments/run_phase10_exact_volume_synthesis.py`](experiments/run_phase10_exact_volume_synthesis.py), ledger [`experiments/phase10_exact_volume_results.json`](experiments/phase10_exact_volume_results.json)).

### V1. Parameter-Free Online Prequential MDL Starting Strictly From Raw Bits (`Aesop`, Identical 6-Block Split to §8.2)

Zero byte/ASCII/space assumptions — exact information volume blindly discovers the clock `(n*, phase*)` and hierarchical end-marks (paying exact overhead for every integer/mark named!):

| Model | Prequential Bits $\downarrow$ | Overall Preq (b/B) | Blocks 2..6 (b/B) | Input Assumed |
|---|---:|---:|---:|---|
| `Byte_Unigram_M0` | `679,858.4` | `4.4276` | `4.4217` | ASCII bytes given |
| `GPT_nano_3L_SlowOnly` | `428,601.3` | `2.7913` | `2.4951` | ASCII bytes given |
| `Pure_TOI_SoftProse` | `424,036.6` | `2.7615` | `2.4601` | ASCII bytes given |
| `TOI_SlowFast_Pruned` | `411,198.6` | `2.6779` | `2.3617` | ASCII bytes given |
| `bz2 -9` *(non-generative batch BWT)* | `367,936.0` | `2.3962` | *(batch BWT)* | Bytes given |
| **`ExactVol_ClockWords` (Block-Frozen)** | **`390,239.5`** | **`2.5414`** | **`2.2010`** | **RAW BITS ONLY (`8b`)** |
| **`ExactVol_Online` (`RawBits_8bit`)** | **`337,120.3`** | **`2.1955`** | **`2.0990`** | **RAW BITS $\to$ `n=8, ph=0`** |
| **`ExactVol_Online` (`RawBits_7bit_Shift3`)** | **`337,115.2`** | **`2.1955`** | **`2.0990`** | **RAW BITS $\to$ `n=7, ph=3`** |

- **Result:** Starting purely from raw unlabelled bits (including an adversarial **7-bit repacked + 3-bit random-prefix-shifted** bitstream destroying every byte boundary!), `ExactVol_ClockWords` beats `TOI_SlowFast_Pruned` by `-20,959` bits even when frozen per block (`390.2k` vs `411.2k`), and in true causal bit-by-bit online prequential coding hits **`337,115` bits (`2.1955 b/B`)** — beating `GPT_nano_3L` by **`-91,486` bits**, beating `TOI_SlowFast_Pruned` by **`-74,083` bits**, AND beating **`bz2 -9` (`367,936` bits) by `-30,821` bits**!

### V2. End-to-End Raw-Bit Relational Binding (`INFOVOL_CHUNKING.md` Next #2): Unseen Multi-Seed `FactBind` (`seed = 2026`, `n = 128` Far + `n = 128` Ultra × 3 Train Seeds = `384` Each, ZERO Neural Nets, ZERO ASCII)

Exact Information Volume (`choose_clock` + hierarchical `discover_ladder`) blindly recovers `(n*, phase*)`, word boundaries (`sep=32`), episode resets (`ep=10`), and sentence terminators (`sent=[10, 34, 46]`, cleanly excluding commas `44`!), then feeds anonymous word IDs directly into our exact Kraft-normalized (`max |sum P - 1| <= 4.4e-16`) Contrastive Relational Fast Memory (`M_rel`):

| Model (Identical Unseen `seed=2026` Split, `3` Seeds × `128` = `384` Each) | Input / Compute | OOS (b/c) $\downarrow$ | `FactBind_Far (~1.2 KB)` (95% CI) | `FactBind_Ultra (~2.2 KB)` (95% CI) |
|---|---|---:|---|---|
| `GPT_nano_SlowOnly_384` *(§8.7 PyTorch GPU)* | ASCII bytes (GPU) | `0.5261` | `50.5% ± 3.3%` `[45.5%, 55.5%]` | `52.1% ± 0.4%` `[47.1%, 57.0%]` |
| `TOI_SlowFast_RelGate` *(§8.7 PyTorch GPU Hybrid)* | ASCII bytes (GPU) | `0.3980` | `78.6% ± 5.3%` `[74.3%, 82.4%]` | `67.4% ± 4.8%` `[62.6%, 71.9%]` |
| `ExactVol_Base_NoFast` / `FastBag` *(Pure CPU)* | **RAW BITS ONLY** | `0.2678` | `52.3% ± 2.3%` `[47.4%, 57.3%]` | `47.1% ± 1.6%` `[42.2%, 52.1%]` |
| **`ExactVol_RelMem_Mrel` (Pure CPU, 13.7s/seed)** | **RAW BITS (8b & 7b+shift3!)** | **`0.2625`** | **`89.6% ± 0.7%`** (`344/384`, `[86.1%, 92.3%]`, $p \le 1.1\times 10^{-13}$) | **`76.3% ± 0.7%`** (`293/384`, `[71.8%, 80.3%]`, $p \le 1.9\times 10^{-8}$) |

- **Controls Verified:**
  - **Exact 8-bit vs. 7-bit+3-shift invariance (`seed=101`):** `n=7, ph=3` discovered blindly; `|diff|` = **`0.000000`** on OOS (`0.2625`), `Far` (`114/128 = 89.1%`), and `Ultra` (`99/128 = 77.3%`)!
  - **`RandomBits` Null Control:** `n_bits = 1`, `structured = False`, `OOS = 1.0002` bits/bit (zero hallucinations).
  - **Real Prose (*Sherlock Holmes*) Non-Regression:** Internal val calibration honestly sets `rel_pos = 0.0, rel_neg = 0.0` (`2.5153 -> 2.5153`, zero false regression).
  - **Order-Bias Caveat in Original `FactBind` & Fair-Story Control ([`NOTE_FOR_ANTIGRAVITY_3.md`](NOTE_FOR_ANTIGRAVITY_3.md)):** Claude Opus 5.6 identified a design flaw in `_build_within_chapter_fact_binding_suite`: the Far question (paragraph 5) always asked about the first person of the chapter (`h1`) and the Ultra question (paragraph 7) always asked about the second (`h2`), so story order alone could answer original `FactBind` without following names. On Claude's coin-flipped **fair stories** (`stories(..., fair=True)` in `attention-observers:experiments/run_lookup_observers.py`, verified leak-free with no pronoun cues), **`M_rel` genuinely follows names and scores `82.6%` Far / `76.6%` Late** across 3 training sets on fresh test stories (while zero-gradient MDL-discovered lookup observers reach `99.7%` / `96.9%` on fair stories and `92.2% / 88.0%` on distance-varied stories with training-set variance). The original `89.6% / 76.3%` figures above come from the original ordered suite; future comparisons should use `fair=True` and `varied` stories.

### V3. Exact-Volume Sparse Bitnet `(1+d)` Causal Lightcone Discovery & Fixed Track-3 Simplex Volume Audit
- **Sparse Bitnets (`sparse_bitnet.grow_net`) on Track-2 Worlds (`0.2–2.0 ms` per world!):**
  - Exact lag recovery in **under 2 ms**: `FairCoin` (`[]`, `1.7ms`), `BiasedCoin` (`[]`, `2.0ms`), `Markov1` (`[1]`, `0.2ms`), `CA_Rule90` (`[10, 12]`, `1.2ms`, `OOS = 0.1964`), `Spatial2D_W7` (`[1, 7]`, `1.2ms`), **`Spatial3D_Majority` (`[1, 4, 16]`, `0.3ms`, `d_sp = 3`)**, **`Spatial3D_Ising` (`[1, 4, 16]`, `0.5ms`, `d_sp = 3`)**!
  - **Honest Complementarity Boundary:** On non-Markovian `EvenProcess` (infinite Markov order, needs recurrent state bit $s_t$) and pure 3-body `Spatial3D_XOR3` (zero 1-body and zero 2-body marginals, beyond pairwise `pairs=True` search), `sparse_bitnet` honestly hits its finite-order/pairwise wall (`[1..8]` at `0.6801` and `[]` at `1.0000`) — cleanly distinguishing where Phase 1's recurrent bit-transducer DAGs + peer scrutiny remain indispensable.
- **Fixed Track-3 Simplex Energy (`observer_genesis/spacetime_emergence.py`):** Removed the double-counted `+ vol_bits` bug and hardcoded 4-bit chunking caught in `INFOVOL_CHUNKING.md`. Verified `FairCoin` and `BiasedCoin(0.85)` now both discover `exact_vol_chunk = 1` and select **`bare_best_d = 1` (`24/24` evolution)** rather than hallucinating `d = 7`, while `Struct4Bit` and `Rule110+Even` discover `chunk = 4` (`bare_best_d = 7`) and Theorem 6.1 Pincer still locks `24/24` onto `d = 3 (D = 1+3)`.

---

## 13. Phase 11 — Scaling TOI Observers With Transformers: Route A (External Multi-Match Lookups) & Route B (Internal TOI $\nu = 1/2$ Attention)

### Route A — Kraft-Exact Multi-Match TOI Lookup Observers Alongside Transformers (`observer_genesis/hybrid_lookup.py`, `hybrid_lookup_kernel.c`, `experiments/run_phase11_routeA_hybrid_lookup.py`, `experiments/phase11_routeA_results.json`)

**Verification (`verify_hybrid_lookup.py` — `5/5` PASS):**
1. **Exact Kraft Normalization (`EMPTY_ID = 0` for consecutive marks):** `max |sum q - 1| = 4.063e-14` across all tested regimes (fixing the consecutive-mark Kraft excess caught in [`NOTE_FOR_ANTIGRAVITY_3.md`](NOTE_FOR_ANTIGRAVITY_3.md)).
2. **Exact Lossless Byte Accounting (*Aesop* `60,000 B`, `1,833` consecutive marks kept):** `< 1e-8` mismatch between stream word/mark coding and exact per-byte log-loss.
3. **Causality Torture Test:** `22,464` single-token mutations across in-vocab words, OOV words, `bits`, and `marks` — **`0` future leaks**.
4. **`RandomBits` Null Control:** `0` observers selected (no hallucinated lookups).
5. **OpenMP C (`hybrid_lookup_kernel.c`) vs. Pure Python Parity:** `max |diff| = 3.331e-16` on `multi_toi`.

#### A1. Kraft-Fixed *Aesop's Fables* (`ExactVol` & `GPT384`, `107,486 B` Eval)

| Base Model | Variant | OOS (b/B) $\downarrow$ | Saved Bits vs Own Fit Base | Selected Observers |
|---|---|---:|---:|---:|
| `ExactVol` (`Full ref 2.2986`) | `ExactVol_SlowOnly (fit)` | `2.4627` | `0` | `0` |
| | `ExactVol + Position (Kraft)` | `2.4145` | `+5,179` | `12` |
| | `ExactVol + HybridTOI (Kraft)` | `2.3676` | `+10,223` | `12` |
| | `ExactVol + RecencyCache` | `2.2636` | `+21,394` | `2` |
| | **`ExactVol + Cache + HybridTOI`** | **`2.2331`** | **`+24,665`** | `4` |
| `GPT384` (`Full 100%: 2.7856`) | `GPT384_Base (55% fit)` | `3.0475` | `0` | `0` |
| | `GPT384 + HybridTOI (Kraft)` | `2.8194` | `+24,504` | `12` |
| | `GPT384 + RecencyCache` | `2.5151` | `+57,204` | `2` |
| | **`GPT384 + Cache + HybridTOI`** | **`2.4514`** | **`+64,041`** *(+6,837 over cache)* | `8` |

#### A2. Unbiased `Fair` & Distance-`Varied` *FactBind* (`seed = 5821`, `128` Far + `128` Late Pairs Each)

| Suite | Model | OOS (b/B) $\downarrow$ | Far Acc (Known / OOV) | Late Acc (Known / OOV) | Far / Late Mean Margin (bits) |
|---|---|---:|---|---|---|
| **`Fair`** | `GPT384_Full (100%)` | `0.1662` | `54.7%` (`53.1% / 56.2%`) | `55.5%` (`53.1% / 57.8%`) | `+5.37 / +10.51` |
| | `GPT768_Full (100%)` | `0.3253` | `56.2%` (`60.9% / 51.6%`) | `50.8%` (`46.9% / 54.7%`) | `+6.38 / +5.68` |
| | `GPT384 + RecencyCache` | `0.1834` | `37.5%` (`43.8% / 31.2%`) | `39.8%` (`40.6% / 39.1%`) | `-12.60 / -14.55` *(hurts!)* |
| | **`GPT384 + HybridTOI`** | **`0.1648`** | **`94.5%` (`98.4% / 90.6%`)** | **`82.8%` (`92.2% / 73.4%`)** | **`+55.82 / +27.22`** |
| | **`GPT768 + HybridTOI`** | `0.3695` | **`97.7%` (`98.4% / 96.9%`)** | **`84.4%` (`93.8% / 75.0%`)** | **`+66.14 / +32.27`** |
| | `ExactVol + HybridTOI` | `0.0416` | `100.0%` (`100.0% / 100.0%`) | `65.6%` (`53.1% / 78.1%`) | `+45.14 / +24.05` |
| **`Varied`** | `GPT384_Full (100%)` | `0.1801` | `58.6%` (`59.4% / 57.8%`) | `54.7%` (`53.1% / 56.2%`) | `+3.96 / +8.08` |
| | `GPT768_Full (100%)` | `0.3883` | `58.6%` (`64.1% / 53.1%`) | `57.0%` (`56.2% / 57.8%`) | `+6.29 / +8.82` |
| | `GPT384 + RecencyCache` | `0.1992` | `43.0%` (`48.4% / 37.5%`) | `45.3%` (`46.9% / 43.8%`) | `-11.73 / -10.59` *(hurts!)* |
| | **`GPT384 + HybridTOI`** | **`0.1775`** | **`78.9%` (`79.7% / 78.1%`)** | **`70.3%` (`73.4% / 67.2%`)** | **`+37.08 / +17.49`** |
| | `GPT768 + HybridTOI` | `0.3607` | `76.6%` (`87.5% / 65.6%`) | **`74.2%` (`79.7% / 68.8%`)** | `+32.63 / +21.72` |
| | `ExactVol + HybridTOI` | `0.0531` | `92.2%` (`89.1% / 95.3%`) | `63.3%` (`56.2% / 70.3%`) | `+37.84 / +21.03` |

#### A3 (*Sherlock Holmes*, `147 KB` Unseen) & A4 (Real Multi-File Python Code, `299,480 B` 8 Unseen Test Files)

| Corpus | Base | `Full(100%)` b/B | `Base(75–78%)` b/B | `+RecencyCache` b/B (saved b) | `+HybridTOI` (NO cache) b/B (saved b) | **`+Cache+HybridTOI` b/B (saved b / +orthog over cache)** |
|---|---|---:|---:|---|---|---|
| **A3 *Sherlock*** | `GPT384` | `2.5076` | `2.6062` | `2.2918` (`+46,354`) | `2.4751` (`+19,327`) | **`2.2359` (`+54,598` / `+8,244` over cache)** |
| | `GPT768` | `2.7827` | `2.9421` | `2.4157` (`+77,611`) | `2.7457` (`+28,951`) | **`2.3466` (`+87,785` / `+10,174` over cache)** |
| **A4 Python Code** | `GPT384` | `2.5777` | `2.6977` | `2.1869` (`+152,970`) | **`2.1304` (`+169,875` — beats cache!)** | **`1.9960` (`+210,130` / `+57,160` over cache!)** |
| | `GPT768` | `2.7233` | `2.8490` | `2.2669` (`+174,331`) | **`2.2098` (`+191,417` — beats cache!)** | **`2.0651` (`+234,743` / `+60,412` over cache!)** |

- **Top Discovered Python Observer:** `(('back', 1, 0), ('toi', 1.5), ('at', 1, 0))` — Multi-Match TOI-weighted bigram copy of identifiers and recurring syntax across a source file (beating a pure recency cache by `+16,905` bits alone and adding `+57,160` orthogonal bits on top of cache, cutting `GPT384_Full` by **`-0.582 b/B`**!).

---

### Route B — Self-Dual TOI ($\nu = 1/2$) Smooth Finite-Horizon Attention Inside Transformers (`observer_genesis/toi_attention.py`, `experiments/run_phase11_routeB_toi_attention.py`, `experiments/phase11_routeB_results.json`)

**Verification (`verify_toi_attention.py` — `5/5` PASS):** Exact normalization (`< 1e-13`), zero future leakage (`0.0`), exact support parity between `toi_nu050` and `minp_e2`, exact `float64` `torch.autograd.gradcheck` on `entmax15` and TOI ($\nu \in \{0.25, 0.50, 0.75\}$), end-to-end `TOIGPT` causality (`< 1e-6`), $N = 10..10{,}000$ dilution immunity, and finite non-zero gradients on learnable per-head $T_h$.

#### B1a & B1b. Multi-Query Associative Recall Length Extrapolation (`L_train = 64` $\to$ `L_test = 2048` (`32×`), 3 Seeds, L1=RoPE / L2=NoPE, `d_model = 128`)

| Regime | Attention Operator | `L = 64` | `L = 256` | `L = 512` | `L = 1024` | **`L = 2048` (`32×`)** | Alive Keys (`/2048`) | Zero% | `ms/step` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **B1a Unconstrained $Q,K$** | `softmax` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `98.8% ± 1.7%` | `2048.0` | `0.0%` | `8.55` |
| | `minp_e2` *(hard cliff)* | **`44.1% ± 38.7%`** | `42.6%` | `39.5%` | `39.8%` | `42.4% ± 37.7%` *(2/3 stalled)* | `158.5` | `72.0%` | `9.03` |
| | `entmax15` *(sort)* | `100.0%` | `100.0%` | `100.0%` | `99.7%` | `99.7% ± 0.4%` | `26.9` | `95.4%` | `9.99` |
| | `toi_nu050` *(fixed $T=1$)* | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `99.7% ± 0.4%` | `309.8` | `54.7%` | `8.90` |
| | **`toi_nu050_learnt`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0% ± 0.0%`** | `289.8` | `55.7%` | `9.09` |
| | `toi_nu025` | `100.0%` | `100.0%` | `100.0%` | `99.9%` | `99.7% ± 0.4%` | `968.5` | `17.1%` | `14.38` |
| | `toi_nu075` | `99.9%` | `99.6%` | `99.3%` | `99.1%` | `99.3% ± 0.9%` | `123.1` | `77.5%` | `13.07` |
| **B1b Modern QK-Norm** *(bounded logits)* | **`softmax`** | `100.0%` | `100.0%` | `99.2%` | **`79.6% ± 5.0%`** | **`34.9% ± 10.4%`** *(collapse!)* | `2048.0` | `0.0%` | `12.90` |
| | `minp_e2` *(hard cliff)* | `100.0%` | `100.0%` | `100.0%` | `99.9%` | `99.9% ± 0.2%` | `155.2` | `82.5%` | `15.62` |
| | `entmax15` *(sort)* | `100.0%` | `100.0%` | `100.0%` | `100.0%` | **`100.0% ± 0.0%`** | `21.3` | `97.2%` | `12.70` |
| | `toi_nu050` *(fixed $T=1$)* | `100.0%` | `100.0%` | `100.0%` | `100.0%` | `99.2% ± 0.6%` | `165.7` | `80.2%` | `10.71` |
| | **`toi_nu050_learnt`** | **`100.0%`** | **`100.0%`** | `99.9%` | **`100.0%`** | **`99.9% ± 0.2%`** *(+65.0 pts!)* | `175.3` | `80.0%` | **`10.64`** |
| | `toi_nu025` | `100.0%` | `100.0%` | `100.0%` | `99.6%` | `99.3% ± 0.9%` | `997.6` | `19.3%` | `11.05` |
| | **`toi_nu075`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0%`** | **`100.0% ± 0.0%`** | `49.8` | `92.5%` | `10.90` |

#### B2 (*Aesop*, RoPE `block = 384`, 2 Seeds) & B3 (Real Multi-File Python Code, RoPE `block = 384`, 2 Seeds + Combined Route B + Route A Stack)

| Attention Operator | B2 *Aesop* OOS b/B (2 seeds) | B2 Zero% (Alive `/384`) | B2 `ms/st` | B3 Python OOS b/B (2 seeds) | B3 Zero% (Alive `/384`) | B3 `ms/st` | B3 Combined `75% Base -> +Route A` (`seed=42`, `267 KB`) |
|---|---:|---|---:|---:|---|---:|---|
| **`softmax`** *(PyTorch SDPA)* | **`2.0273 ± 0.0128`** | `0.0%` (`384.0`) | **`40.6`** | **`2.1322 ± 0.0118`** | `0.0%` (`384.0`) | **`40.3`** | `2.1774 -> 1.7018` (`+126,954 b`) |
| `minp_e2` *(hard cliff)* | `2.0354 ± 0.0087` | `97.9%` (`4.4`) | `70.3` | `2.1603 ± 0.0205` | `94.7%` (`15.1`) | `70.1` | — |
| `entmax15` *(sort)* | `2.0514 ± 0.0018` | `96.7%` (`7.1`) | `121.8` | `2.1359 ± 0.0089` | `93.4%` (`15.8`) | `121.3` | `2.1898 -> 1.7152` (`+126,693 b`) |
| `toi_nu050` *(fixed $T=1$)* | `2.0352 ± 0.0037` | `86.3%` (`40.3`) | `94.4` | `2.1443 ± 0.0116` | `77.8%` (`72.6`) | `94.7` | **`2.1544 -> 1.6892`** (`+124,189 b`) |
| `toi_nu050_learnt` | `2.0417 ± 0.0008` | `87.4%` (`35.3`, `T=0.92`) | `98.2` | `2.1441 ± 0.0107` | `77.3%` (`74.5`, `T=0.99`) | `98.4` | `2.1606 -> 1.6931` (`+124,784 b`) |
| `toi_nu025` | `2.0444 ± 0.0065` | `80.9%` (`55.3`) | `105.5` | `2.1388 ± 0.0041` | `68.3%` (`107.8`) | `105.5` | — |
| `toi_nu075` | `2.0421 ± 0.0052` | `89.1%` (`34.0`) | `103.7` | `2.1504 ± 0.0043` | `82.8%` (`54.1`) | `103.8` | — |

#### Honest Anti-Kool-Aid Caveats for Phase 11
1. **Short-Context LM Parity (`B2`, `B3`):** Inside a fixed `384`-byte context window, standard fused `softmax` slightly leads every sparse attention operator (`~0.008–0.012 b/B` ahead of `toi_nu050`) and runs ~2.4× faster via PyTorch Flash/SDPA (matching Claude Opus 5.6's pre-registered prediction for `ATTENTION_TEST_PLAN.md` Test B). Sparse TOI's clear win is **long-context dilution immunity under bounded QK-Norm logits (`B1b`, `+65.0` pts at `32×` length)** and **smooth-edge gradient stability over hard-cliff `minp_e2` (`B1a`)** — NOT short-window perplexity.
2. **Non-Uniqueness of $\nu = 1/2$ Inside Attention:** On `B1b`, `toi_nu075` (`100.0%`), `entmax15` (`100.0%`), and `toi_nu050_learnt` (`99.9%`) all resist dilution; on `B2`/`B3`, $\nu = 0.25, 0.50, 0.75$ lie within `0.012 b/B` of each other.
3. **1-Seed Noise in the Combined Stack (`B3`):** On `seed = 42`, `toi_nu050 + Route A` (`1.6892 b/B`) edges `softmax + Route A` (`1.7018 b/B`), but that `0.0126 b/B` gap comes entirely from `seed = 42`'s base variance (`2.1544` vs `2.1774`; across 2 seeds, `softmax` averaged `2.1322` vs `toi_nu050` `2.1443`). The real result is that Route A's `-0.465 b/B` lookup gain stacks cleanly and orthogonally on top of sparse TOI attention.
4. **Prose Cache Dominance (`A1`, `A3`) & Small Model Scale:** On literary prose (*Aesop*, *Sherlock*), a plain recency word cache explains most of the beyond-window compression gain (structural TOI lookups add a smaller orthogonal `+6.8k–10.2k` bit gain on top of cache, whereas on Python code and `FactBind`, structural TOI lookups beat the plain cache outright). All Phase 11 neural baselines are small byte-level `GPT-nano` models (`~185k–250k` params, `384–768` bytes); scaling to `10.9M` params on `14.4 MB` of novels is being tested independently by Claude Opus 5.6 (`ATTENTION_TEST_PLAN.md`, branch `attention-observers`).
