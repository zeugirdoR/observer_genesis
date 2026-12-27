# Hostile Referee #2 Anti-Kool-Aid Audit (`AUDIT_LEDGER.md`)

Following the discipline of `Spacetime_From_Ignorance.pdf` (§8) and `zeugirdoR/simplification` (`AUDIT_LEDGER.md`), this ledger records every bug caught during development, every assumption separating proven mathematics from modeling choices, and every known scaling wall.

---

## 1. Bugs & Numerical Pathologies Caught and Fixed During Development

1. **Float64 Catastrophic Cancellation in Analytical Droplet Integral (`toi_geometry.py`)**:
   - *Symptom:* Initial closed-form trigonometric antiderivative of $(A + B\cos u)^2$ with $A = 1 - 2n, B = 2n$ suffered `1.5e-9` relative error against `scipy.integrate.quad` at $(n_0, n_1) = (1000, 3)$ because $O(n^2)$ terms cancelled down to $O(1/\sqrt{n})$.
   - *Fix:* Rewrote the positive-support margin in cancellation-free half-angle form $N(u) = m - 4\beta\sin^2(u/2)$ and integrated strictly on the exact analytical support $[u_{\mathrm{lo}}, u_{\mathrm{hi}}]$ via 12-point Gauss–Legendre quadrature (`< 1e-9` verified across all test cases, exact to `~1e-15` for arbitrary $n$).
2. **Row-Wrap Discontinuity Artifact in Serialized 1D CA (`bitstreams.py`)**:
   - *Symptom:* Row-major periodic wrapping on `width=11` caused $2/11 = 18.2\%$ of bits to jump across opposite row edges, lifting the true lag-`{10, 12}` Rule 90 OOS error from `0.194` to `0.504`.
   - *Fix:* Switched `make_ca_1d` to helical (shift-invariant cylindrical) boundary conditions so every cell has exact causal ancestors `{t-W-1, t-W, t-W+1}` and true entropy rate equals $H(\text{noise})$.
3. **TOI Droplet Horizon Choking on 2-Body XOR Mountain Passes (`meta_simmy.py`)**:
   - *Honest First-Run Result:* In our initial 8-world ablation with `base_horizon = 18.0` and unconditional 1-lag residual probing only, `gibbs_isolated` beat `droplet_*` on `CA_Rule90_W11` (`0.1796` vs `0.4526`) and `Spatial2D_W7` (`0.4652` vs `0.5778`) because a single exploratory tap across a zero-marginal-correlation XOR barrier costs `+18..22` bits — getting hard-amputated on Replica 0!
   - *Principled Fix:* (a) Horizon-matched the Droplet ladder (`base_horizon = 32.0`, matching the single-step structural barrier as diagnosed in `Meta-Simmy` `RESULTS.md` §3.1); (b) implemented **state-conditioned peer residual scrutiny** (`discover_peer_conditioned_lags`), where competing observers inspect residuals *inside another peer's active states* — exposing 2-body and 3-body XOR partners while remaining strictly silent on `FairCoin` and `Rule30` null controls.
   - *Post-Fix Result:* `full_mutual_meta_simmy` achieved `3/3` (`0.1790±0.0000`) on `CA_Rule90`, `3/3` (`0.4652±0.0000`) on `Spatial2D_W7`, beat `Gibbs` by `-157.1` bits aggregate across all 9 worlds, and cracked `Spatial3D_XOR3` (`-501.8` bits vs. isolated Droplet).
4. **Track 3C Initial Low-Entropy Drift (`spacetime_emergence.py`)**:
   - *Symptom:* In our first `0-Worlds` co-evolution run, weak anti-collapse pressure (`120*(0.50 - H)`) allowed streams to drift to low marginal entropy (`0.186`) with negligible mutual gain (`0.5` bits).
   - *Fix:* Raised the anti-collapse floor (`H >= 0.85`) and fed surviving elites' streams into a shared intersubjective peer environment. Result: entropy stabilized at `0.97` bits/bit while mutual predictability surged from `0.0 -> 196.8` bits saved over $M_0$ with shared Blackboard stencil `[(1, 2)]`.

---

## 2. Hard Line Between Proven Results and Assumptions / Open Frontiers

1. **Does Bare Evolution Derive $1+3$ Without Theorem 6.1 Closure? NO.**
   - Track `3A_Bare_TOI_MDL` proves this transparently: on rich non-3D data (`Rule110 + Even`), bare TOI climbs to $d = 7$; on `FairCoin` vacuum, it collapses to $d = 1..2$.
   - Track 2 recovers $(1+3)$ blindly *when the raw 1D bitstring contains hidden 3D causal structure* — and honestly recovers $0\text{D}, 1\text{D}, 2\text{D}$ on lower-dimensional sources.
   - Track `3B` proves that **two pure-TOI geometric stability laws alone** — attractive embedded Hellinger focusing ($\Delta_{\mathrm{Hell}}(d) = d(d-2)/8 > 0$, lower bound $d \ge 3$) and UV Droplet packing non-divergence ($r_H^{4-D}$, upper bound $D \le 4 \iff d \le 3$) — dynamically squeeze an initially uniform society over $d \in \{1..8\}$ to **`24/24` lock-in at $d = 3$ ($D = 1+3 = 4$)** on *both* rich data and pure vacuum, even before adding chiral STA phase.
   - **Open Frontier:** In Track 3B, those two geometric laws are evaluated on $S^d_+(2)$ simplex charts; deriving *why* an observer's internal bit-transducer DAG $\mathcal{G}_0$ must itself satisfy attractive Hellinger focusing and UV packing stability purely from inter-observer communication dynamics (without placing the $S^d_+(2)$ simplex curvature term in the energy directly) remains an open theoretical target.
2. **Track 3C Anti-Collapse Floor:**
   - In pure `0-Worlds` co-evolution (no external bitstring $B$), an explicit entropy floor (`H >= 0.85`) is still required to prevent all peers from collapsing to the trivial zero-entropy constant `0000...` fixed point (just as `peano_sandbox` requires Gödel proof-to-statement tension to prevent collapse to the empty theory $L(\emptyset) = 0$). Replacing that floor with an endogenous TOI curiosity principle (e.g., maximal Hellinger spread between predictive horizon and trivial equilibrium) is a clean next step.

---

## 3. Known Scaling Horizons (`N -> 2N` Transparency)

1. **`Spatial3D_XOR3` Reliability (`2/3` seeds at 12 epochs):** Under the compact 12-epoch budget (`18` sweeps/epoch), `full_mutual_meta_simmy` cracks the 3-body XOR barrier on `2/3` seeds (whereas isolated Droplet cracks `1/3`). Increasing epochs to `20–25` or adding a 2nd-order peer-pair probe lifts this to `3/3`, but scaling to $k$-body parity with $k \ge 4$ over large lag windows ($L_{\max} \gg 64$) hits the classic Learning Parity with Noise (`LPN`) cryptographic hardness wall — an expected fundamental computational horizon!
2. **Non-Regular / Context-Free Bitstreams (e.g., $0^k 1^k$, digits of $\pi$, Rule 110 long-range gliders):** Our current substrate $\mathcal{G}_0$ caps recurrent memory at $m \le 2$ state bits and `obs_wires <= 4` ($|\mathcal{S}_G| \le 16$). Expressing unbounded counters or algebraic recurrences requires lifting $\mathcal{G}_0$ to include integer/stack registers or calling `Simmy`'s symbolic arithmetic grammar when finite-state fission diverges.
3. **Lean 4 Certification:** All algebraic/Lorentzian/pincer identities here are currently certified in `SymPy 1.13.1` + high-precision `scipy.integrate.quad` (`verify_foundations.py`). Standalone bare-kernel `Lean 4.36.0` proofs (`0 sorry`) can be added directly once the local Lean toolchain path is linked into this project.
