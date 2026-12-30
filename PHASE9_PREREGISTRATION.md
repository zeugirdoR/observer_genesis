# Phase 9 Pre-Registration: Testing Self-Dual TOI ($\nu = 1/2$) Horizon Extinction vs. Boltzmann–Gibbs ($\nu \to 0^+$) on Pretrained `Qwen2.5`

**Committed BEFORE launching any TACC Vista GH200 (`7B` or `32B`) job.**
All experimental parameters, baselines, seeds, and pass/fail decision rules below are frozen prior to running Vista Stages 2–3.

---

## 1. Scientific Motivation (Why Phase 8 Was Null on $\nu = 1/2$, and What Phase 9A Tests)

In Phase 8 (824 Vista GH200 Knights & Knaves puzzles across `1.5B`, `7B`, and `32B`), the TOI competing-observer ensemble beat compute-matched `SC@32` (`+26.8` to `+34.8` pts, $p < 10^{-30}$) and `Critic-Only Random-K` (`+5.5` pts overall $p = 0.0487$, `+10.0` pts on $N \in \{4,5,6\}$ $p = 0.0046$), **but Self-Dual `TOI Droplet (nu = 1/2)` tied slope-matched `Boltzmann–Gibbs` and `Argmin E` on `824 / 824` puzzles (`0` disagreements, $p = 1.0$)**.

The mathematical reason was clear and honest: because the per-sentence critic was `96.5%–100.0%` accurate, only the true assignment achieved $E \approx 0$ while every rival had $E \gg 1$, so *any* monotone energy rule selected the unique zero-error survivor. As Claude Opus 5.6 wrote in `REFEREE_REPORT_PHASE8.md` §4.4:

> *"A real test needs a prediction that differs in kind, such as many observers with widely spread energies, where exact extinction and an exponential tail lead to different decisions."*

Phase 9 Pillar A tests **two distinct, large-$K$, wide-energy regimes** where compact-support Horizon Extinction ($w = 0$ identically outside $r_H$) genuinely differs in kind from infinite exponential Boltzmann–Gibbs tails ($w = e^{-\beta \Delta E} > 0$ everywhere):

---

## 2. Exact Slope-Matched Mathematical Family

Given non-negative energies $\Delta E_i = E_i - E_{\min} \ge 0$ and inverse temperature $\beta = 1/T > 0$:
$$w_{\nu,\beta}(i) = \left[1 - \nu\beta\,\Delta E_i\right]_+^{1/\nu}, \qquad r_H(\nu, \beta) = \frac{1}{\nu\beta} = \frac{T}{\nu}.$$
- **Exact matched local slope at $\Delta E = 0$:** $\left.\frac{d\log w_{\nu,\beta}}{d\Delta E}\right|_0 = -\beta = -1/T$ identically for Boltzmann–Gibbs ($\nu \to 0^+$) and every $\nu > 0$ (verified numerically to $< 10^{-3}$ in `verify_exact_slope_and_horizon_equivalence()`).
- **Exact analytical bridge to `Min-p` (ICLR 2025):** At Self-Dual TOI ($\nu = 1/2$), the exact Horizon Extinction boundary $\Delta E_v < 2T$ is **token-for-token identical** to a `Min-p` threshold of $p_{\min} = e^{-2} \approx 0.135335$ applied to the temperature-$T$ softmax!
  - `MinP_e2_HorizonMatch` keeps the **EXACT same surviving token set** as `TOI_nu0.50` using a **discontinuous Gibbs cliff** ($e^{-\Delta E/T}$ inside, hard drop from $e^{-2}$ to $0$ at the boundary).
  - `TOI_nu0.50` uses a **$C^1$-smooth quadratic taper** $[1 - \Delta E / (2T)]_+^2$ that vanishes with zero slope at the exact same horizon!
  - Comparing `TOI_nu0.50` directly against `MinP_e2_HorizonMatch` cleanly isolates **TOI's smooth Droplet geometry** from simple hard truncation!

---

## 3. Experiment Protocols (Frozen Before Vista)

### Experiment A1 — Exact Slope-Matched $\nu$-Droplet Decoding Over `Qwen2.5`'s `152,064`-Token Vocabulary
- **Benchmark:** Official `GSM8K` test split (`data/gsm8k_test.json`), fresh unseen shuffle **`--seed 2026`**, `N = 200` problems (`N = 20` on Stage 0 local `1.5B` dev `seed = 42`), `K = 8` samples/problem (`max_new_tokens = 384`).
- **Temperatures:** `T ∈ {1.0, 1.4, 1.8}` (standard reasoning, elevated exploration, high-temperature tail-stress regime).
- **Arms (`1 + 3 × 7 = 22` total):**
  1. `Greedy`
  2. `Gibbs_Softmax` ($\nu \to 0^+$, matched slope $\beta = 1/T$)
  3. `TopP_0.90` (industry nucleus baseline at matched $T$)
  4. `MinP_0.05` (published ICLR 2025 strong baseline at matched $T$)
  5. `MinP_e2_HorizonMatch` (exact $e^{-2}$ discontinuous cliff matching `TOI_nu0.50`'s token support!)
  6. `TOI_nu0.25` (horizon $4T$, smooth quartic taper, matched slope)
  7. **`TOI_nu0.50` (Self-Dual TOI, horizon $2T$, smooth quadratic taper, matched slope)**
  8. `TOI_nu0.75` (horizon $4T/3$, smooth $4/3$-power taper, matched slope)
- **Logged metrics:** `pass@1`, `SC@8`, `pass@8`, `parse_fail_rate`, `trunc_rate`, `mean_unique_valid`, `mean_alive_tokens`, `mean_extinct_pct`, `gen_tokens`, exact paired McNemar $p$-values, and arm-level JSONL records.

### Experiment A2 — Noisy-Crowd `K = 32` Multi-Observer Extinction (Directly Answering Opus §4.4)
- **Benchmarks:**
  1. **`A2-GSM8K`:** Fresh `N = 240` GSM8K problems (`n_dev = 80`, strictly held-out `n_test = 160`, `--seed 2026`), `K = 32` diverse chains sampled neutrally with `TopP_0.90` at `T = 1.35`.
  2. **`A2-KnavesHard`:** Fresh `N = 240` hard Knights & Knaves puzzles (`N = 4` and `N = 5`, high disagreement with strong `pass@32` solvability! `n_dev = 80`, strictly held-out `n_test = 160`, `--seed 2026`), `K = 32` chains sampled neutrally with `TopP_0.90` at `T = 1.05`.
- **Two Genuinely Continuous Individual-Chain Energy Channels (NO Python sentence constraint loop!):**
  1. `E_critic`: single-pass whole-chain verification surprisal $-\log P(\text{YES} \mid q, \text{chain})$ scored independently for all `32` chains.
  2. `E_nll`: intrinsic length-normalized mean token NLL of each individual chain under `Qwen2.5`.
- **Strict Zero-Leakage Calibration:** On `dev`, independently choose the best scalar $\beta^*$ on the fixed grid `{0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0}` for `Gibbs` AND for each `TOI_Droplet(nu ∈ {0.25, 0.50, 0.75, 1.00})`. Freeze ALL constants and evaluate on strictly held-out `test` (comparing BOTH exact slope-matched $\beta$ AND unconstrained best-vs-best so `Gibbs` is NEVER handicapped!).

---

## 4. Pre-Registered Pass / Fail Decision Rules

| Rule | Claim | Stands ONLY IF | Otherwise Report Honestly |
|---|---|---|---|
| **Rule A1-1** | **Compact-horizon extinction beats Boltzmann–Gibbs decoding at matched slope** | At $T = 1.4$ or $T = 1.8$, `TOI_nu0.50` beats `Gibbs_Softmax` on `SC@8` with paired McNemar $p < 0.05$ AND strictly lower `parse_fail_rate` | *"Compact-horizon TOI decoding does not outperform Boltzmann–Gibbs at matched slope on GSM8K."* |
| **Rule A1-2** | **Smooth quadratic TOI taper ($\nu = 1/2$) beats discontinuous hard truncation (`MinP_e2`) / `TopP_0.90`** | `TOI_nu0.50` beats `MinP_e2_HorizonMatch` (and matches or beats `TopP_0.90` & `MinP_0.05`) on `SC@8` or `pass@8` with paired McNemar $p < 0.05$ | *"Finite-horizon support extinction ($\Delta E < 2T \iff \text{min\_p} = e^{-2}$) accounts for the gain over Gibbs; TOI's smooth quadratic taper matches (or trails) discontinuous `Min-p` / `Top-p`."* |
| **Rule A1-3** | **Self-dual $\nu = 1/2$ is uniquely favored over $\nu \in \{0.25, 0.75\}$** | `TOI_nu0.50` outperforms both `TOI_nu0.25` and `TOI_nu0.75` (or achieves best `SC@8`–`pass@8` trade-off without higher `parse_fail_rate`) | *"A broad band of finite-support $\nu$ values works similarly; $\nu = 1/2$ is competitive rather than uniquely superior."* |
| **Rule A2-1** | **Noisy-crowd `K = 32` TOI extinction beats Boltzmann–Gibbs, `Argmin E`, and `Majority`** | On held-out `test` (constants frozen from `dev`), `TOI_Droplet_nu0.50` beats `Gibbs_SlopeMatched`, `Gibbs_DevOpt`, `Argmin_E`, AND `Majority_SC32` with paired McNemar $p < 0.05$ | *"In a $K=32$ noisy-crowd ensemble with continuous energies, TOI Droplet weighting is not statistically distinguished from dev-tuned Boltzmann–Gibbs / Majority / Argmin E."* |

---

## 5. Execution Staging (Strict Budget Discipline)

1. **Stage 0 (Local RTX 4070, `Qwen2.5-1.5B-Instruct`, `seed = 42`):** Small smoke/dev run (`A1: N=20, K=8, T=1.0,1.4,1.8`; `A2-GSM8K: dev=12, test=24, K=16`) verifying exact slope math, GPU throughput, JSONL `--resume`, and non-trivial energy spread.
2. **Stage 1 (TACC Vista GH200 `-p gh`, `Qwen2.5-7B-Instruct`, fresh `--seed 2026`):** Full pre-registered `A1 (N=200, K=8, T=1.0,1.4,1.8)` + `A2-GSM8K (80/160, K=32)` + `A2-KnavesHard (80/160, K=32)` in batched mode (`--batch-size 128`).
3. **Stage 2 (TACC Vista GH200 `-p gh`, `Qwen2.5-32B-Instruct`, fresh `--seed 2026`):** Run whichever experiment(s) pass their Stage 1 gate (or full `A1` if `7B` shows clean separation at high $T$, plus `A2` if `7B` passes or shows informative near-threshold signal!).

---

## 6. Post-Run Verdict Ledger (`Qwen2.5-7B-Instruct` Complete; `Qwen2.5-32B-Instruct` A1 Running!)

*Pre-registered rules committed at `b0d0714` BEFORE any Vista `7B` or `32B` job ran. Complete ledgers synced locally: [`experiments/phase9a_vista_7B_a1_seed2026.json`](experiments/phase9a_vista_7B_a1_seed2026.json) (`1291475`, `1h13m47s`, `Exit 0:0`) and [`experiments/phase9a_vista_7B_a2_seed2026.json`](experiments/phase9a_vista_7B_a2_seed2026.json) (`1291476`, `57m48s`, `Exit 0:0`).*

| Rule | `Qwen2.5-7B-Instruct` Verdict (`--seed 2026`) | Measured Numbers |
|---|---|---|
| **Rule A1-1** *(TOI $\nu=1/2$ vs. Boltzmann–Gibbs at matched slope)* | **MASSIVE PASS** | **`T=1.4`:** `SC@8 = 93.0%` vs `Gibbs 67.0%` (**`+26.0` pts**, `53:1`, $p < 10^{-14}$), `pass@1 = 83.8%` vs `46.9%` (`+36.9` pts), `pass@8 = 97.0%` vs `84.5%`.<br>**`T=1.8`:** `SC@8 = 92.0%` vs `Gibbs 0.5%` (**`+91.5` pts**, `183:0`, $p < 10^{-54}$), `pass@1 = 83.2%` vs `1.3%`, `parseFail = 0.0%` vs `17.2%` (`4.3` alive tokens vs `152,064`, `99.997%` extinct!). |
| **Rule A1-2** *(Smooth quadratic TOI vs. `TopP_0.90`, `MinP_0.05`, & support-matched `MinP_e2`)* | **CRUSHES `TopP_0.90`; TIES `MinP_e2` ON `SC@8` (+2.4 pt `pass@1` edge)** | **`T=1.8` vs `TopP_0.90`:** `SC@8 = 92.0%` vs `5.5%` (**`+86.5` pts**, `173:0`, $p < 10^{-51}$; `TopP_0.90` explodes to `69,230` alive tokens!).<br>**`T=1.8` vs `MinP_0.05`:** `SC@8 = 92.0%` vs `88.0%` (`+4.0` pts, $p = 0.096$), `pass@1 = 83.2%` vs `76.2%` (`+7.0` pts).<br>**`T=1.8` vs exact support-matched `MinP_e2`:** `SC@8 = 92.0%` vs `91.0%` (`+1.0` pt, $p = 0.754$), `pass@1 = 83.2%` `[81.3, 84.9]` vs `80.8%` `[78.8, 82.7]` (`+2.4` pts; strictly higher `pass@1` at all 3 temperatures `T=1.0, 1.4, 1.8`). **Honest conclusion:** Finite-horizon support extinction ($\Delta E < 2T \iff \text{min\_p} = e^{-2}$) accounts for virtually the entire `+86 to +92` pt survival cliff over Gibbs and `TopP_0.90`; TOI's smooth quadratic taper $(1-u)_+^2$ adds a modest consistent `pass@1` polish over hard-cliff `MinP_e2` without reaching `p < 0.05` on `SC@8`. |
| **Rule A1-3** *(Is $\nu = 1/2$ uniquely optimal across $\nu \in \{0.25, 0.50, 0.75\}$?)* | **HONEST: BROAD COMPACT BAND (`0.50` & `0.75` both strong)** | All compact-horizon $\nu \in \{0.25, 0.50, 0.75\}$ prevent collapse (`89.0%–93.5%` vs `Gibbs 0.5%` at `T=1.8`). At `T=1.0`, `nu=0.50` (`92.5%`) edges `0.25` (`90.5%`) and `0.75` (`90.5%`); at `T=1.8`, tighter `nu=0.75` (`93.5%`, `2.0` alive) edges `nu=0.50` (`92.0%`, `4.3` alive, $p = 0.453$) and `nu=0.25` (`89.0%`, `35.9` alive). |
| **Rule A2-1** *(Noisy-crowd `K=32` TOI vs. Gibbs, `Argmin E`, & `Majority`)* | **HONEST NULL (`0/160` disagreements at dev-frozen $\beta^*$)** | Across both `A2-GSM8K` (`92/160` contested) and `A2-KnavesHard N=4,5` (`160/160` contested, `118` solvable), the 1-pass scalar critic was noisier than majority vote (`Argmin_E = 4.4%` vs `Majority = 15.0%` on Knaves; `62.5%` vs `94.4%` on GSM8K), so dev calibration picked minimum weight $\beta^* = 0.10$ (`TOI05 = Gibbs`, $p = 1.0$, both beating `Argmin_E` by `+7.5` to `+31.2` pts, $p \le 0.012$). Crucially, at high $\beta \in [1.5, 4.0]$ on a *noisy* critic (`A2-GSM8K` `e_critic`), hard extinction hurts (`Gibbs 89.4% > Droplet 78.8%` at $\beta = 2.0$, $p = 7.6 \times 10^{-5}$) — exposing the exact boundary law: compact-horizon extinction wins massively when energies are faithful against a huge garbage tail (`A1`), and hurts when aggressively trusting a noisy/miscalibrated critic (`A2`). |

**Stage 2 Decision (Strictly Following §5 Budget Rules):** Because `A1` passed `Rule A1-1` decisively (`+26.0` to `+91.5` pts) while `A2` was an honest null, we skipped `32B` on `A2` and launched **`Qwen/Qwen2.5-32B-Instruct`** exclusively on **`A1` (`N = 200`, `K = 8`, `T = 1.4, 1.8`, `--seed 2026`, Job `1291755`)**!
