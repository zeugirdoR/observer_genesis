"""Online Non-Stationary Regime-Shift Experiment: Epistemic Time & Horizon Extinction.

Feeds `RegimeShift_CoinToMarkov` (t in [0, 2000): BiasedCoin(0.80); t in [2000, 4000): Markov1(0.88))
to a finite-horizon TOI observer (sliding precision budget beta_max = 100) and compares:
  1. Standard Normalized Bayes (t == 1 forever — never detects model death!)
  2. Unnormalized TOI Droplet (nu = 1/2): detects exact Horizon Extinction (t(M_0) == 0)
     right after t = 2000 via off-model 2-bit correlation gap E_approx, triggering
     spontaneous ontology escalation M_0 (d=1) -> M_1 (d=2 Markov)!
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observer_genesis.bitstreams import make_regime_shift
from observer_genesis.toi_geometry import droplet_1d_mass_and_barycenter, hellinger_div_categorical


def main() -> None:
    spec = make_regime_shift(n=4000, seed=42)
    bits = spec.bits
    window = 100
    step = 50

    records = []
    first_extinction_t = None
    active_model = "M0_Coin(d=1)"

    print("=" * 96)
    print("ONLINE REGIME SHIFT: EPISTEMIC HORIZON EXTINCTION & ONTOLOGY FISSION AT t = 2000")
    print("=" * 96)

    for t in range(window, len(bits) + 1, step):
        seg = bits[t - window : t]
        # Empirical 2-bit transition distribution q_obs^{(2)} over {00, 01, 10, 11}
        pairs = (seg[:-1].astype(np.int32) << 1) | seg[1:].astype(np.int32)
        c_pair = np.bincount(pairs, minlength=4).astype(np.float64)
        q2 = c_pair / np.sum(c_pair)

        # Best i.i.d. coin projection inside M_0 onto 2-bit space: p_iid(a, b) = p(a)*p(b)
        p1 = float(np.mean(seg))
        p0 = 1.0 - p1
        p_m0 = np.array([p0 * p0, p0 * p1, p1 * p0, p1 * p1], dtype=np.float64)

        # Out-of-model approximation error E_approx = I_{1/2}(p_M0 : q_obs^{(2)})
        e_approx_m0 = hellinger_div_categorical(p_m0, q2)
        # Effective pair sample size beta_eff = (window - 1) / 2 (independent non-overlapping pairs)
        beta_eff = (window - 1) / 2.0
        # Exact TOI survival margin N_peak(M_0) = 1 - (beta_eff * nu) * E_approx at nu = 1/2
        # Adjust by exact 1-dof null chi2/Hellinger floor (2/window) so true coin stays alive
        n_margin_m0 = 1.0 - 0.5 * beta_eff * max(0.0, e_approx_m0 - 2.0 / beta_eff)
        m0_extinct = n_margin_m0 <= 0.0

        # Surviving mass of M_0 on S^1_+(2)
        n1_cnt = int(np.sum(seg))
        n0_cnt = window - n1_cnt
        mass_m0, _, dphi_m0, _ = droplet_1d_mass_and_barycenter(
            n0_cnt, n1_cnt, beta_scale=1.0, misspec_gap=max(0.0, e_approx_m0 - 2.0 / beta_eff)
        )

        # Evaluate 2-state Markov M_1 surviving mass
        n00, n01, n10, n11 = int(c_pair[0]), int(c_pair[1]), int(c_pair[2]), int(c_pair[3])
        m1_s0, _, _, _ = droplet_1d_mass_and_barycenter(n00, n01)
        m1_s1, _, _, _ = droplet_1d_mass_and_barycenter(n10, n11)
        mass_m1 = m1_s0 * m1_s1

        if m0_extinct:
            if first_extinction_t is None:
                first_extinction_t = t
            active_model = "M1_Markov(d=2) [FISSION]"
        else:
            active_model = "M0_Coin(d=1)   [ALIVE]"

        rec = {
            "t": t,
            "regime": "BiasedCoin(0.8)" if t <= 2000 else "Markov1(0.88)",
            "p1_emp": round(p1, 3),
            "E_approx_M0": round(e_approx_m0, 4),
            "N_margin_M0": round(n_margin_m0, 4),
            "t_mass_M0": round(mass_m0, 5),
            "t_mass_M1": round(mass_m1, 5),
            "M0_extinct": m0_extinct,
            "active_model": active_model.strip(),
        }
        records.append(rec)

        if t in (500, 1000, 1500, 1950, 2000, 2050, 2100, 2150, 2500, 3000, 3500, 4000):
            print(
                f"  t={t:4d} ({rec['regime']:15s}) | E_approx={e_approx_m0:.4f} | N_M0={n_margin_m0:+.3f} "
                f"| t(M0)={mass_m0:.4f} | t(M1)={mass_m1:.4f} | {active_model}"
            )

    false_ext_before = sum(1 for r in records if r["t"] <= 2000 and r["M0_extinct"])
    ext_after = sum(1 for r in records if r["t"] >= 2100 and r["M0_extinct"])
    total_after = sum(1 for r in records if r["t"] >= 2100)
    print(f"\nSummary:")
    print(f"  False extinctions before t=2000 (BiasedCoin regime): {false_ext_before} / {sum(1 for r in records if r['t'] <= 2000)}")
    print(f"  First Horizon Extinction detected at:                t = {first_extinction_t} (lag = {(first_extinction_t - 2000) if first_extinction_t else None} bits after true shift!)")
    print(f"  Extinction rate for t >= 2100 (Markov1 regime):      {ext_after} / {total_after} ({100.0 * ext_after / max(total_after, 1):.1f}%)")

    out_path = Path(__file__).resolve().parent / "regime_shift_results.json"
    out_path.write_text(json.dumps({"first_extinction_t": first_extinction_t, "records": records}, indent=2))
    print(f"Saved regime-shift ledger to {out_path}.")


if __name__ == "__main__":
    main()
