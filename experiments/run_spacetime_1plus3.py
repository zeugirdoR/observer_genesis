"""Run All Three Epistemic Spacetime (1+d) and (1+3) Emergence Experiments.

  Track 2: Blind Spatial Geometry Recovery (0D, 1D, 2D, 3D serialized into raw 1D bitstrings)
           — Zero hint of width, stride, or spatial dimension!
  Track 3A/3B: Unbiased Dimension Evolution & Leave-One-Out Theorem 6.1 (1+3) Pincer Ablation
               starting from uniform random d in {1..8} as horizon r_H shrinks 1.0 -> 0.04!
  Track 3C: Pure '0-Worlds' Co-Evolutionary Bootstrap (No external world: competing observers
            generating & predicting each other's bitstreams!).
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observer_genesis.bitstreams import make_ca_1d, make_even_process, make_fair_coin, make_spatial_lattice_3d
from observer_genesis.spacetime_emergence import (
    run_track2_blind_spatial_emergence,
    run_track3_spontaneous_1plus3_evolution,
    run_track3c_zero_worlds_coevolution,
)
from observer_genesis.toi_geometry import dimension_pincer_diagnostics


def main() -> None:
    t0 = time.time()
    out = {}

    print("=" * 105)
    print("TRACK 2: BLIND EMERGENCE OF (1+0), (1+1), (1+2), AND (1+3) SPACETIME FROM RAW 1D BITSTRINGS")
    print("=" * 105)
    t2 = run_track2_blind_spatial_emergence(n_train=2800, n_test=1800, seed=42)
    out["track2_blind_spatial"] = [asdict(r) for r in t2]
    for r in t2:
        print(
            f"  {r.world_name:24s} | true_d={r.true_spatial_dim} {str(r.true_strides):12s} "
            f"-> emergent_d={r.emergent_spatial_dim} taps={str(r.discovered_taps):14s} "
            f"| Cone={r.lorentzian_signature:6s} c={r.causal_speed_c:.1f} "
            f"| OOS={r.oos_bits_per_bit:.4f} (vac {r.vacuum_oos_bits_per_bit:.4f}) "
            f"| Exact={r.exact_stride_recovery} | BB={r.blackboard_macros}"
        )

    print("\n" + "=" * 105)
    print("TRACK 3A / 3B: UNBIASED DIMENSION EVOLUTION (d in 1..8) & LEAVE-ONE-OUT THEOREM 6.1 PINCER ABLATION")
    print("=" * 105)
    # 1. Rich, non-3D-specific bitstream (Rule 110 CA + Even Process concatenated)
    b_r110 = make_ca_1d(rule=110, width=13, n=2400, noise=0.05, seed=7).bits
    b_even = make_even_process(n=2400, seed=9).bits
    rich_bits = np.concatenate([b_r110, b_even])

    print("  [Substrate A: Rich Non-3D Bitstream (Rule110 + EvenProcess)]")
    t3_rich = run_track3_spontaneous_1plus3_evolution(rich_bits, n_observers=24, n_generations=40, seed=42)
    out["track3_dimension_pincer_rich"] = [asdict(s) for s in t3_rich]
    for s in t3_rich:
        print(
            f"    {s.regime_name:24s} | init={np.mean(s.initial_dims):.2f} -> final={np.mean(s.final_dims):.2f} "
            f"| hist={str(s.dim_histogram):14s} | locked_(1+3)={s.locked_onto_1_plus_3} "
            f"| mode_traj={[s.trajectory_mode_d[i] for i in (0, 5, 10, 20, 39)]}"
        )

    # 2. Pure Vacuum Null Control (FairCoin): proves UV alone drops to d=1 on noise, whereas Attractive+UV STILL locks on d=3!
    vac_bits = make_fair_coin(n=4800, seed=13).bits
    print("\n  [Substrate B: Pure Vacuum Bitstream (FairCoin Null Control)]")
    t3_vac = run_track3_spontaneous_1plus3_evolution(vac_bits, n_observers=24, n_generations=40, seed=42)
    out["track3_dimension_pincer_vacuum"] = [asdict(s) for s in t3_vac]
    for s in t3_vac:
        print(
            f"    {s.regime_name:24s} | init={np.mean(s.initial_dims):.2f} -> final={np.mean(s.final_dims):.2f} "
            f"| hist={str(s.dim_histogram):14s} | locked_(1+3)={s.locked_onto_1_plus_3} "
            f"| mode_traj={[s.trajectory_mode_d[i] for i in (0, 5, 10, 20, 39)]}"
        )

    print("\n  Exact Theorem 6.1 Pincer Table (d = 1..6):")
    for d in range(1, 7):
        p = dimension_pincer_diagnostics(d)
        print(
            f"    d={p.d} (D=1+{p.d}={p.D}) | Delta_Hell={p.embedded_hellinger_deficit:+.3f} "
            f"| Weyl={p.weyl_propagating_modes:2d} | UV(4-D)={p.uv_curvature_margin:+d} "
            f"| Minimax={p.minimax_exponent_num}/{p.minimax_exponent_den} (int={p.minimax_is_integer}) "
            f"| STA_chiral={p.sta_chiral_elliptic} | DeWitt_inv={p.dewitt_scale_invariant} "
            f"| PINCER={p.passes_full_pincer}"
        )

    print("\n" + "=" * 105)
    print("TRACK 3C: PURE '0-WORLDS' CO-EVOLUTIONARY BOOTSTRAP (NO EXTERNAL WORLD)")
    print("=" * 105)
    t3c = run_track3c_zero_worlds_coevolution(n_observers=6, n_generations=18, stream_len=800, seed=42)
    out["track3c_zero_worlds"] = asdict(t3c)
    print(f"  Entropy trajectory [g=0,5,10,17]: {[round(t3c.mean_entropy_rate[i], 3) for i in (0, 5, 10, 17)]}")
    print(f"  Mutual predictability gain (bits saved over M0): {[round(t3c.mean_mutual_predictability_gain[i], 1) for i in (0, 5, 10, 17)]}")
    print(f"  Effective manifold dim d_active across society: {t3c.final_d_active_list}  sigs={t3c.final_lorentzian_signatures}")
    print(f"  Blackboard shared macros: {t3c.blackboard_macros}")
    for i, desc in enumerate(t3c.final_dag_descriptions):
        print(f"    Observer {i}: {desc}")

    out_path = Path(__file__).resolve().parent / "spacetime_1plus3_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved spacetime emergence ledger to {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
