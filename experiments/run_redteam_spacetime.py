"""Phase 5 Pillar 2 Runner: Ruthless 7-Attack Red-Team Audit of Emergent Physical Space & Time.

Executes all 7 adversarial Red-Team attacks from `observer_genesis/redteam_spacetime.py`:
  Attack 1 — UV Exponent Circularity (`R` vs `R^2` vs `R^3` sensitivity & exact origin of `4 - D`)
  Attack 2 — Fake-Lorentzian & Uniqueness Audit (`nu in (0,1)` vs `nu=1/2` self-dual `c=1`)
  Attack 3 — Serialization-Artifact & 4D-Hypercube Stress Test (`(1,3,15)`, `(1,2,6,18)`, scrambled 3D)
  Attack 4 — Blind Epistemic Arrow of Time (reversible Markov1 vs Rule 110 vs Reset-HMM vs Aesop prose)
  Attack 5 — Coordinate-Free Physical Space Recovery From 100% Scrambled Multi-Observer Scrutiny
  Attack 6 — Proper-Time Dilation Tautology & Exact Cipher-Invariance Audit
  Attack 7 — Complete UV-Horizon Phase Diagram d*(r_H) across r_H in [1.0 .. 0.001]

Saves full machine-readable results to `experiments/redteam_spacetime_results.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from observer_genesis.prose_corpora import load_aesops_fables_corpus, load_grimms_fairy_tales_corpus
from observer_genesis.prose_observer import evolve_soft_prose_observer
from observer_genesis.redteam_spacetime import (
    attack1_uv_circularity_audit,
    attack2_lorentzian_uniqueness_audit,
    attack3_serialization_and_4d_stress,
    attack4_epistemic_arrow_of_time,
    attack5_coordinate_free_space_emergence,
    attack6_proper_time_audit,
    attack7_uv_phase_diagram,
)


def _apply_random_ascii_cipher(data: bytes, seed: int = 777) -> bytes:
    import numpy as np

    rng = np.random.default_rng(seed)
    uniq = sorted(set(data))
    perm = list(uniq)
    rng.shuffle(perm)
    tbl = {a: b for a, b in zip(uniq, perm)}
    return bytes(tbl[b] for b in data)


def main() -> None:
    t0 = time.time()
    print("=" * 116)
    print("PHASE 5 PILLAR 2: ADVERSARIAL RED-TEAM AUDIT OF EMERGENT 'PHYSICAL' SPACE & TIME FROM TOI")
    print("=" * 116)

    # Load Aesop and Grimm for prose-side attacks (4, 6, 7)
    aesop = load_aesops_fables_corpus()
    grimm = load_grimms_fairy_tales_corpus()
    a_tr = aesop.train_bytes
    a_te = aesop.test_bytes
    g_tr = grimm.train_bytes
    g_te = grimm.test_bytes

    # ------------------------------------------------------------------
    # ATTACK 1
    # ------------------------------------------------------------------
    a1 = attack1_uv_circularity_audit()
    print("\n" + "-" * 116)
    print(f"[ATTACK 1] {a1['attack']}")
    print("-" * 116)
    for k, v in a1["curvature_order_sensitivity"].items():
        print(f"  {k:<12} | UV exp: {v['uv_exponent']:<6} | max D: {v['max_D_uv_finite']} | surviving spatial d (with Attractive d>=3): {v['surviving_spatial_d_with_attractive']}")
    print(f"  VERDICT: {a1['red_team_verdict']}")

    # ------------------------------------------------------------------
    # ATTACK 2
    # ------------------------------------------------------------------
    a2 = attack2_lorentzian_uniqueness_audit()
    print("\n" + "-" * 116)
    print(f"[ATTACK 2] {a2['attack']}")
    print("-" * 116)
    print(f"  d2F/dt2 = {a2['symbolic_d2F_dt2']}   |   d2F/dtheta2 = {a2['symbolic_d2F_dtheta2']}   |   c_nu = {a2['symbolic_c_nu']}")
    for row in a2["nu_sweep"]:
        print(
            f"  nu={row['nu']:<4} | sign(d2F/dt2)={row['d2F_dt2_sign']:<2} | {row['signature']:<20} "
            f"| c_nu={str(row['causal_speed_c_nu']):<7} | self-dual={row['self_dual_nu_eq_delta']}"
        )
    print(f"  VERDICT: {a2['red_team_verdict']}")

    # ------------------------------------------------------------------
    # ATTACK 3
    # ------------------------------------------------------------------
    t3 = time.time()
    a3 = attack3_serialization_and_4d_stress(seed=42)
    print("\n" + "-" * 116)
    print(f"[ATTACK 3] {a3['attack']}  ({time.time() - t3:.1f}s)")
    print("-" * 116)
    for cname, r in a3["cases"].items():
        print(
            f"  {cname:<30} | true={str(r['true_strides']):<24} | found={str(r['discovered_taps']):<18} "
            f"| dim={r['emergent_spatial_dim']} | OOS {r['vacuum_oos']:.4f}->{r['evolved_oos']:.4f} | exact={r['exact_match']}"
        )
    print(f"  VERDICT: {a3['red_team_verdict']}")

    # ------------------------------------------------------------------
    # ATTACK 4
    # ------------------------------------------------------------------
    t4 = time.time()
    a4 = attack4_epistemic_arrow_of_time(a_tr, a_te, seed=42)
    print("\n" + "-" * 116)
    print(f"[ATTACK 4] {a4['attack']}  ({time.time() - t4:.1f}s)")
    print("-" * 116)
    for wname, r in a4["bit_worlds"].items():
        print(
            f"  {wname:<26} | Fwd OOS={r['forward_oos']:.4f} | Rev OOS={r['reversed_oos']:.4f} "
            f"| Arrow dOOS={r['arrow_delta_oos_rev_minus_fwd']:+.4f} | Arrow dMDL={r['arrow_delta_mdl_bits']:+8.1f} bits"
        )
    pa = a4["aesop_prose_arrow"]
    print(
        f"  {'Aesop_English_Prose':<26} | Fwd OOS={pa['forward_oos']:.4f} | Rev OOS={pa['reversed_oos']:.4f} "
        f"| Arrow dOOS={pa['arrow_delta_oos_rev_minus_fwd']:+.4f} | Arrow dMDL={pa['reversed_total_mdl'] - pa['forward_total_mdl']:+8.1f} bits"
    )
    print(f"  VERDICT: {a4['red_team_verdict']}")

    # ------------------------------------------------------------------
    # ATTACK 5
    # ------------------------------------------------------------------
    t5 = time.time()
    a5 = attack5_coordinate_free_space_emergence(seed=42)
    print("\n" + "-" * 116)
    print(f"[ATTACK 5] {a5['attack']}  ({time.time() - t5:.1f}s)")
    print("-" * 116)
    for tname, r in a5["topologies"].items():
        print(
            f"  {tname:<28} | N={r['N_observers']:2d} | true_d={r['true_dim']} | F1={r['neighbor_recovery_f1']:.4f} "
            f"| GeoCorr={r['geodesic_metric_corr']:.4f} | deg={r['emergent_mean_degree']:4.2f} "
            f"| d_ball={r['ball_growth_dim']:4.2f} | plaq={r['plaquette_4cycle_ratio']:.3f} | manifold={r['flat_manifold_detected']}"
        )
    print(f"  VERDICT: {a5['red_team_verdict']}")

    # ------------------------------------------------------------------
    # ATTACK 6 & ATTACK 7 (reuse evolved Aesop & Grimm observers)
    # ------------------------------------------------------------------
    t67 = time.time()
    obs_aesop = evolve_soft_prose_observer(a_tr, seed=42)
    a_full_cipher = _apply_random_ascii_cipher(a_tr + a_te, seed=777)
    a_tr_c, a_te_c = a_full_cipher[: len(a_tr)], a_full_cipher[len(a_tr) :]
    obs_aesop_c = evolve_soft_prose_observer(a_tr_c, seed=42)
    obs_grimm = evolve_soft_prose_observer(g_tr, seed=42)

    a6 = attack6_proper_time_audit(obs_aesop, obs_aesop_c, a_te, a_te_c)
    print("\n" + "-" * 116)
    print(f"[ATTACK 6] {a6['attack']}")
    print("-" * 116)
    print(
        f"  Plain mean dtau={a6['plain_mean_dtau_rad']:.6f} rad | Cipher mean dtau={a6['cipher_mean_dtau_rad']:.6f} rad "
        f"| abs_err={a6['cipher_invariance_abs_err']:.2e} | path={a6['fisher_rao_path_len']:.2f} >= direct={a6['direct_geodesic_dist']:.4f} "
        f"(triangle={a6['triangle_inequality_obeyed']})"
    )
    print(f"  VERDICT: {a6['red_team_verdict']}")

    a7 = attack7_uv_phase_diagram(obs_aesop, a_te, obs_grimm, g_te)
    print("\n" + "-" * 116)
    print(f"[ATTACK 7] {a7['attack']}  ({time.time() - t67:.1f}s)")
    print("-" * 116)
    hdr = "  World                      | " + " | ".join(f"{r:5.3f}" for r in a7["r_H_grid"])
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for wname, curves in a7["worlds"].items():
        bare_str = " | ".join(f"  {curves['bare_mdl_d'][f'rH={r}']}  " for r in a7["r_H_grid"])
        pinc_str = " | ".join(f"  {curves['pure_toi_pincer_d'][f'rH={r}']}  " for r in a7["r_H_grid"])
        print(f"  {wname:<26} (Bare)   | {bare_str}")
        print(f"  {wname:<26} (Pincer) | {pinc_str}")
    print(f"  VERDICT: {a7['red_team_verdict']}")

    all_out = {
        "attack1_uv_circularity": a1,
        "attack2_lorentzian_uniqueness": a2,
        "attack3_serialization_4d_stress": a3,
        "attack4_epistemic_arrow_of_time": a4,
        "attack5_coordinate_free_space": a5,
        "attack6_proper_time_audit": a6,
        "attack7_uv_phase_diagram": a7,
        "total_runtime_sec": round(time.time() - t0, 2),
    }
    out_path = Path(__file__).resolve().parent / "redteam_spacetime_results.json"
    out_path.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print("\n" + "=" * 116)
    print(f"Saved complete 7-attack Red-Team audit to {out_path} in {time.time() - t0:.1f}s")
    print("=" * 116)


if __name__ == "__main__":
    main()
