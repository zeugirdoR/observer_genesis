"""Phase 7 Pillar B Runner: Emergent Lightcones, Ollivier-Ricci Curvature, Lensing & Causal Horizons.

Executes Experiments B1, B2/B3, B4, and the dynamic Red-Team Audit (B5) from
`observer_genesis/emergent_gravity.py` and saves `experiments/emergent_gravity_results.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from observer_genesis.emergent_gravity import (
    build_pillar_b_redteam_audit,
    experiment_b1_emergent_lightcone,
    experiment_b2_b3_curvature_and_lensing,
    experiment_b4_epistemic_event_horizon,
)


def main() -> None:
    t0 = time.time()
    print("=" * 118)
    print("PHASE 7 PILLAR B: EMERGENT LIGHTCONES, OLLIVIER-RICCI CURVATURE, LENSING & HORIZONS (100% SCRAMBLED OBSERVERS)")
    print("=" * 118)

    # B1: Causal Lightcone & Finite Speed c_eff
    t1 = time.time()
    b1 = experiment_b1_emergent_lightcone(L=7, T=48000, seed=42)
    print(f"\n[B1] {b1['experiment']}  ({time.time()-t1:.1f}s)")
    print(f"  Grid: {b1['grid_size']} | Blind dt=1 Topology F1: {b1['blind_topology_f1']:.4f}")
    for row in b1["lightcone_table"]:
        d_str = " | ".join(
            f"{k}:{100*v['frac_above_horizon']:5.1f}% ({v['mean_W']:.5f})"
            for k, v in row["by_hop_distance"].items()
        )
        print(
            f"  lag dt={row['lag_dt']} | d_max={row['emergent_max_causal_dist']} | c_eff={row['effective_light_speed_c']:.3f} "
            f"| spacelike_ext={100*row['spacelike_extinction_rate']:5.1f}% || {d_str}"
        )

    # B2 & B3: Ollivier-Ricci Curvature, Endogenous Matter Warping, Shapiro Delay & Geodesic Lensing
    t2 = time.time()
    b23 = experiment_b2_b3_curvature_and_lensing(L=9, T=32000, seed=42)
    print(f"\n[B2 & B3] {b23['experiment']}  ({time.time()-t2:.1f}s)")
    print(f"  Grid: {b23['grid_size']} (B2 on translation-invariant periodic torus; B3 on open 9x9 boundary sheet)")
    for tag, res in [
        ("Flat Vacuum Torus   ", b23["flat_vacuum_control"]),
        ("Endog Matter (UnifJ)", b23["endogenous_matter_core_uniform_J"]),
        ("Refractive Mass Core", b23["warped_mass_core"]),
    ]:
        print(
            f"  {tag} | Topo F1={res['blind_topology_f1']:.4f} | Core/Far stretch={res['core_metric_stretch_ratio']:.3f}x "
            f"| kappa_OR(core/ring/far)={res['ollivier_ricci_core_mean']:+.4f} / {res['ollivier_ricci_ring_mean']:+.4f} / {res['ollivier_ricci_far_mean']:+.4f} "
            f"| max|k|={res['ollivier_ricci_max_abs']:.4f} | corr(R, slow)={res['corr_ricci_vs_metric_density']:+.4f}"
        )
    for tag, ls in [
        ("Flat Vacuum Sheet   ", b23["lensing_flat"]),
        ("Endog Matter (UnifJ)", b23["lensing_endogenous_matter"]),
        ("Refractive Mass Core", b23["lensing_refractive_core"]),
    ]:
        print(
            f"  [LENSING] {tag} | Near len={ls['near_ray_len']:.3f} vs Far len={ls['far_ray_len']:.3f} "
            f"(Shapiro delay={ls['shapiro_delay_near_vs_far']:+.3f}) | Max deflect near={ls['near_max_deflection']:.2f} vs far={ls['far_max_deflection']:.2f}"
        )
    print("  Ray-by-ray profile (Endogenous Matter Core on 100% UNIFORM coupling J_0, center y=4):")
    for r in b23["sheet_endogenous_rays"]:
        print(
            f"    y={r['ray_y']} (b={r['impact_param_b']:.1f}) | transit_len={r['epistemic_transit_len']:6.3f} "
            f"| hops={r['hop_count']:2d} | max_deflect={r['max_transverse_deflection']:.2f} | mean_deflect={r['mean_transverse_deflection']:.2f}"
        )

    # B4: Directed Epistemic Event Horizon ("Analogue Black Hole")
    t4 = time.time()
    b4 = experiment_b4_epistemic_event_horizon(L=7, T=18000, seed=42)
    print(f"\n[B4] {b4['experiment']}  ({time.time()-t4:.1f}s)")
    for tag, res in [("Flat Vacuum Null    ", b4["flat_vacuum_null"]), ("One-Way Causal Trap ", b4["one_way_causal_trap"])]:
        print(
            f"  {tag} | True trapped={res['true_trapped_nodes']:2d} | Blindly detected={res['blindly_detected_trapped_nodes']:2d} "
            f"| 1-way horizon edges={res['one_way_horizon_edges_found']:2d} | Interior F1={res['trapped_interior_f1']:.4f} "
            f"| Directed Graph F1={res['directed_causal_graph_f1']:.4f}"
        )

    # B5: Hostile Red-Team Audit
    b5 = build_pillar_b_redteam_audit(b1, b23, b4)
    print("\n" + "-" * 118)
    print("[B5] PILLAR B HOSTILE RED-TEAM ANTI-KOOL-AID AUDIT")
    print("-" * 118)
    print("  PROVEN FROM 100% SCRAMBLED BITS:")
    for item in b5["proven_from_scrambled_bits"]:
        print(f"    + {item}")
    print("  RED-TEAM HITS EXPLICITLY ACCEPTED (WHAT IS *NOT* PROVEN):")
    for item in b5["red_team_hits_explicitly_accepted"]:
        print(f"    - {item}")

    out = {
        "b1_lightcone": b1,
        "b2_b3_curvature_lensing": b23,
        "b4_event_horizon": b4,
        "b5_redteam_audit": b5,
        "total_runtime_sec": round(time.time() - t0, 2),
    }
    out_path = Path(__file__).resolve().parent / "emergent_gravity_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n" + "=" * 118)
    print(f"Saved Pillar B emergent gravity & Red-Team audit to {out_path} in {time.time()-t0:.1f}s.")
    print("=" * 118)


if __name__ == "__main__":
    main()
