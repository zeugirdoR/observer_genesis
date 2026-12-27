"""Strict 4-Way Controlled Ablation Across the 8-World Diagnostic Bitstream Ladder.

Compares on identical train/test splits (strictly held-out B_test) across 3 random seeds:
  A. gibbs_isolated         : Boltzmann-Gibbs (nu -> 0), isolated PT, no Meta-Simmy BB, no peer scrutiny
  B. droplet_isolated       : Self-dual TOI Droplet (nu = 0.5) + Robbins-Monro, isolated
  C. droplet_meta_simmy     : TOI Droplet + Meta-Simmy Blackboard + residual curiosity (no peer scrutiny/crossover)
  D. full_mutual_meta_simmy : Full 4-Postulate System (Meta-Droplet + Meta-Simmy BB + Competing Observers Mutual Scrutiny)

Outputs structured JSON + formatted summary table to stdout and experiments/ablation_results.json.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observer_genesis.bitstreams import build_diagnostic_ladder
from observer_genesis.meta_simmy import EvolutionConfig, run_observer_genesis


def main() -> None:
    t0 = time.time()
    n_train = 2200
    n_test = 1800
    seeds = [11, 29, 47]
    modes = [
        "gibbs_isolated",
        "droplet_isolated",
        "droplet_meta_simmy",
        "full_mutual_meta_simmy",
    ]

    ladder = build_diagnostic_ladder(n=n_train + n_test, seed=42)
    results = {}

    print("=" * 108)
    print("OBSERVER GENESIS — STRICT 4-WAY CONTROLLED ABLATION (HELD-OUT OOS BITS/BIT, 3 SEEDS)")
    print("=" * 108)

    for w_name, spec in ladder.items():
        tr = spec.bits[:n_train]
        te = spec.bits[n_train : n_train + n_test]
        results[w_name] = {
            "category": spec.category,
            "true_entropy_rate": spec.true_entropy_rate,
            "true_strides": list(spec.true_strides),
            "modes": {},
        }
        print(f"\n>>> World: {w_name}  [true h={spec.true_entropy_rate:.3f}, strides={spec.true_strides}]")
        for mode in modes:
            oos_list = []
            mdl_list = []
            d_list = []
            amp_list = []
            gen_f_list = []
            fp_count = 0
            best_desc = ""
            best_oos_seen = 999.0
            bb_entries_list = []

            for sd in seeds:
                cfg = EvolutionConfig.preset(
                    mode,
                    n_islands=4,
                    n_replicas=4,
                    n_epochs=12,
                    sweeps_per_epoch=18,
                    max_lag=32,
                    eval_start=48,
                    seed=sd,
                )
                res = run_observer_genesis(tr, te, cfg)
                oos_list.append(res.oos_bits_per_bit)
                mdl_list.append(res.best_base_mdl)
                d_list.append(res.best_observer.lorentzian_report().d_active)
                tot_amp = sum(h.amputated_proposals for h in res.history)
                tot_prop = max(1, sum(h.total_proposals for h in res.history))
                amp_list.append(100.0 * tot_amp / tot_prop)
                gen_f_list.append(res.final_gen_falsification)
                bb_entries_list.append(res.blackboard.num_entries())
                if res.fixed_point_reached:
                    fp_count += 1
                if res.oos_bits_per_bit < best_oos_seen:
                    best_oos_seen = res.oos_bits_per_bit
                    best_desc = res.best_observer.dag.describe()

            m_oos = float(np.mean(oos_list))
            s_oos = float(np.std(oos_list))
            m_mdl = float(np.mean(mdl_list))
            m_d = float(np.mean(d_list))
            m_amp = float(np.mean(amp_list))
            m_gf = float(np.mean(gen_f_list))
            m_bb = float(np.mean(bb_entries_list))

            results[w_name]["modes"][mode] = {
                "mean_oos_bpb": round(m_oos, 5),
                "std_oos_bpb": round(s_oos, 5),
                "mean_base_mdl": round(m_mdl, 2),
                "mean_d_active": round(m_d, 2),
                "mean_amputation_pct": round(m_amp, 1),
                "mean_gen_falsification": round(m_gf, 2),
                "mean_bb_entries": round(m_bb, 2),
                "fixed_point_rate": f"{fp_count}/{len(seeds)}",
                "best_discovered_dag": best_desc,
            }
            print(
                f"  {mode:24s} | OOS={m_oos:.4f}±{s_oos:.4f} | MDL={m_mdl:7.1f} | d={m_d:4.1f} "
                f"| Amp={m_amp:4.1f}% | GenF={m_gf:5.1f} | BB={m_bb:3.1f} | {best_desc}"
            )

    # Aggregate summary across structured worlds vs null controls
    print("\n" + "=" * 108)
    print("AGGREGATE SUMMARY (Structured Worlds vs Null Controls)")
    print("=" * 108)
    for mode in modes:
        struct_oos = [
            results[w]["modes"][mode]["mean_oos_bpb"]
            for w in ladder
            if ladder[w].category != "null_control"
        ]
        struct_mdl = [
            results[w]["modes"][mode]["mean_base_mdl"]
            for w in ladder
            if ladder[w].category != "null_control"
        ]
        null_d = [
            results[w]["modes"][mode]["mean_d_active"]
            for w in ladder
            if ladder[w].category == "null_control"
        ]
        null_oos = [
            results[w]["modes"][mode]["mean_oos_bpb"]
            for w in ladder
            if ladder[w].category == "null_control"
        ]
        print(
            f"  {mode:24s} | Structured Mean OOS={np.mean(struct_oos):.4f} bits/bit "
            f"| Mean MDL={np.mean(struct_mdl):7.1f} | Null Controls d={np.mean(null_d):.2f} (OOS={np.mean(null_oos):.4f})"
        )

    out_path = Path(__file__).resolve().parent / "ablation_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full ablation ledger to {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
