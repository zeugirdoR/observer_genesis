"""Phase 9 Pillar A Runner: Exact Slope-Matched TOI nu-Droplet Decoding & Noisy-Crowd Extinction.

Runs:
  - Unit verification: exact local slope match (< 1e-3), nu -> 0 Gibbs convergence, and exact
    token-for-token support equivalence between `TOI_nu0.50` and `MinP(e^-2)`.
  - Experiment A1: Official GSM8K (`N` problems, `K` samples/problem, temperatures `T in {1.0, 1.4, 1.8}`),
    comparing `Greedy`, `Gibbs`, `TopP_0.90`, `MinP_0.05`, `MinP_e2_HorizonMatch`, and
    `TOI_nu{0.25, 0.50, 0.75}` with exact paired McNemar p-values & surviving vocab stats.
  - Experiment A2: Noisy-Crowd `K = 32` individual-chain extinction (`gsm8k` and/or `knaves_hard`)
    using continuous 1-pass whole-chain critic `E_critic` and intrinsic `E_nll`, strictly
    dev-calibrated and test-frozen!

Supports `--resume` via append-only JSONL checkpoints so 7B & 32B Vista runs are 100% fault-tolerant.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observer_genesis.qwen_toi import QwenBackend
from observer_genesis.toi_decoding import (
    load_gsm8k_subset,
    run_experiment_a1_decoding,
    run_experiment_a2_noisy_crowd,
    verify_exact_slope_and_horizon_equivalence,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 9 Pillar A: TOI nu-Droplet Decoding & Noisy-Crowd Extinction")
    p.add_argument("--model", type=str, default=".hf_cache/Qwen2.5-1.5B-Instruct", help="HF model ID or local path")
    p.add_argument("--dtype", type=str, default="bfloat16", help="bfloat16 / float16 / float32")
    p.add_argument("--device-map", type=str, default=None, help="Optional HF device_map (e.g. auto)")
    p.add_argument("--batch-size", type=int, default=32, help="Max generation batch size")
    p.add_argument("--experiments", type=str, default="a1,a2_gsm8k,a2_knaves", help="Comma-separated: a1,a2_gsm8k,a2_knaves")
    p.add_argument("--a1-n", type=int, default=200, help="Number of GSM8K problems for A1")
    p.add_argument("--a1-k", type=int, default=8, help="Samples per problem for A1")
    p.add_argument("--a1-temps", type=str, default="1.0,1.4,1.8", help="Comma-separated temperatures for A1")
    p.add_argument("--a1-max-tokens", type=int, default=768, help="Max new tokens for A1")
    p.add_argument("--a2-dev", type=int, default=80, help="Dev problems for A2 beta calibration")
    p.add_argument("--a2-test", type=int, default=160, help="Held-out test problems for A2 frozen eval")
    p.add_argument("--a2-k", type=int, default=32, help="Crowd size K for A2")
    p.add_argument("--a2-temp", type=float, default=1.35, help="Crowd sampling temperature for A2 GSM8K")
    p.add_argument("--a2-knaves-temp", type=float, default=1.05, help="Crowd sampling temperature for A2 Hard Knaves")
    p.add_argument("--a2-max-tokens", type=int, default=768, help="Max new tokens for A2")
    p.add_argument("--problem-chunk", type=int, default=4, help="Problems batched together in A2")
    p.add_argument("--seed", type=int, default=2026, help="Master RNG seed")
    p.add_argument("--out", type=str, default="experiments/phase9a_results.json", help="Output JSON ledger path")
    p.add_argument("--resume", action="store_true", help="Resume from sibling JSONL checkpoints")
    return p.parse_args()


def _print_a1_table(a1: dict) -> None:
    print("\n" + "=" * 124)
    print(f"SUMMARY — {a1['experiment']} (N={a1['n_problems']}, K={a1['k_samples']}, seed={a1['seed']})")
    print("=" * 124)
    print(
        f"  {'Arm':26s} | {'pass@1':>7s} | {'SC@K':>7s} | {'pass@K':>7s} | {'ParseFail':>9s} | {'Trunc%':>7s} | "
        f"{'UniqAns':>7s} | {'AliveTok':>8s} | {'Extinct%':>8s} | {'GenTok':>9s}"
    )
    print("  " + "-" * 126)
    for name, s in a1["arms"].items():
        print(
            f"  {name:26s} | {100*s['pass_at_1']:6.1f}% | {100*s['sc_at_k']:6.1f}% | {100*s['pass_at_k']:6.1f}% | "
            f"{100*s['parse_fail_rate']:8.1f}% | {100*s.get('trunc_rate', 0.0):6.1f}% | {s['mean_unique_valid']:7.2f} | "
            f"{s['mean_alive_tokens']:8.1f} | {s['mean_extinct_pct']:7.3f}% | {s['gen_tokens']:9,d}"
        )
    print("\n  Key Paired McNemar p-values (TOI_nu0.50 vs baselines):")
    for ts, tests in a1["paired_mcnemar"].items():
        for cmp_name, res in tests.items():
            if "sc_at_k_mcnemar" in res:
                sc_m = res["sc_at_k_mcnemar"]
                pk_m = res["pass_at_k_mcnemar"]
                print(
                    f"    [{ts}] {cmp_name:40s} | SC@K: diff={100*sc_m['diff']:+5.1f} pts (p={sc_m['p_value']:.4g}, {sc_m['a_only']}:{sc_m['b_only']}) | "
                    f"pass@K: diff={100*pk_m['diff']:+5.1f} pts (p={pk_m['p_value']:.4g}, {pk_m['a_only']}:{pk_m['b_only']})"
                )


def _print_a2_table(a2: dict) -> None:
    print("\n" + "=" * 124)
    print(f"SUMMARY — {a2['experiment']} (dev={a2['n_dev']}, test={a2['n_test']}, K={a2['k_crowd']})")
    print(f"  Mean continuous energy spread across K={a2['k_crowd']} chains: E_critic={a2['mean_e_critic_spread']:.3f}, E_nll={a2['mean_e_nll_spread']:.3f}")
    print("=" * 124)
    for ch_key in ("channel_e_critic", "channel_e_nll"):
        ch = a2[ch_key]
        print(
            f"\n  Energy Channel `{ch['energy_channel']}` "
            f"(contested test items={ch['n_contested_test']}/{ch['n_test']}, solvable contested={ch['n_solvable_contested_test']}):"
        )
        print(f"    {'Rule (Dev-Calibrated, Test-Frozen)':42s} | {'Test Acc':>8s} | {'Hits':>9s} | {'95% Wilson CI':>16s} | {'Beta*':>6s}")
        print("    " + "-" * 94)
        for rname, r in ch["test_frozen_results"].items():
            b_str = f"{r['frozen_beta']:6.2f}" if "frozen_beta" in r else f"{'-':>6s}"
            print(
                f"    {rname:42s} | {100*r['acc']:7.1f}% | {r['hits']:4d}/{r['n']:<4d} | "
                f"[{100*r['ci95'][0]:5.1f}%, {100*r['ci95'][1]:5.1f}%] | {b_str}"
            )
        print("    Paired McNemar on held-out test:")
        for cname, mc in ch["paired_mcnemar_test"].items():
            print(f"      {cname:42s}: diff={100*mc['diff']:+5.1f} pts (p={mc['p_value']:.4g}, {mc['a_only']}:{mc['b_only']})")


def main() -> None:
    args = parse_args()
    t0 = time.time()

    print("[0] Verifying exact local slope match, nu->0 Gibbs limit, and TOI_nu0.50 == MinP(e^-2) support...")
    unit_check = verify_exact_slope_and_horizon_equivalence()
    print(f"  PASS: {unit_check}")

    exps = [x.strip().lower() for x in args.experiments.split(",") if x.strip()]
    temps = [float(x.strip()) for x in args.a1_temps.split(",") if x.strip()]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.stem

    print(f"\nLoading QwenBackend: model={args.model}, dtype={args.dtype}, max_batch_size={args.batch_size}")
    backend = QwenBackend(
        model_path_or_id=args.model,
        dtype=args.dtype,
        device_map=args.device_map,
        max_batch_size=args.batch_size,
    )
    print(f"  Loaded {backend.model_id} ({backend.num_parameters/1e9:.2f}B params, vocab={backend.vocab_size}) on {backend.device}")

    report = {
        "model": args.model,
        "num_parameters": backend.num_parameters,
        "vocab_size": backend.vocab_size,
        "seed": args.seed,
        "unit_verification": unit_check,
        "experiments_run": exps,
    }

    if "a1" in exps:
        print("\n" + "=" * 124)
        print(f"[A1] Running Exact Slope-Matched nu-Droplet Decoding on Official GSM8K (N={args.a1_n}, K={args.a1_k}, T={temps})")
        print("=" * 124)
        probs = load_gsm8k_subset(args.a1_n, seed=args.seed)
        a1_jsonl = out_path.parent / f"{stem}_a1.jsonl"
        a1_res = run_experiment_a1_decoding(
            backend=backend,
            problems=probs,
            k_samples=args.a1_k,
            temperatures=temps,
            max_new_tokens=args.a1_max_tokens,
            seed=args.seed,
            jsonl_path=a1_jsonl,
            resume=args.resume,
        )
        _print_a1_table(a1_res)
        report["experiment_a1_decoding"] = a1_res
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if "a2_gsm8k" in exps:
        print("\n" + "=" * 124)
        print(f"[A2-GSM8K] Running Noisy-Crowd K={args.a2_k} Extinction (dev={args.a2_dev}, test={args.a2_test}, T={args.a2_temp})")
        print("=" * 124)
        a2g_jsonl = out_path.parent / f"{stem}_a2_gsm8k.jsonl"
        a2g_res = run_experiment_a2_noisy_crowd(
            backend=backend,
            task="gsm8k",
            n_dev=args.a2_dev,
            n_test=args.a2_test,
            k_crowd=args.a2_k,
            sample_temp=args.a2_temp,
            max_new_tokens=args.a2_max_tokens,
            seed=args.seed,
            jsonl_path=a2g_jsonl,
            resume=args.resume,
            problem_chunk=args.problem_chunk,
        )
        _print_a2_table(a2g_res)
        report["experiment_a2_gsm8k"] = a2g_res
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if "a2_knaves" in exps:
        print("\n" + "=" * 124)
        print(f"[A2-Knaves] Running Noisy-Crowd K={args.a2_k} Extinction on Hard N=5,6 Knaves (dev={args.a2_dev}, test={args.a2_test})")
        print("=" * 124)
        a2k_jsonl = out_path.parent / f"{stem}_a2_knaves.jsonl"
        a2k_res = run_experiment_a2_noisy_crowd(
            backend=backend,
            task="knaves_hard",
            n_dev=args.a2_dev,
            n_test=args.a2_test,
            k_crowd=args.a2_k,
            sample_temp=args.a2_knaves_temp,
            max_new_tokens=max(args.a2_max_tokens, 512),
            seed=args.seed,
            jsonl_path=a2k_jsonl,
            resume=args.resume,
            problem_chunk=args.problem_chunk,
        )
        _print_a2_table(a2k_res)
        report["experiment_a2_knaves_hard"] = a2k_res
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    report["total_runtime_sec"] = round(time.time() - t0, 2)
    report["total_gen_tokens"] = int(backend.total_gen_tokens)
    report["total_fwd_tokens"] = int(backend.total_fwd_tokens)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete Phase 9A ledger to {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
