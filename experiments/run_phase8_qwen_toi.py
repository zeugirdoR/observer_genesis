"""Phase 8 Benchmark Suite (Referee-Audited): Pretrained Open-Source Qwen2.5 + TOI.

Implements EVERY control arm, per-item JSONL checkpointing (`--resume`), per-arm
token & truncation accounting, slope-matched Droplet vs Gibbs offline analysis,
and paired McNemar / 95% Wilson CI statistics requested in `REFEREE_REPORT_PHASE8.md`.

Benchmarks (`--benchmarks` selector):
  1  — Benchmark 1A: Logit-space Fast TOI on memorized 1892 *Sherlock Holmes* (null control)
  5  — Benchmark 1B: Strictly causal Fast TOI on unseen-cast chapters (`W=256` vs `W=1024`,
       `FullPrefix`, and zero-LLM `AlreadySeenInPrefix` control!)
  2  — Benchmark 2: Hard Multi-Agent Logic (`Knights & Knaves N=3..6`): `Chance`, `Greedy`,
       `SC@K`, `SC@16`, `SC@K_big` (compute-matched `32`), `Critic-Only (Random-K & All-2^N)`,
       `argmin E`, slope-matched `Gibbs`, and `Self-Dual TOI Droplet (nu=1/2)` + offline `nu` sweep!
  3  — Benchmark 3: Official `GSM8K` test set (`K=8` vs `SC@16`, `argmin E`, slope-matched
       `Gibbs`, `TOI Droplet Pure`, and separated `TOI ArithHorizon`) + offline `nu` sweep!
  4  — Benchmark 4: `BABILong` buried in *Sherlock Holmes* (`1K..8K+` tok), ALL 7 arms:
       `Direct`, `Direct+StepByStep`, `BM25-1Hop`, repaired `BM25-2Hop`, `LexFilter+Generic`,
       `LexFilter+Rules`, and `TOI Blackboard` + paired McNemar vs `LexFilter+Generic`!

Per-item JSONL records are flushed immediately to `<output_stem>_<bench>.jsonl`; pass
`--resume` to continue cleanly after a Slurm timeout losing at most 1 item!
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from observer_genesis.prose_corpora import (
    load_sherlock_holmes_corpus,
    make_long_chapter_memory_corpus,
)
from observer_genesis.prose_metrics import (
    LongRangeDistanceSuite,
    build_long_range_distance_suite,
    evaluate_long_range_distance_curve,
)
from observer_genesis.qwen_toi import (
    FROZEN_PHASE8_CONFIG,
    QwenBackend,
    QwenTOIEpistemicBlackboard,
    QwenTOIFastMemory,
    QwenTOIGSM8KSolver,
    QwenTOIKnavesSolver,
    evaluate_weighting_rules_offline,
    extract_gsm8k_gold,
    generate_knaves_suite,
    gsm8k_matches,
    make_babilong_sherlock_suite,
    paired_mcnemar_exact,
    wilson_ci95,
)


def _load_jsonl(path: Path) -> Dict[int, dict]:
    records: Dict[int, dict] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[int(rec["item_id"])] = rec
    return records


def _append_jsonl(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
        f.flush()


def _aggregate_arm_stats(records: Sequence[dict]) -> dict:
    agg: Dict[str, Dict[str, float]] = defaultdict(lambda: {"fwd_tokens": 0, "gen_tokens": 0, "n_truncated": 0, "elapsed_s": 0.0})
    for r in records:
        for arm, st in r.get("arm_stats", {}).items():
            agg[arm]["fwd_tokens"] += int(st.get("fwd_tokens", 0))
            agg[arm]["gen_tokens"] += int(st.get("gen_tokens", 0))
            agg[arm]["n_truncated"] += int(st.get("n_truncated", 0))
            agg[arm]["elapsed_s"] = round(agg[arm]["elapsed_s"] + float(st.get("elapsed_s", 0.0)), 2)
    return dict(agg)


def _evaluate_already_seen_control(suite: LongRangeDistanceSuite) -> Dict[str, dict]:
    """Zero-LLM sanity control (Referee Report Appendix A.4): prefer word already seen in prefix!"""
    out: Dict[str, dict] = {}
    for lbl, pairs in suite.buckets.items():
        if not pairs:
            out[lbl] = {"n": 0, "acc": 0.5}
            continue
        wins = 0.0
        for pref, good, bad in pairs:
            p_low = pref.decode("utf-8", errors="replace").lower()
            g_ws = re.findall(r"\b[A-Za-z]{4,}\b", good.decode("utf-8", errors="replace"))
            b_ws = re.findall(r"\b[A-Za-z]{4,}\b", bad.decode("utf-8", errors="replace"))
            g_diff = [w.lower() for w in g_ws if w.lower() not in {x.lower() for x in b_ws}]
            b_diff = [w.lower() for w in b_ws if w.lower() not in {x.lower() for x in g_ws}]
            g_in = any(re.search(rf"\b{re.escape(w)}\b", p_low) for w in g_diff)
            b_in = any(re.search(rf"\b{re.escape(w)}\b", p_low) for w in b_diff)
            if g_in and not b_in:
                wins += 1.0
            elif g_in == b_in:
                wins += 0.5
        out[lbl] = {"n": len(pairs), "acc": round(wins / len(pairs), 4)}
    return out


def _load_gsm8k_test(n_samples: int, seed: int) -> List[dict]:
    local_json = ROOT / "data" / "gsm8k_test.json"
    if local_json.exists():
        rows = json.loads(local_json.read_text(encoding="utf-8"))
    else:
        from datasets import load_dataset

        ds = load_dataset("openai/gsm8k", "main", split="test")
        rows = [{"question": r["question"], "answer": r["answer"]} for r in ds]
    if n_samples >= len(rows):
        return rows
    rng = np.random.default_rng(seed)
    idx = sorted(int(i) for i in rng.choice(len(rows), size=n_samples, replace=False))
    return [rows[i] for i in idx]


# =============================================================================
# BENCHMARK 1A: MEMORIZED SHERLOCK HOLMES (HONEST NULL CONTROL)
# =============================================================================

def run_benchmark_1a_sherlock_fast_memory(backend: QwenBackend, window_tokens: int, seed: int) -> dict:
    print("\n" + "=" * 116)
    print(f"BENCHMARK 1A: STRICTLY CAUSAL FAST TOI ON MEMORIZED 1892 SHERLOCK HOLMES (NULL CONTROL, W={window_tokens})")
    print("=" * 116)
    t0 = time.time()
    sh = load_sherlock_holmes_corpus(n_test_adventures=3, seed=seed)

    hybrid = QwenTOIFastMemory(
        name=f"Qwen_TOI_FastMem_W{window_tokens}",
        backend=backend,
        window_tokens=window_tokens,
        stride_tokens=max(128, window_tokens // 2),
    )
    hybrid.fit_corpus_stats(sh.train_stories[:-1])
    cal = hybrid.calibrate_on_validation_text(sh.train_stories[-1])
    slow = hybrid.clone_slow_only(f"Qwen_SlowOnly_W{window_tokens}")
    print(f"  [Calibrated on held-out train chapter] val_slow={cal['val_slow_bpb']:.4f} -> val_hybrid={cal['val_hybrid_bpb']:.4f} b/B | betas={cal['best_betas']}")

    n_bytes = len(sh.test_bytes)
    t_s = time.time()
    slow_bpb = slow.score_bytes_bits(sh.test_bytes) / n_bytes
    dt_slow = time.time() - t_s
    t_h = time.time()
    hyb_bpb = hybrid.score_bytes_bits(sh.test_bytes) / n_bytes
    dt_hyb = time.time() - t_h
    print(f"  [Unseen Test 147 KB] {slow.name:28s}: OOS = {slow_bpb:.4f} b/B ({dt_slow:.1f}s)")
    print(f"  [Unseen Test 147 KB] {hybrid.name:28s}: OOS = {hyb_bpb:.4f} b/B ({dt_hyb:.1f}s, delta = {hyb_bpb - slow_bpb:+.4f})")

    bins = ((60, 350), (420, 740), (800, 1800), (2600, 12000))
    dist_oov = build_long_range_distance_suite(
        sh.test_stories, sh.train_stories, distance_bins=bins, max_per_bin=30, oov_only=True, seed=seed
    )
    c_oov_slow = evaluate_long_range_distance_curve(slow, dist_oov)
    c_oov_hyb = evaluate_long_range_distance_curve(hybrid, dist_oov)
    dt = time.time() - t0
    print(f"  [Benchmark 1A elapsed: {dt:.1f}s]")
    return {
        "strictly_causal": True,
        "window_tokens": window_tokens,
        "calibration": cal,
        "test_bytes": n_bytes,
        "slow_oos_bpb": round(slow_bpb, 4),
        "hybrid_oos_bpb": round(hyb_bpb, 4),
        "oos_delta_bpb": round(hyb_bpb - slow_bpb, 4),
        "slow_time_s": round(dt_slow, 1),
        "hybrid_time_s": round(dt_hyb, 1),
        "distance_oov": {slow.name: c_oov_slow, hybrid.name: c_oov_hyb},
        "elapsed_s": round(dt, 1),
    }


# =============================================================================
# BENCHMARK 1B: STRICTLY CAUSAL FAST TOI VS W=1024, FULL PREFIX & ALREADY-SEEN
# =============================================================================

def run_benchmark_1b_unseen_fast_memory(backend: QwenBackend, window_tokens: int = 256, seed: int = 42) -> dict:
    """Referee-Audited Benchmark 1B: Unseen Character/Object Cast (Shared Chapter Templates).

    Compares strictly causal `Qwen_TOI_FastMem_W256` directly beside:
      - `Qwen_SlowOnly_W256` (short-window baseline)
      - `Qwen_SlowOnly_W1024` (longer native Qwen window baseline — Referee Report §4.2!)
      - `Qwen_SlowOnly_FullPrefix` (full native prefix on recall — Referee Report §4.2!)
      - `ZeroLLM_AlreadySeenInPrefix` (no-model sanity control — Referee Report Appendix A.4!)
    """
    print("\n" + "=" * 116)
    print(f"BENCHMARK 1B: STRICTLY CAUSAL FAST TOI VS W=1024 & FULL-PREFIX ON UNSEEN-CAST CHAPTERS (W={window_tokens})")
    print("=" * 116)
    t0 = time.time()
    lc = make_long_chapter_memory_corpus(n_train_chapters=24, n_test_known=8, n_test_oov=16, seed=seed)

    hybrid = QwenTOIFastMemory(
        name=f"Qwen_TOI_FastMem_W{window_tokens}",
        backend=backend,
        window_tokens=window_tokens,
        stride_tokens=max(64, window_tokens // 2),
    )
    hybrid.fit_corpus_stats(lc.train_stories[:20])
    val_text = "\n\n".join(lc.train_stories[20:])
    cal = hybrid.calibrate_on_validation_text(val_text)

    slow_w256 = hybrid.clone_slow_only(f"Qwen_SlowOnly_W{window_tokens}", window_tokens=window_tokens)
    slow_w1024 = hybrid.clone_slow_only("Qwen_SlowOnly_W1024", window_tokens=1024)
    slow_full = hybrid.clone_slow_only("Qwen_SlowOnly_FullPrefix", window_tokens=4096)

    print(f"  [Calibrated strictly causally on train slice] val_slow={cal['val_slow_bpb']:.4f} -> val_hybrid={cal['val_hybrid_bpb']:.4f} b/B | betas={cal['best_betas']}")

    oov_stories = lc.test_stories[8:]
    oov_bytes = ("\n\n".join(oov_stories)).encode("ascii")
    nb = len(oov_bytes)

    s_t = time.time()
    bpb_w256 = slow_w256.score_bytes_bits(oov_bytes) / nb
    dt_w256 = time.time() - s_t

    h_t = time.time()
    bpb_hyb = hybrid.score_bytes_bits(oov_bytes) / nb
    dt_hyb = time.time() - h_t

    w1024_t = time.time()
    bpb_w1024 = slow_w1024.score_bytes_bits(oov_bytes) / nb
    dt_w1024 = time.time() - w1024_t

    print(f"  [Unseen-Cast OOS {nb//1024} KB] {'Qwen_SlowOnly_W256':28s}: {bpb_w256:.4f} b/B ({dt_w256:5.1f}s)")
    print(f"  [Unseen-Cast OOS {nb//1024} KB] {hybrid.name:28s}: {bpb_hyb:.4f} b/B ({dt_hyb:5.1f}s, delta vs W256 = {bpb_hyb - bpb_w256:+.4f})")
    print(f"  [Unseen-Cast OOS {nb//1024} KB] {'Qwen_SlowOnly_W1024':28s}: {bpb_w1024:.4f} b/B ({dt_w1024:5.1f}s, delta vs W256 = {bpb_w1024 - bpb_w256:+.4f})")

    bins = ((60, 350), (420, 740), (800, 1500), (1600, 3500))
    dist_oov = build_long_range_distance_suite(
        oov_stories, lc.train_stories, distance_bins=bins, max_per_bin=30, oov_only=True, seed=seed
    )
    c_w256 = evaluate_long_range_distance_curve(slow_w256, dist_oov)
    c_hyb = evaluate_long_range_distance_curve(hybrid, dist_oov)
    c_full = evaluate_long_range_distance_curve(slow_full, dist_oov)
    c_seen = _evaluate_already_seen_control(dist_oov)

    print("\n  UNSEEN-CAST ENTITY RECALL (PMI Acc % & bits; plus Full-Prefix & Zero-LLM AlreadySeen controls):")
    hdr = f"  {'Model':28s} | " + " | ".join(f"{k:>17s}" for k in c_w256.keys())
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for nm, crv in [(slow_w256.name, c_w256), (hybrid.name, c_hyb), (slow_full.name, c_full)]:
        cells = [f"{v['pmi_acc']*100:5.1f}% ({v['pmi_delta_bits']:+5.2f}b)" for v in crv.values()]
        print(f"  {nm:28s} | " + " | ".join(f"{c:>17s}" for c in cells))
    seen_cells = [f"{v['acc']*100:5.1f}% (no-LLM)" for v in c_seen.values()]
    print(f"  {'ZeroLLM_AlreadySeen':28s} | " + " | ".join(f"{c:>17s}" for c in seen_cells))

    dt = time.time() - t0
    print(f"  [Benchmark 1B elapsed: {dt:.1f}s]")
    return {
        "strictly_causal": True,
        "window_tokens": window_tokens,
        "calibration": cal,
        "test_bytes": nb,
        "oos_bpb": {
            "slow_w256": round(bpb_w256, 4),
            "hybrid_w256_causal": round(bpb_hyb, 4),
            "slow_w1024": round(bpb_w1024, 4),
        },
        "oos_time_s": {
            "slow_w256": round(dt_w256, 1),
            "hybrid_w256_causal": round(dt_hyb, 1),
            "slow_w1024": round(dt_w1024, 1),
        },
        "distance_oov": {
            slow_w256.name: c_w256,
            hybrid.name: c_hyb,
            slow_full.name: c_full,
            "ZeroLLM_AlreadySeen": c_seen,
        },
        "elapsed_s": round(dt, 1),
    }


# =============================================================================
# BENCHMARK 2: KNIGHTS & KNAVES (PER-ITEM JSONL + CRITIC-ONLY + SLOPE-MATCHED)
# =============================================================================

def run_benchmark_2_knaves(
    backend: QwenBackend,
    per_n: int,
    k_observers: int,
    k_big: int,
    seed: int,
    jsonl_path: Path,
    resume: bool,
    puzzle_chunk: int = 1,
) -> dict:
    print("\n" + "=" * 116)
    print(
        f"BENCHMARK 2: KNIGHTS & KNAVES (N=3..6, {per_n}/level, K={k_observers} vs SC@{k_big} + "
        f"Critic-Only + Slope-Matched, chunk={puzzle_chunk})"
    )
    print(f"  JSONL ledger: {jsonl_path} (resume={resume}, seed={seed})")
    print("=" * 116)
    t0 = time.time()
    puzzles = generate_knaves_suite({3: per_n, 4: per_n, 5: per_n, 6: per_n}, seed=seed)
    solver = QwenTOIKnavesSolver(backend, k_observers=k_observers, k_big_baseline=k_big)

    existing = _load_jsonl(jsonl_path) if resume else {}
    if not resume and jsonl_path.exists():
        jsonl_path.unlink()

    records_by_id: Dict[int, dict] = dict(existing)
    pending_ids = [idx for idx in range(len(puzzles)) if idx not in records_by_id]
    p_chunk = max(1, int(puzzle_chunk))

    for b0 in range(0, len(pending_ids), p_chunk):
        batch_ids = pending_ids[b0 : b0 + p_chunk]
        batch_pzs = [puzzles[i] for i in batch_ids]
        batch_seeds = [seed + i * 17 for i in batch_ids]
        if len(batch_ids) == 1:
            batch_recs = [solver.solve_puzzle(batch_ids[0], batch_pzs[0], seed=batch_seeds[0])]
        else:
            batch_recs = solver.solve_puzzles_batched(batch_ids, batch_pzs, batch_seeds)
        for rec in batch_recs:
            _append_jsonl(jsonl_path, rec)
            records_by_id[int(rec["item_id"])] = rec

        n_cur = len(records_by_id)
        if n_cur % max(1, min(per_n, 20)) < p_chunk or n_cur == len(puzzles):
            cur_list = [records_by_id[i] for i in sorted(records_by_id.keys())]
            acc = lambda k: sum(1 for r in cur_list if r[k] == r["gold_key"]) / max(1, len(cur_list)) * 100.0
            print(
                f"  [Progress {n_cur:3d}/{len(puzzles)} | {time.time()-t0:6.1f}s] "
                f"Gr={acc('greedy'):5.1f}% | SC@{k_observers}={acc('gibbs_sc_k'):5.1f}% | "
                f"SC@16={acc('gibbs_sc_16'):5.1f}% | SC@{k_big}={acc('gibbs_sc_big'):5.1f}% | "
                f"CritRnd={acc('critic_only_random_k'):5.1f}% | Argmin={acc('argmin_e'):5.1f}% | "
                f"GibbsM={acc('gibbs_matched'):5.1f}% | TOI05={acc('toi_droplet_pure'):5.1f}%"
            )

    records = [records_by_id[i] for i in range(len(puzzles))]

    methods = (
        "greedy",
        "gibbs_sc_k",
        "gibbs_sc_16",
        "gibbs_sc_big",
        "critic_only_random_k",
        "critic_only_all_2n",
        "argmin_e",
        "gibbs_matched",
        "toi_droplet_pure",
    )

    print(
        f"\n  {'Level':6s} | {'N':>3s} | {'Chnc':>5s} | {'Grdy':>5s} | {'SC@'+str(k_observers):>5s} | "
        f"{'SC@16':>5s} | {'SC@'+str(k_big):>5s} | {'CrRnd':>5s} | {'Cr2^N':>5s} | {'Argmn':>5s} | {'GibbM':>5s} | {'TOI.5':>5s}"
    )
    print("  " + "-" * 96)
    summary_by_n = {}
    for n in (3, 4, 5, 6):
        sub = [r for r in records if r["n_agents"] == n]
        nn = max(1, len(sub))
        row = {"n": len(sub), "chance": round(1.0 / float((1 << n) - 2), 4)}
        for m in methods:
            if m == "critic_only_all_2n" and n > 4:
                row[m] = None
            else:
                row[m] = round(sum(1 for r in sub if r[m] == r["gold_key"]) / nn, 4)
        row["re_evolved"] = sum(1 for r in sub if r["re_evolved"])
        row["parse_fail_rate_k"] = round(sum(r["parse_fails_k"] for r in sub) / max(1, len(sub) * k_observers), 4)
        summary_by_n[f"N={n}"] = row
        c2n_s = f"{row['critic_only_all_2n']*100:4.1f}%" if row["critic_only_all_2n"] is not None else "  n/a"
        print(
            f"  {'N='+str(n):6s} | {len(sub):3d} | {row['chance']*100:4.1f}% | {row['greedy']*100:4.1f}% | "
            f"{row['gibbs_sc_k']*100:4.1f}% | {row['gibbs_sc_16']*100:4.1f}% | {row['gibbs_sc_big']*100:4.1f}% | "
            f"{row['critic_only_random_k']*100:4.1f}% | {c2n_s:>5s} | {row['argmin_e']*100:4.1f}% | "
            f"{row['gibbs_matched']*100:4.1f}% | {row['toi_droplet_pure']*100:4.1f}%"
        )

    nn = max(1, len(records))
    overall = {
        "n": len(records),
        "chance_mean": round(float(np.mean([r["chance_prob"] for r in records])), 4),
        "re_evolved": sum(1 for r in records if r["re_evolved"]),
        "parse_fail_rate_k": round(sum(r["parse_fails_k"] for r in records) / max(1, len(records) * k_observers), 4),
    }
    for m in methods:
        if m == "critic_only_all_2n":
            sub34 = [r for r in records if r["n_agents"] <= 4]
            hits = sum(1 for r in sub34 if r[m] == r["gold_key"])
            overall["critic_only_all_2n_N34"] = {
                "hits": hits, "n": len(sub34), "acc": round(hits / max(1, len(sub34)), 4), "ci95": list(wilson_ci95(hits, len(sub34)))
            }
        else:
            hits = sum(1 for r in records if r[m] == r["gold_key"])
            overall[m] = {"hits": hits, "acc": round(hits / nn, 4), "ci95": list(wilson_ci95(hits, nn))}

    print("  " + "-" * 96)
    print(
        f"  {'ALL':6s} | {len(records):3d} | {overall['chance_mean']*100:4.1f}% | {overall['greedy']['acc']*100:4.1f}% | "
        f"{overall['gibbs_sc_k']['acc']*100:4.1f}% | {overall['gibbs_sc_16']['acc']*100:4.1f}% | {overall['gibbs_sc_big']['acc']*100:4.1f}% | "
        f"{overall['critic_only_random_k']['acc']*100:4.1f}% | {'(3-4)':>5s} | {overall['argmin_e']['acc']*100:4.1f}% | "
        f"{overall['gibbs_matched']['acc']*100:4.1f}% | {overall['toi_droplet_pure']['acc']*100:4.1f}%"
    )

    # Paired McNemar tests & full offline slope-matched nu sweep!
    ok_toi = [r["toi_droplet_pure"] == r["gold_key"] for r in records]
    ok_scbig = [r["gibbs_sc_big"] == r["gold_key"] for r in records]
    ok_crnd = [r["critic_only_random_k"] == r["gold_key"] for r in records]
    ok_gm = [r["gibbs_matched"] == r["gold_key"] for r in records]
    ok_arg = [r["argmin_e"] == r["gold_key"] for r in records]

    mcnemar = {
        "toi_vs_sc_big": paired_mcnemar_exact(ok_toi, ok_scbig),
        "toi_vs_critic_only_random_k": paired_mcnemar_exact(ok_toi, ok_crnd),
        "toi_vs_gibbs_matched": paired_mcnemar_exact(ok_toi, ok_gm),
        "toi_vs_argmin_e": paired_mcnemar_exact(ok_toi, ok_arg),
    }
    offline_nu = evaluate_weighting_rules_offline(
        records, frozen_beta=FROZEN_PHASE8_CONFIG["knaves_beta_matched"]
    )
    arm_totals = _aggregate_arm_stats(records)
    print("\n  [Per-Arm Token & Truncation Totals]:", json.dumps(arm_totals))
    print("  [Paired McNemar TOI vs SC@big / CritRnd / GibbsMatched / Argmin]:")
    for k, v in mcnemar.items():
        print(f"    {k:32s}: diff={v['diff']*100:+5.1f} pts (a_only={v['a_only']}, b_only={v['b_only']}, p={v['p_value']})")

    dt = time.time() - t0
    print(f"  [Benchmark 2 elapsed: {dt:.1f}s]")
    return {
        "seed": seed,
        "jsonl_path": str(jsonl_path),
        "k_observers": k_observers,
        "k_big": k_big,
        "by_n": summary_by_n,
        "overall": overall,
        "mcnemar": mcnemar,
        "offline_slope_matched_analysis": offline_nu,
        "arm_token_totals": arm_totals,
        "elapsed_s": round(dt, 1),
    }


# =============================================================================
# BENCHMARK 3: OFFICIAL GSM8K (PER-ITEM JSONL + SLOPE-MATCHED + MCNEMAR)
# =============================================================================

def run_benchmark_3_gsm8k(
    backend: QwenBackend,
    n_samples: int,
    k_observers: int,
    k_big: int,
    seed: int,
    jsonl_path: Path,
    resume: bool,
) -> dict:
    print("\n" + "=" * 116)
    print(f"BENCHMARK 3: OFFICIAL GSM8K TEST SET (N={n_samples}, K={k_observers} vs SC@{k_big} + Slope-Matched)")
    print(f"  JSONL ledger: {jsonl_path} (resume={resume}, seed={seed})")
    print("=" * 116)
    t0 = time.time()
    rows = _load_gsm8k_test(n_samples, seed=seed)
    solver = QwenTOIGSM8KSolver(backend, k_observers=k_observers, k_big_baseline=k_big)

    existing = _load_jsonl(jsonl_path) if resume else {}
    if not resume and jsonl_path.exists():
        jsonl_path.unlink()

    records: List[dict] = []
    for idx, row in enumerate(rows):
        if idx in existing:
            rec = existing[idx]
        else:
            gold_key = extract_gsm8k_gold(row["answer"])
            rec = solver.solve_problem(idx, row["question"], gold_key=gold_key, seed=seed + idx * 31)
            _append_jsonl(jsonl_path, rec)
        records.append(rec)

        if (idx + 1) % 20 == 0 or idx + 1 == len(rows):
            nc = len(records)
            acc = lambda k: sum(1 for r in records if gsm8k_matches(r[k], r["gold_key"])) / nc * 100.0
            print(
                f"  [Progress {nc:4d}/{len(rows)}] "
                f"Gr={acc('greedy'):5.1f}% | SC@{k_observers}={acc('gibbs_sc_k'):5.1f}% | "
                f"SC@{k_big}={acc('gibbs_sc_2k'):5.1f}% | Argmin={acc('argmin_e'):5.1f}% | "
                f"GibbsM={acc('gibbs_matched'):5.1f}% | TOI_Pure={acc('toi_droplet_pure'):5.1f}% | "
                f"TOI_Arith={acc('toi_droplet_arith'):5.1f}%"
            )

    methods = ("greedy", "gibbs_sc_k", "gibbs_sc_2k", "argmin_e", "gibbs_matched", "toi_droplet_pure", "toi_droplet_arith")
    n_tot = max(1, len(records))
    contested = [r for r in records if r["n_unique"] >= 2]
    acc_all = {}
    acc_con = {}
    for m in methods:
        ha = sum(1 for r in records if gsm8k_matches(r[m], r["gold_key"]))
        hc = sum(1 for r in contested if gsm8k_matches(r[m], r["gold_key"]))
        acc_all[m] = {"hits": ha, "acc": round(ha / n_tot, 4), "ci95": list(wilson_ci95(ha, n_tot))}
        acc_con[m] = {"hits": hc, "acc": round(hc / max(1, len(contested)), 4)}

    ok_toi = [gsm8k_matches(r["toi_droplet_pure"], r["gold_key"]) for r in records]
    ok_sck = [gsm8k_matches(r["gibbs_sc_k"], r["gold_key"]) for r in records]
    ok_sc2k = [gsm8k_matches(r["gibbs_sc_2k"], r["gold_key"]) for r in records]
    ok_gm = [gsm8k_matches(r["gibbs_matched"], r["gold_key"]) for r in records]
    ok_arg = [gsm8k_matches(r["argmin_e"], r["gold_key"]) for r in records]

    mcnemar = {
        "toi_vs_sc_k": paired_mcnemar_exact(ok_toi, ok_sck),
        "toi_vs_sc_2k": paired_mcnemar_exact(ok_toi, ok_sc2k),
        "toi_vs_gibbs_matched": paired_mcnemar_exact(ok_toi, ok_gm),
        "toi_vs_argmin_e": paired_mcnemar_exact(ok_toi, ok_arg),
    }
    offline_nu = evaluate_weighting_rules_offline(
        records, frozen_beta=FROZEN_PHASE8_CONFIG["gsm8k_beta_matched"]
    )
    arm_totals = _aggregate_arm_stats(records)

    print("\n  GSM8K FINAL SUMMARY:")
    for m in methods:
        print(
            f"    {m:20s}: All={acc_all[m]['acc']*100:5.1f}% ({acc_all[m]['hits']}/{n_tot}, CI={acc_all[m]['ci95']}) | "
            f"Contested (n={len(contested)})={acc_con[m]['acc']*100:5.1f}%"
        )
    print("  [Per-Arm Token & Truncation Totals]:", json.dumps(arm_totals))
    dt = time.time() - t0
    print(f"  [Benchmark 3 elapsed: {dt:.1f}s]")
    return {
        "seed": seed,
        "jsonl_path": str(jsonl_path),
        "n_samples": len(records),
        "n_contested": len(contested),
        "parse_fail_rate_k": round(sum(r["parse_fails_k"] for r in records) / max(1, len(records) * k_observers), 4),
        "n_re_evolved": sum(1 for r in records if r["re_evolved"]),
        "accuracy_all": acc_all,
        "accuracy_contested": acc_con,
        "mcnemar": mcnemar,
        "offline_slope_matched_analysis": offline_nu,
        "arm_token_totals": arm_totals,
        "elapsed_s": round(dt, 1),
    }


# =============================================================================
# BENCHMARK 4: BABILONG SHERLOCK — ALL 7 REFEREE ARMS + MCNEMAR VS LEXFILTER
# =============================================================================

def run_benchmark_4_babilong(
    backend: QwenBackend,
    token_lengths: List[int],
    per_len: int,
    seed: int,
    jsonl_path: Path,
    resume: bool,
) -> dict:
    print("\n" + "=" * 116)
    print(f"BENCHMARK 4: BABILONG SHERLOCK — ALL 7 REFEREE ARMS ({token_lengths} tok, {per_len}/len)")
    print(f"  JSONL ledger: {jsonl_path} (resume={resume}, seed={seed})")
    print("=" * 116)
    t0 = time.time()
    sh = load_sherlock_holmes_corpus(n_test_adventures=3, seed=seed)
    suite = make_babilong_sherlock_suite(
        sh.test_stories, backend.tokenizer, token_lengths=token_lengths, examples_per_length=per_len, seed=seed
    )
    runner = QwenTOIEpistemicBlackboard(backend)

    existing = _load_jsonl(jsonl_path) if resume else {}
    if not resume and jsonl_path.exists():
        jsonl_path.unlink()

    records: List[dict] = []
    arms = (
        ("direct_ok", "Direct"),
        ("direct_sbs_ok", "Dir+SbS"),
        ("bm25_1hop_ok", "BM25-1H"),
        ("bm25_2hop_fixed_ok", "BM25-2H"),
        ("lex_filter_generic_ok", "LexFilt"),
        ("lex_filter_rules_ok", "Lex+Rul"),
        ("toi_blackboard_ok", "TOI_BB"),
    )

    for idx, ex in enumerate(suite):
        if idx in existing:
            rec = existing[idx]
        else:
            rec = runner.evaluate_example(idx, ex)
            _append_jsonl(jsonl_path, rec)
        records.append(rec)

        if (idx + 1) % max(1, per_len) == 0 or idx + 1 == len(suite):
            L = ex.target_tokens
            sub = [r for r in records if r["target_tokens"] == L]
            bn = max(1, len(sub))
            parts = " | ".join(f"{lbl}={sum(1 for r in sub if r[k])/bn*100:5.1f}%" for k, lbl in arms)
            print(f"  [L={L:5d} tok ({len(sub):2d}/{per_len})] {parts}")

    print(
        f"\n  {'Length':9s} | {'N':>3s} | "
        + " | ".join(f"{lbl:>7s}" for _, lbl in arms)
        + f" | {'Comp':>6s} | {'SentExt':>7s}"
    )
    print("  " + "-" * 102)
    summary_by_len = {}
    for L in token_lengths:
        sub = [r for r in records if r["target_tokens"] == L]
        bn = max(1, len(sub))
        row = {
            "n": len(sub),
            "mean_compression_x": round(float(np.mean([r["compression_ratio"] for r in sub])), 1),
            "mean_sentence_extinction": round(float(np.mean([r["n_extinct_sents"] / max(1, r["n_sents"]) for r in sub])), 3),
        }
        for k, _ in arms:
            row[k.replace("_ok", "")] = round(sum(1 for r in sub if r[k]) / bn, 4)
        summary_by_len[f"{L}_tok"] = row
        cells = " | ".join(f"{row[k.replace('_ok','')]*100:6.1f}%" for k, _ in arms)
        print(f"  {str(L)+' tok':9s} | {len(sub):3d} | {cells} | {row['mean_compression_x']:5.1f}x | {row['mean_sentence_extinction']*100:6.1f}%")

    nn = max(1, len(records))
    overall = {"n": len(records)}
    for k, _ in arms:
        h = sum(1 for r in records if r[k])
        overall[k.replace("_ok", "")] = {"hits": h, "acc": round(h / nn, 4), "ci95": list(wilson_ci95(h, nn))}

    print("  " + "-" * 102)
    cells = " | ".join(f"{overall[k.replace('_ok','')]['acc']*100:6.1f}%" for k, _ in arms)
    print(f"  {'OVERALL':9s} | {len(records):3d} | {cells} |")

    ok_bb = [r["toi_blackboard_ok"] for r in records]
    ok_lf = [r["lex_filter_generic_ok"] for r in records]
    ok_bm2 = [r["bm25_2hop_fixed_ok"] for r in records]
    ok_dsbs = [r["direct_sbs_ok"] for r in records]
    mcnemar = {
        "toi_bb_vs_lex_filter_generic": paired_mcnemar_exact(ok_bb, ok_lf),
        "toi_bb_vs_bm25_2hop_fixed": paired_mcnemar_exact(ok_bb, ok_bm2),
        "toi_bb_vs_direct_sbs": paired_mcnemar_exact(ok_bb, ok_dsbs),
    }
    arm_totals = _aggregate_arm_stats(records)
    print("\n  [Paired McNemar TOI_BB vs LexFilter / BM25-2H-Fixed / Direct+SbS]:")
    for k, v in mcnemar.items():
        print(f"    {k:32s}: diff={v['diff']*100:+5.1f} pts (a_only={v['a_only']}, b_only={v['b_only']}, p={v['p_value']})")
    print("  [Per-Arm Token Totals]:", json.dumps(arm_totals))

    dt = time.time() - t0
    print(f"  [Benchmark 4 elapsed: {dt:.1f}s]")
    return {
        "seed": seed,
        "jsonl_path": str(jsonl_path),
        "by_length": summary_by_len,
        "overall": overall,
        "mcnemar": mcnemar,
        "arm_token_totals": arm_totals,
        "elapsed_s": round(dt, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 8 (Referee-Audited): Pretrained Qwen2.5 + TOI Suite")
    default_local = ROOT / ".hf_cache" / "Qwen2.5-1.5B-Instruct"
    parser.add_argument(
        "--model",
        type=str,
        default=str(default_local) if default_local.exists() else "Qwen/Qwen2.5-1.5B-Instruct",
        help="Local path or HuggingFace model ID (e.g. Qwen/Qwen2.5-7B-Instruct, 14B, 32B)",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="bfloat16, float16, or float32")
    parser.add_argument("--device-map", type=str, default=None, help="Set 'auto' for multi-GPU")
    parser.add_argument("--batch-size", type=int, default=16, help="Max generation batch size")
    parser.add_argument("--puzzle-chunk", type=int, default=1, help="Puzzles to batch simultaneously on Knaves (e.g. 8-16 on GH200!)")
    parser.add_argument("--k-observers", type=int, default=8, help="Competing TOI observers K")
    parser.add_argument("--k-big-gsm8k", type=int, default=16, help="Compute-matched SC baseline on GSM8K")
    parser.add_argument("--k-big-knaves", type=int, default=32, help="Compute-matched SC baseline on Knaves (32 matches re-evol)")
    parser.add_argument("--window-tokens", type=int, default=512, help="Sliding window for Benchmark 1A")
    parser.add_argument("--n-gsm8k", type=int, default=100, help="Number of official GSM8K test problems (1319 = full)")
    parser.add_argument("--knaves-per-n", type=int, default=12, help="Puzzles per agent count N in {3,4,5,6}")
    parser.add_argument("--babilong-per-len", type=int, default=15, help="Examples per token length in BABILong")
    parser.add_argument("--babilong-lengths", type=str, default="1024,2048,4096,8192", help="Comma-separated lengths")
    parser.add_argument("--benchmarks", type=str, default="1,5,2,3,4", help="Subset: 1=1A, 5=1B, 2=Knaves, 3=GSM8K, 4=BABILong")
    parser.add_argument("--seed", type=int, default=42, help="Use a new seed (e.g. 2026) for Vista test stages 2-3!")
    parser.add_argument("--resume", action="store_true", help="Resume from existing per-item JSONL files")
    parser.add_argument("--merge", action="store_true", help="Merge into existing summary JSON if present")
    parser.add_argument("--output", type=str, default=str(ROOT / "experiments" / "phase8_qwen_toi_results.json"))
    args = parser.parse_args()

    t_all = time.time()
    print("=" * 116)
    print("PHASE 8 (REFEREE-AUDITED): PRETRAINED OPEN-SOURCE QWEN2.5 + TOI SUITE")
    print(
        f"  Model: {args.model} | dtype={args.dtype} | batch={args.batch_size} | seed={args.seed} | "
        f"K={args.k_observers} | SC_knaves={args.k_big_knaves} | SC_gsm8k={args.k_big_gsm8k} | resume={args.resume}"
    )
    print("=" * 116)

    backend = QwenBackend(
        model_path_or_id=args.model,
        dtype=args.dtype,
        device_map=args.device_map,
        max_batch_size=args.batch_size,
    )
    print(f"  Loaded {backend.num_parameters:,} parameters on {backend.device} (vocab={backend.vocab_size:,}).")

    chosen = {int(x.strip()) for x in args.benchmarks.split(",") if x.strip()}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stem = out_path.with_suffix("")

    if args.merge and out_path.exists():
        report = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        report = {}
    report.update(
        {
            "model": args.model,
            "num_parameters": backend.num_parameters,
            "dtype": args.dtype,
            "seed": args.seed,
            "frozen_config": FROZEN_PHASE8_CONFIG,
        }
    )

    def _save() -> None:
        report["last_run_elapsed_s"] = round(time.time() - t_all, 1)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if 1 in chosen:
        report["benchmark1a_sherlock_null"] = run_benchmark_1a_sherlock_fast_memory(
            backend, window_tokens=args.window_tokens, seed=args.seed
        )
        _save()

    if 5 in chosen:
        report["benchmark1b_unseen_fast_memory"] = run_benchmark_1b_unseen_fast_memory(
            backend, window_tokens=256, seed=args.seed
        )
        _save()

    if 2 in chosen:
        report["benchmark2_knights_and_knaves"] = run_benchmark_2_knaves(
            backend,
            per_n=args.knaves_per_n,
            k_observers=args.k_observers,
            k_big=args.k_big_knaves,
            seed=args.seed,
            jsonl_path=Path(f"{stem}_knaves.jsonl"),
            resume=args.resume,
            puzzle_chunk=args.puzzle_chunk,
        )
        _save()

    if 3 in chosen:
        report["benchmark3_gsm8k"] = run_benchmark_3_gsm8k(
            backend,
            n_samples=args.n_gsm8k,
            k_observers=args.k_observers,
            k_big=args.k_big_gsm8k,
            seed=args.seed,
            jsonl_path=Path(f"{stem}_gsm8k.jsonl"),
            resume=args.resume,
        )
        _save()

    if 4 in chosen:
        lengths = [int(x.strip()) for x in args.babilong_lengths.split(",") if x.strip()]
        report["benchmark4_babilong_sherlock"] = run_benchmark_4_babilong(
            backend,
            token_lengths=lengths,
            per_len=args.babilong_per_len,
            seed=args.seed,
            jsonl_path=Path(f"{stem}_babilong.jsonl"),
            resume=args.resume,
        )
        _save()

    print("\n" + "=" * 116)
    print(f"PHASE 8 COMPLETE IN {time.time() - t_all:.1f}s -> Saved {out_path}")
    print("=" * 116)


if __name__ == "__main__":
    main()
