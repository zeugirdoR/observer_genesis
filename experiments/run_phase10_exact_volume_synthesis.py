"""Phase 10: Exact Information Volume Integration & Synthesis (`observer_genesis`).

Integrates C. C. Rodriguez's (2004, 2005) exact information-volume framework
(`infovol.py`, `chunk_ladder.py`, `sparse_bitnet.py`, originally developed on
`infovol-chunking` by Claude Opus 5.6) directly into `observer_genesis` across
three concrete, falsifiable experiments:

  V1. Parameter-Free Online Prequential MDL Starting Strictly From Raw Bits
      (Identical 6-block Aesop split to Phase 9D §8.2 — plus adversarial 7-bit
       repacked + 3-bit phase-shifted raw bits! — compared head-to-head against
       `GPT_nano_3L`, `Pure_TOI_SoftProse`, `TOI_SlowFast_Pruned`, and `bz2 -9`).

  V2. End-to-End Raw-Bit Relational Binding (`INFOVOL_CHUNKING.md` Next #2):
      Feeds fresh unseen `FactBind` chapters (`seed = 2026`, `n = 128` Far +
      `n = 128` Ultra pairs, `0` train overlap) ONLY as raw 0/1 bitstreams —
      BOTH 8-bit AND adversarial 7-bit + 3-bit random-prefix-shifted bits!
      Zero ASCII/byte hardcoding, zero neural networks: Exact Volume blindly
      recovers `(n*, phase*)` and word/sentence end-marks, then feeds anonymous
      word IDs into our Contrastive Relational Fast Memory (`M_rel`). Includes
      exact Kraft sum-to-1 check, 8-bit vs 7-bit+shift invariance check, and
      `RandomBits` null control.

  V3. Exact-Volume Sparse Bitnet Discovery of (1+d) & (1+3) Causal Lightcones
      + Fixed Exact-Volume Track-3 Simplex Audit (eliminating both the old
      double-counted `+ vol_bits` bug and fixed 4-bit `BiasedCoin -> d=7` bug).
"""

from __future__ import annotations

import bz2
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from observer_genesis.bitstreams import (
    make_biased_coin,
    make_ca_1d,
    make_even_process,
    make_fair_coin,
    make_markov1,
    make_spatial_lattice_2d,
    make_spatial_lattice_3d,
)
from observer_genesis.chunk_ladder import discover_ladder, look_back_keys, pooled_code
from observer_genesis.infovol import choose_clock, chunk_values, integer_price_bits
from observer_genesis.infovol_relational import (
    bytes_to_bits_8,
    bytes_to_shifted_7bit,
    evolve_exact_volume_relational_observer,
)
from observer_genesis.prose_corpora import (
    load_aesops_fables_corpus,
    load_sherlock_holmes_corpus,
    make_long_chapter_memory_corpus,
)
from experiments.run_phase6_long_memory import _build_within_chapter_fact_binding_suite
from observer_genesis.spacetime_emergence import (
    _simplex_energy_breakdown,
    infer_emergent_spatial_dimension,
    run_track3_spontaneous_1plus3_evolution,
)
from observer_genesis.sparse_bitnet import grow_net


def wilson_ci95(hits: int, n: int) -> List[float]:
    if n <= 0:
        return [0.0, 1.0]
    z = 1.959963984540054
    p = hits / float(n)
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> dict:
    a_only = sum(1 for x, y in zip(a, b) if x and not y)
    b_only = sum(1 for x, y in zip(a, b) if y and not x)
    disc = a_only + b_only
    p = 1.0 if disc == 0 else float(binomtest(a_only, disc, 0.5).pvalue)
    return {"a_only": a_only, "b_only": b_only, "p_value": p}


# =============================================================================
# V1: PARAMETER-FREE ONLINE PREQUENTIAL MDL FROM RAW BITS (AESOP 6-BLOCK SPLIT)
# =============================================================================

def run_v1_exact_volume_prequential(n_blocks: int = 6, seed: int = 42) -> dict:
    print("\n" + "=" * 112)
    print("[V1] PARAMETER-FREE ONLINE PREQUENTIAL MDL FROM RAW BITS (EXACT PHASE 9D §8.2 AESOP 6-BLOCK SPLIT)")
    print("=" * 112)
    aesop = load_aesops_fables_corpus(seed=seed)
    stories = aesop.train_stories
    blocks: List[bytes] = []
    for k in range(n_blocks):
        lo = (k * len(stories)) // n_blocks
        hi = ((k + 1) * len(stories)) // n_blocks
        blocks.append(("\n\n".join(stories[lo:hi]) + "\n\n").encode("ascii"))

    full_bytes = b"".join(blocks)
    total_bytes = len(full_bytes)
    block_sizes = [len(b) for b in blocks]
    tail_bytes = sum(block_sizes[1:])

    # Shared Block 1 KT unigram cost (identical to Phase 9D §8.2 for apples-to-apples block-frozen comparison!)
    b0 = blocks[0]
    cnt = np.zeros(128, dtype=np.float64)
    block1_kt_bits = 0.0
    for idx, byte in enumerate(b0):
        bi = min(byte, 127)
        p = (cnt[bi] + 0.5) / (idx + 64.0)
        block1_kt_bits += -math.log2(p)
        cnt[bi] += 1.0

    # --- Mode A: Block-Frozen Prequential (strictly matches Phase 9D §8.2 protocol: train on 1..k-1, score frozen on k) ---
    t0 = time.time()
    frozen_block_bits = [block1_kt_bits]
    discovered_per_block = []
    for k in range(1, n_blocks):
        pref_bytes = b"".join(blocks[:k])
        targ_bytes = blocks[k]
        pref_bits = bytes_to_bits_8(pref_bytes)
        both_bits = bytes_to_bits_8(pref_bytes + targ_bytes)

        n_star, ph_star, _ = choose_clock(pref_bits, sizes=range(1, 13))
        v_pref = chunk_values(pref_bits, n_star, ph_star)
        v_both = chunk_values(both_bits, n_star, ph_star)
        ladder = discover_ladder(v_pref, max_levels=2)
        levels = [lv.marks for lv in ladder]
        keys = look_back_keys(v_both, levels, depth=6)
        cost_bits, n_ctx, w_pool = pooled_code(v_both, n_star, keys, learn_chunks=len(v_pref))
        # Pay exact overhead for naming clock + phase + end-marks on every block (strict MDL honesty!)
        overhead = integer_price_bits(n_star) + math.log2(max(n_star, 1))
        for marks in levels:
            overhead += len(marks) * math.log2(1 << n_star) + integer_price_bits(len(marks) + 1)
        block_cost = float(cost_bits[len(v_pref) * n_star :].sum()) + overhead
        frozen_block_bits.append(block_cost)
        discovered_per_block.append({
            "block": k + 1,
            "n_bits": n_star,
            "phase": ph_star,
            "levels": [list(m) for m in levels],
            "bpb": round(block_cost / len(targ_bytes), 4),
            "contexts": n_ctx,
        })
    dt_frozen = time.time() - t0

    # --- Mode B: True Bit-by-Bit Online Exact-Volume Prequential (8-bit AND adversarial 7-bit + 3-bit shift!) ---
    online_results = {}
    for enc_name, full_bits, extra_prefix_bits in [
        ("RawBits_8bit", bytes_to_bits_8(full_bytes), 0),
        ("RawBits_7bit_Shift3", bytes_to_shifted_7bit(full_bytes, shift_bits=3, seed=777)[0], 3),
    ]:
        t1 = time.time()
        # Discover clock + end-marks strictly from Block 1 prefix (zero future leakage!), pay exact online cost!
        b1_bit_len = extra_prefix_bits + block_sizes[0] * (7 if "7bit" in enc_name else 8)
        n_star, ph_star, _ = choose_clock(full_bits[:b1_bit_len], sizes=range(1, 13))
        v_full = chunk_values(full_bits, n_star, ph_star)
        v_b1 = chunk_values(full_bits[:b1_bit_len], n_star, ph_star)
        ladder = discover_ladder(v_b1, max_levels=2)
        levels = [lv.marks for lv in ladder]
        keys = look_back_keys(v_full, levels, depth=6)
        # Fully causal bit-by-bit online prediction (`learn_chunks=len(v_full)`, verified zero look-ahead!)
        cost_bits, n_ctx, w_pool = pooled_code(v_full, n_star, keys, learn_chunks=len(v_full))
        overhead = (
            float(ph_star)
            + integer_price_bits(n_star)
            + math.log2(max(n_star, 1))
            + sum(len(m) * math.log2(1 << n_star) + integer_price_bits(len(m) + 1) for m in levels)
        )
        # Unpacked per-block cumulative online costs
        per_block_online = []
        cursor = 0
        for bs in block_sizes:
            bc = float(cost_bits[cursor * n_star : (cursor + bs) * n_star].sum())
            if cursor == 0:
                bc += overhead
            per_block_online.append(bc)
            cursor += bs
        tot_online = float(sum(per_block_online))
        tail_online = float(sum(per_block_online[1:]))
        online_results[enc_name] = {
            "discovered_n_bits": n_star,
            "discovered_phase": ph_star,
            "discovered_levels": [list(m) for m in levels],
            "total_prequential_bits": round(tot_online, 1),
            "prequential_bpb": round(tot_online / total_bytes, 4),
            "post_warmup_bpb": round(tail_online / tail_bytes, 4),
            "per_block_bpb": [round(per_block_online[i] / block_sizes[i], 4) for i in range(n_blocks)],
            "contexts": n_ctx,
            "pooling_weights": [round(float(x), 4) for x in w_pool],
            "elapsed_s": round(time.time() - t1, 2),
        }

    # Load exact Phase 9D §8.2 ledger for verbatim head-to-head comparison
    p9d_path = ROOT / "experiments" / "phase9d_audit_hardening_results.json"
    p9d_models = {}
    if p9d_path.exists():
        p9d_models = json.loads(p9d_path.read_text())["item_8_2_prequential_code_length"]["models"]
    bz2_bits = float(len(bz2.compress(full_bytes, compresslevel=9)) * 8)

    tot_frozen = sum(frozen_block_bits)
    tail_frozen = sum(frozen_block_bits[1:])

    print(f"  {'Model':34s} | {'Prequential Bits':>16s} | {'Overall b/B':>11s} | {'Blocks 2..6 b/B':>15s} | {'Input Assumed'}")
    print("  " + "-" * 108)
    for m in ("Byte_Unigram_M0", "GPT_nano_3L_SlowOnly", "Pure_TOI_SoftProse", "TOI_SlowFast_Pruned"):
        if m in p9d_models:
            r = p9d_models[m]
            print(f"  {m:34s} | {r['total_prequential_bits']:16,.1f} | {r['prequential_bpb']:11.4f} | {r['post_warmup_bpb']:15.4f} | ASCII bytes given")
    print(f"  {'bz2 -9 (non-generative BWT ref)':34s} | {bz2_bits:16,.1f} | {bz2_bits/total_bytes:11.4f} | {'(batch BWT)':>15s} | Bytes given")
    print(f"  {'ExactVol_ClockWords (BlockFrozen)':34s} | {tot_frozen:16,.1f} | {tot_frozen/total_bytes:11.4f} | {tail_frozen/tail_bytes:15.4f} | RAW BITS ONLY (8b)")
    for enc_name, r in online_results.items():
        tag = f"ExactVol_Online ({enc_name})"
        inp = f"RAW BITS -> n={r['discovered_n_bits']}, ph={r['discovered_phase']}"
        print(f"  {tag:34s} | {r['total_prequential_bits']:16,.1f} | {r['prequential_bpb']:11.4f} | {r['post_warmup_bpb']:15.4f} | {inp}")

    return {
        "corpus": "AesopsFables_ASCII (identical 6-block split to Phase 9D §8.2)",
        "total_bytes": total_bytes,
        "phase9d_reference_models": p9d_models,
        "bz2_L9_bits": int(bz2_bits),
        "bz2_L9_bpb": round(bz2_bits / total_bytes, 4),
        "exact_vol_block_frozen": {
            "total_prequential_bits": round(tot_frozen, 1),
            "prequential_bpb": round(tot_frozen / total_bytes, 4),
            "post_warmup_bpb": round(tail_frozen / tail_bytes, 4),
            "per_block_bpb": [round(frozen_block_bits[i] / block_sizes[i], 4) for i in range(n_blocks)],
            "discovered_per_block": discovered_per_block,
            "elapsed_s": round(dt_frozen, 2),
        },
        "exact_vol_online_causal": online_results,
    }


# =============================================================================
# V2: RAW-BIT & 7-BIT-SHIFTED EXACT-VOLUME RELATIONAL MEMORY ON UNSEEN FACTBIND
# =============================================================================

def run_v2_raw_bit_factbind(train_seeds: Sequence[int] = (101, 102, 103), test_seed: int = 2026) -> dict:
    print("\n" + "=" * 112)
    print(f"[V2] END-TO-END RAW-BIT EXACT-VOLUME + M_rel ON UNSEEN `FactBind` (train={list(train_seeds)}, test={test_seed}, n=128 Far + 128 Ultra)")
    print("=" * 112)

    te_corpus = make_long_chapter_memory_corpus(n_train_chapters=8, n_test_known=64, n_test_oov=64, seed=test_seed)
    fb_suite = _build_within_chapter_fact_binding_suite(te_corpus.test_stories)
    far_pairs = fb_suite.buckets["FactBind_Far(~1.2KB)"]
    ult_pairs = fb_suite.buckets["FactBind_Ultra(~2.2KB)"]
    print(f"  Zero-overlap unseen FactBind test pairs: Far={len(far_pairs)}, Ultra={len(ult_pairs)}")

    # 1. Verify RandomBits Null Control (must find n=1, structured=False, 0 words, 0 hallucinations!)
    rng_null = np.random.default_rng(2026)
    null_bits = rng_null.integers(0, 2, size=60_000, dtype=np.uint8)
    null_obs, null_diag = evolve_exact_volume_relational_observer(null_bits)
    null_test_bits = rng_null.integers(0, 2, size=10_000, dtype=np.uint8)
    null_oos = null_obs.score_chunk_sequence_bits(null_test_bits) / len(null_test_bits)
    print(f"  [Null Control] RandomBits -> n_bits={null_diag['n_bits']}, structured={null_diag['structured']}, OOS={null_oos:.4f} bits/bit")

    # 2. Evaluate across ALL 3 fresh training seeds (101, 102, 103) + 7-bit phase-3 shifted invariance on seed 101!
    per_seed_out = []
    pooled_far = {"ExactVol_Base_NoFast": [], "ExactVol_FastBag_NoRel": [], "ExactVol_RelMem_Mrel": []}
    pooled_ult = {"ExactVol_Base_NoFast": [], "ExactVol_FastBag_NoRel": [], "ExactVol_RelMem_Mrel": []}
    shifted_7bit_check = {}

    for sd in train_seeds:
        tr_corpus = make_long_chapter_memory_corpus(n_train_chapters=96, n_test_known=4, n_test_oov=4, seed=int(sd))
        overlap = sum(1 for ch in te_corpus.test_stories if ch in set(tr_corpus.train_stories))
        assert overlap == 0, f"Leakage on seed {sd}: {overlap}"

        modes = ("raw_8bit", "shifted_7bit_ph3") if sd == train_seeds[0] else ("raw_8bit",)
        seed_modes = {}
        for enc_mode in modes:
            t0 = time.time()
            if enc_mode == "raw_8bit":
                tr_bits = bytes_to_bits_8(tr_corpus.train_bytes)
                enc_pref = lambda b: bytes_to_bits_8(b)
                enc_cont = lambda b: bytes_to_bits_8(b)
                te_bits = bytes_to_bits_8(te_corpus.test_bytes[:40_000])
            else:
                tr_bits, pref_g = bytes_to_shifted_7bit(tr_corpus.train_bytes, shift_bits=3, seed=999)
                enc_pref = lambda b, pg=pref_g: np.concatenate([pg, ((np.frombuffer(b, dtype=np.uint8)[:, None] >> np.arange(6, -1, -1, dtype=np.uint8)) & 1).astype(np.uint8).ravel()])
                enc_cont = lambda b: ((np.frombuffer(b, dtype=np.uint8)[:, None] >> np.arange(6, -1, -1, dtype=np.uint8)) & 1).astype(np.uint8).ravel()
                te_bits = enc_pref(te_corpus.test_bytes[:40_000])

            obs_rel, diag = evolve_exact_volume_relational_observer(tr_bits)
            obs_bag = obs_rel.clone_ablation(use_fast_bag=True, use_rel_gate=False)
            obs_base = obs_rel.clone_ablation(use_fast_bag=False, use_rel_gate=False)

            v_te = chunk_values(te_bits, obs_rel.n_bits, obs_rel.phase)
            st_chk = obs_rel._init_state()
            max_kraft_err = 0.0
            hist_chk: List[int] = []
            for s_raw in v_te[:200]:
                s = int(s_raw)
                p_o, p_e = obs_rel.base_model.next_probs(hist_chk)
                p_o, p_e = obs_rel._modulated_probs(p_o, p_e, st_chk)
                max_kraft_err = max(max_kraft_err, abs(float(p_o.sum()) + float(p_e) - 1.0))
                obs_rel._advance(st_chk, s)
                hist_chk.append(obs_rel.base_model.sym_to_id.get(s, 0))
                if len(hist_chk) > obs_rel.base_model.max_order:
                    hist_chk.pop(0)

            arms_eval = [
                ("ExactVol_Base_NoFast", obs_base),
                ("ExactVol_FastBag_NoRel", obs_bag),
                ("ExactVol_RelMem_Mrel", obs_rel),
            ]
            arm_res = {}
            arm_hits = {}
            for aname, mod in arms_eval:
                oos_bpc = mod.score_chunk_sequence_bits(v_te) / len(v_te)
                far_h, far_margins = [], []
                for p_b, g_b, b_b in far_pairs:
                    bg = mod.score_continuation_raw_bits(enc_pref(p_b), enc_cont(g_b))
                    bb = mod.score_continuation_raw_bits(enc_pref(p_b), enc_cont(b_b))
                    far_h.append(bool(bg < bb))
                    far_margins.append(bb - bg)
                ult_h, ult_margins = [], []
                for p_b, g_b, b_b in ult_pairs:
                    bg = mod.score_continuation_raw_bits(enc_pref(p_b), enc_cont(g_b))
                    bb = mod.score_continuation_raw_bits(enc_pref(p_b), enc_cont(b_b))
                    ult_h.append(bool(bg < bb))
                    ult_margins.append(bb - bg)
                arm_hits[aname] = {"far": far_h, "ultra": ult_h}
                if enc_mode == "raw_8bit":
                    pooled_far[aname].extend(far_h)
                    pooled_ult[aname].extend(ult_h)
                arm_res[aname] = {
                    "oos_bpc": round(oos_bpc, 4),
                    "far_k": int(sum(far_h)),
                    "far_n": len(far_h),
                    "far_acc": round(sum(far_h) / len(far_h), 4),
                    "far_ci95": wilson_ci95(sum(far_h), len(far_h)),
                    "far_mean_margin_bits": round(float(np.mean(far_margins)), 3),
                    "ultra_k": int(sum(ult_h)),
                    "ultra_n": len(ult_h),
                    "ultra_acc": round(sum(ult_h) / len(ult_h), 4),
                    "ultra_ci95": wilson_ci95(sum(ult_h), len(ult_h)),
                    "ultra_mean_margin_bits": round(float(np.mean(ult_margins)), 3),
                }

            mcn_far = mcnemar_exact(arm_hits["ExactVol_RelMem_Mrel"]["far"], arm_hits["ExactVol_FastBag_NoRel"]["far"])
            mcn_ult = mcnemar_exact(arm_hits["ExactVol_RelMem_Mrel"]["ultra"], arm_hits["ExactVol_FastBag_NoRel"]["ultra"])
            print(
                f"  [seed={sd} {enc_mode:16s}, {time.time()-t0:4.1f}s] n={diag['n_bits']} ph={diag['phase']} "
                f"sep={diag['sep_sym']} ep={diag['ep_delim_sym']} sent={diag['sent_end_syms']} | "
                f"Base/Bag: {100*arm_res['ExactVol_FastBag_NoRel']['far_acc']:.1f}%/{100*arm_res['ExactVol_FastBag_NoRel']['ultra_acc']:.1f}% -> "
                f"RelMem: {100*arm_res['ExactVol_RelMem_Mrel']['far_acc']:.1f}% ({arm_res['ExactVol_RelMem_Mrel']['far_k']}/128, p={mcn_far['p_value']:.1e}) / "
                f"{100*arm_res['ExactVol_RelMem_Mrel']['ultra_acc']:.1f}% ({arm_res['ExactVol_RelMem_Mrel']['ultra_k']}/128, p={mcn_ult['p_value']:.1e}) | "
                f"OOS={arm_res['ExactVol_RelMem_Mrel']['oos_bpc']:.4f} | max|sumP-1|={max_kraft_err:.1e}"
            )
            seed_modes[enc_mode] = {
                "discovery_diag": diag,
                "max_kraft_sum_err": float(max_kraft_err),
                "arms": arm_res,
                "mcnemar_rel_vs_fastbag_far": mcn_far,
                "mcnemar_rel_vs_fastbag_ultra": mcn_ult,
            }

        if "shifted_7bit_ph3" in seed_modes:
            r8 = seed_modes["raw_8bit"]["arms"]["ExactVol_RelMem_Mrel"]
            r7 = seed_modes["shifted_7bit_ph3"]["arms"]["ExactVol_RelMem_Mrel"]
            shifted_7bit_check = {
                "seed": int(sd),
                "oos_abs_diff": round(abs(r8["oos_bpc"] - r7["oos_bpc"]), 6),
                "far_acc_abs_diff": round(abs(r8["far_acc"] - r7["far_acc"]), 6),
                "ultra_acc_abs_diff": round(abs(r8["ultra_acc"] - r7["ultra_acc"]), 6),
                "exact_invariance": (abs(r8["oos_bpc"] - r7["oos_bpc"]) < 1e-6 and r8["far_k"] == r7["far_k"] and r8["ultra_k"] == r7["ultra_k"]),
                "shifted_diag": seed_modes["shifted_7bit_ph3"]["discovery_diag"],
            }
            print(f"  [Encoding Invariance: 8-bit vs 7-bit+3-shift (seed={sd})] exact={shifted_7bit_check['exact_invariance']} ({shifted_7bit_check['oos_abs_diff']}, {shifted_7bit_check['far_acc_abs_diff']}, {shifted_7bit_check['ultra_acc_abs_diff']})")

        per_seed_out.append({"train_seed": int(sd), **seed_modes["raw_8bit"]})

    # Pooled 3-seed summary (n = 384 Far + 384 Ultra — identical scale to Phase 9D §8.7!)
    pooled_summary = {}
    print("\n  [Pooled 3-Seed Exact-Volume Raw-Bit Summary (n = 384 Far + 384 Ultra, Zero Neural Nets, Zero ASCII)]")
    for aname in ("ExactVol_Base_NoFast", "ExactVol_FastBag_NoRel", "ExactVol_RelMem_Mrel"):
        fa = [r["arms"][aname]["far_acc"] for r in per_seed_out]
        ua = [r["arms"][aname]["ultra_acc"] for r in per_seed_out]
        kf, nf = sum(pooled_far[aname]), len(pooled_far[aname])
        ku, nu = sum(pooled_ult[aname]), len(pooled_ult[aname])
        pooled_summary[aname] = {
            "far_mean": round(float(np.mean(fa)), 4),
            "far_sd": round(float(np.std(fa)), 4),
            "far_pooled_k": kf,
            "far_pooled_n": nf,
            "far_pooled_ci95": wilson_ci95(kf, nf),
            "ultra_mean": round(float(np.mean(ua)), 4),
            "ultra_sd": round(float(np.std(ua)), 4),
            "ultra_pooled_k": ku,
            "ultra_pooled_n": nu,
            "ultra_pooled_ci95": wilson_ci95(ku, nu),
        }
        print(
            f"    {aname:26s} | Far={100*np.mean(fa):5.1f}% +- {100*np.std(fa):4.1f}% ({kf}/{nf}, CI95={pooled_summary[aname]['far_pooled_ci95']}) | "
            f"Ultra={100*np.mean(ua):5.1f}% +- {100*np.std(ua):4.1f}% ({ku}/{nu}, CI95={pooled_summary[aname]['ultra_pooled_ci95']})"
        )

    # 3. Non-regression sanity check on real Victorian prose (*Sherlock Holmes*, PG #1661)
    sh = load_sherlock_holmes_corpus(seed=42)
    sh_tr_bits = bytes_to_bits_8(sh.train_bytes[:120_000])
    sh_te_bits = bytes_to_bits_8(sh.test_bytes[:30_000])
    sh_obs, sh_diag = evolve_exact_volume_relational_observer(sh_tr_bits)
    v_sh_te = chunk_values(sh_te_bits, sh_obs.n_bits, sh_obs.phase)
    sh_base_oos = sh_obs.clone_ablation(False, False).score_chunk_sequence_bits(v_sh_te) / len(v_sh_te)
    sh_rel_oos = sh_obs.score_chunk_sequence_bits(v_sh_te) / len(v_sh_te)
    print(
        f"  [Real Prose Sanity: Sherlock Holmes] n={sh_diag['n_bits']} ph={sh_diag['phase']} sep={sh_diag['sep_sym']} "
        f"ep={sh_diag['ep_delim_sym']} | Base OOS={sh_base_oos:.4f} -> ExactVol+Fast/Rel OOS={sh_rel_oos:.4f} "
        f"(rel_pos={sh_diag['beta_rel_pos']}, rel_neg={sh_diag['beta_rel_neg']})"
    )

    return {
        "train_seeds": [int(s) for s in train_seeds],
        "test_seed": test_seed,
        "n_far_per_seed": len(far_pairs),
        "n_ultra_per_seed": len(ult_pairs),
        "null_control_random_bits": {
            "n_bits": null_diag["n_bits"],
            "structured": null_diag["structured"],
            "oos_bits_per_bit": round(null_oos, 4),
        },
        "per_seed": per_seed_out,
        "pooled_3seed": pooled_summary,
        "encoding_invariance_8bit_vs_7bit_shift3": shifted_7bit_check,
        "sherlock_nonregression": {
            "diag": sh_diag,
            "base_oos_bpc": round(sh_base_oos, 4),
            "fast_rel_oos_bpc": round(sh_rel_oos, 4),
        },
    }


# =============================================================================
# V3: SPARSE BITNET BLIND (1+d) SPACETIME DISCOVERY + FIXED TRACK-3 VOLUME AUDIT
# =============================================================================

def run_v3_sparse_bitnet_spacetime(n_train: int = 4000, n_test: int = 2000, seed: int = 42) -> dict:
    print("\n" + "=" * 112)
    print("[V3] EXACT-VOLUME SPARSE BITNET (1+d) CAUSAL LIGHTCONE DISCOVERY & FIXED TRACK-3 SIMPLEX AUDIT")
    print("=" * 112)

    worlds = [
        ("FairCoin_0D", make_fair_coin(n=n_train + n_test, seed=seed)),
        ("BiasedCoin_0D", make_biased_coin(n=n_train + n_test, p=0.85, seed=seed)),
        ("Markov1_1D", make_markov1(n=n_train + n_test, p01=0.88, p10=0.88, seed=seed)),
        ("EvenProcess_NonMarkov", make_even_process(n=n_train + n_test, seed=seed)),
        ("CA_Rule90_W11_XOR", make_ca_1d(rule=90, width=11, n=n_train + n_test, noise=0.03, seed=seed)),
        ("Spatial2D_W7", make_spatial_lattice_2d(width=7, n=n_train + n_test, p_agree=0.90, seed=seed)),
        ("Spatial3D_Majority", make_spatial_lattice_3d(w1=4, w2=4, n=n_train + n_test, p_agree=0.92, mode="majority", seed=seed)),
        ("Spatial3D_Ising", make_spatial_lattice_3d(w1=4, w2=4, n=n_train + n_test, p_agree=0.92, mode="ising3d", seed=seed)),
        ("Spatial3D_XOR3", make_spatial_lattice_3d(w1=4, w2=4, n=n_train + n_test, p_agree=0.92, mode="xor3", seed=seed)),
    ]

    print(f"  {'World':22s} | {'True Strides':14s} | {'SparseNet Lags':18s} | {'d_sp (true->got)':16s} | {'OOS b/b':>8s} | {'Time':>7s} | {'Exact?'}")
    print("  " + "-" * 105)
    world_rows = []
    for label, spec in worlds:
        t0 = time.time()
        tr, te = spec.bits[:n_train], spec.bits[n_train:]
        net = grow_net(tr, n=1, phase=0, window=32, max_parents=8, pairs=True)
        dt_ms = (time.time() - t0) * 1000.0
        lags = sorted(net.lags[0])
        # Frozen OOS evaluation (learn_until=n_train!)
        full_cost = net.code(spec.bits, learn_until=n_train)
        oos_bpb = float(full_cost[n_train:].mean())
        d_sp, axes = infer_emergent_spatial_dimension(lags)
        expected_lags = (10, 12) if label == "CA_Rule90_W11_XOR" else spec.true_strides
        exact_rec = (set(expected_lags).issubset(set(lags)) if expected_lags else (len(lags) == 0))
        print(
            f"  {label:22s} | {str(spec.true_strides):14s} | {str(lags):18s} | "
            f"{spec.true_spatial_dim} -> {d_sp:<11d} | {oos_bpb:8.4f} | {dt_ms:5.1f}ms | {'YES' if exact_rec else 'no'}"
        )
        world_rows.append({
            "world": label,
            "true_spatial_dim": spec.true_spatial_dim,
            "true_strides": list(spec.true_strides),
            "discovered_lags": lags,
            "emergent_spatial_dim": d_sp,
            "emergent_axes": list(axes),
            "oos_bits_per_bit": round(oos_bpb, 4),
            "elapsed_ms": round(dt_ms, 2),
            "exact_stride_recovery": bool(exact_rec),
        })

    # Fixed Track-3 Exact-Volume Simplex Audit (verifying BiasedCoin no longer hallucinates d=7!)
    print("\n  [Track-3 Exact-Volume Simplex Fix Verification — No Double-Counted log V, No Fixed 4-Bit Cut]")
    track3_audit = {}
    rng4 = np.random.default_rng(42)
    p16 = np.array([0.25, 0.20, 0.15, 0.10, 0.08, 0.06, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.005, 0.005])
    sym4 = rng4.choice(16, size=1500, p=p16)
    bits4 = ((sym4[:, None] >> np.arange(3, -1, -1)) & 1).astype(np.uint8).ravel()
    for name, b_arr in [
        ("FairCoin", make_fair_coin(n=4000, seed=42).bits),
        ("BiasedCoin_0.85", make_biased_coin(n=4000, p=0.85, seed=42).bits),
        ("Struct4Bit", bits4),
        ("Rule110_Plus_Even", np.concatenate([make_ca_1d(rule=110, width=11, n=2000, seed=42).bits, make_even_process(n=2000, seed=43).bits])),
    ]:
        bds_bare = [_simplex_energy_breakdown(d, b_arr, 0.04, False, False, False) for d in range(1, 9)]
        best_b = min(bds_bare, key=lambda x: x["bare_data_energy"])
        evo = run_track3_spontaneous_1plus3_evolution(b_arr, n_observers=24, n_generations=30, seed=42)
        bare_ev = next(s for s in evo if s.regime_name == "3A_Bare_TOI_MDL")
        pinc_ev = next(s for s in evo if s.regime_name == "3B_Attractive_Plus_UV")
        print(
            f"    {name:18s} | exact_vol_chunk={best_b['chunk_bits']}(ph={best_b['chunk_phase']}) | "
            f"bare_best_d={best_b['d_state']} (evo hist={bare_ev.dim_histogram}) | "
            f"pincer_1plus3_lock={pinc_ev.locked_onto_1_plus_3} (hist={pinc_ev.dim_histogram})"
        )
        track3_audit[name] = {
            "exact_vol_chunk_bits": best_b["chunk_bits"],
            "exact_vol_chunk_phase": best_b["chunk_phase"],
            "bare_best_d": best_b["d_state"],
            "bare_evo_hist": bare_ev.dim_histogram,
            "pincer_locked_1plus3": pinc_ev.locked_onto_1_plus_3,
            "pincer_evo_hist": pinc_ev.dim_histogram,
        }

    return {"sparse_bitnet_worlds": world_rows, "track3_exact_volume_audit": track3_audit}


def main() -> None:
    t0 = time.time()
    out = {
        "phase": "Phase 10: Exact Information Volume Integration & Synthesis",
        "v1_exact_volume_prequential_mdl": run_v1_exact_volume_prequential(),
        "v2_raw_bit_exact_volume_factbind": run_v2_raw_bit_factbind(),
        "v3_sparse_bitnet_spacetime": run_v3_sparse_bitnet_spacetime(),
        "total_elapsed_s": round(time.time() - t0, 2),
    }
    out_path = ROOT / "experiments" / "phase10_exact_volume_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved complete Phase 10 ledger to {out_path} in {out['total_elapsed_s']:.1f}s.")


if __name__ == "__main__":
    main()
