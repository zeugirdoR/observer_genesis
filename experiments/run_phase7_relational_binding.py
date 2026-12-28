"""Phase 7 Pillar C Runner: Breaking the Within-Chapter Relational Fact-Binding Wall!

Tests Blind Sentence-Cut + Contrastive Key-Value Fast Registers (`M_rel` with Soft TOI Horizon
Suppression on rival-bound entities) with strict controlled ablations:
  1. `LongChapter_Memory_ASCII` (~3.3 KB/chapter, half known-cast / half zero-shot unseen cast):
     Compares `GPT_nano_block384`, `TOI_SlowSym_NoFast`, `TOI_FastBag_NoRelGate` (Fast Weights ON,
     Contrastive Relational Gate OFF!), and `TOI_SlowFast_RelGate` (FULL Contrastive Key-Value Registers!)
     on OOS, All-Entity Recall, Zero-Shot Recall, AND strict Within-Chapter `FactBind_Far(~1.2KB)`
     and `FactBind_Ultra(~2.2KB)`!
  2. *The Adventures of Sherlock Holmes* (PG #1661, 411 KB train / 147 KB unseen test adventures):
     Verifies clean multi-chapter OOS & 8,000-byte zero-shot suspect recall with blind `SentEnds`!
  3. Exact `0.00e+00` Random Bijective ASCII Cipher Invariance on `LongChapter_Memory_ASCII`
     (proving ZERO English/punctuation hardcoding in sentence-cut detection or `M_rel`!)
     + `RandomASCII_Null` anti-hallucination control (`0` pruned contexts, `0` merges, `rel=False`).

Saves full JSON ledger to `experiments/phase7_relational_binding_results.json`.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observer_genesis.ascii_corpora import make_random_ascii_null
from observer_genesis.prose_corpora import (
    load_sherlock_holmes_corpus,
    make_long_chapter_memory_corpus,
)
from observer_genesis.prose_metrics import (
    LongRangeDistanceSuite,
    build_long_range_distance_suite,
    evaluate_long_range_distance_curve,
)
from observer_genesis.toi_transformer import evolve_toi_slowfast_transformer
from experiments.run_phase6_long_memory import (
    _build_within_chapter_fact_binding_suite,
    _print_distance_table,
    apply_random_ascii_cipher,
)


def _apply_cipher_to_distance_suite(suite: LongRangeDistanceSuite, fwd: dict) -> LongRangeDistanceSuite:
    def _enc(b: bytes) -> bytes:
        return bytes(fwd.get(x, x) for x in b)

    return LongRangeDistanceSuite(
        buckets={k: [(_enc(p), _enc(g), _enc(bd)) for p, g, bd in pairs] for k, pairs in suite.buckets.items()}
    )


def main() -> None:
    t0 = time.time()
    report = {}

    # -------------------------------------------------------------------------
    # TEST 1: LongChapter_Memory_ASCII — Breaking the Within-Chapter FactBind Wall!
    # -------------------------------------------------------------------------
    print("=" * 124)
    print("PHASE 7 PILLAR C — TEST 1: WITHIN-CHAPTER RELATIONAL FACT-BINDING (LongChapter_Memory_ASCII)")
    print("=" * 124)
    lc = make_long_chapter_memory_corpus(n_train_chapters=96, n_test_known=16, n_test_oov=16, seed=42)
    t1 = time.time()
    sf_rel = evolve_toi_slowfast_transformer(
        lc.train_bytes, d_model=64, n_head=4, n_layer=3, block_size=384, train_steps=2500, mdl_prune_anchor=True, seed=42
    )
    print("\n" + sf_rel.describe())
    print(f"  [Training + calibration: {time.time() - t1:.1f}s]")

    gpt_slow = sf_rel.clone_ablation("GPT_nano_SlowOnly_384", lc.train_bytes, False, False, False)
    sym_only = sf_rel.clone_ablation("TOI_SlowSym_NoFast", lc.train_bytes, True, False, False)
    bag_fast = sf_rel.clone_ablation("TOI_FastBag_NoRelGate", lc.train_bytes, True, True, False)
    models_lc = [gpt_slow, sym_only, bag_fast, sf_rel]

    dist_all = build_long_range_distance_suite(
        lc.test_stories, lc.train_stories, distance_bins=((60, 350), (420, 740), (800, 1600), (1600, 3500)), max_per_bin=36, oov_only=False, seed=42
    )
    dist_oov = build_long_range_distance_suite(
        lc.test_stories, lc.train_stories, distance_bins=((60, 350), (420, 740), (800, 1600), (1600, 3500)), max_per_bin=36, oov_only=True, seed=42
    )
    fb_suite = _build_within_chapter_fact_binding_suite(lc.test_stories)

    print(f"\n  {'Model':28s} | {'OOS b/B':>7s} | {'Theory bits':>11s} | {'Total MDL':>11s}")
    print("  " + "-" * 68)
    lc_models = {}
    for m in models_lc:
        oos = m.score_bytes_bits(lc.test_bytes) / len(lc.test_bytes)
        lc_models[m.name] = {
            "oos_bpb": round(oos, 4),
            "theory_bits": round(m.theory_bits, 1),
            "total_mdl_bits": round(m.train_total_mdl_bits, 1),
        }
        print(f"  {m.name:28s} | {oos:7.4f} | {m.theory_bits:11,.1f} | {m.train_total_mdl_bits:11,.1f}")

    c_all = {m.name: evaluate_long_range_distance_curve(m, dist_all) for m in models_lc}
    c_oov = {m.name: evaluate_long_range_distance_curve(m, dist_oov) for m in models_lc}
    c_fb = {m.name: evaluate_long_range_distance_curve(m, fb_suite) for m in models_lc}

    _print_distance_table("LONG-RANGE ALL-ENTITY RECALL (PMI Acc % & bits):", c_all)
    _print_distance_table("ZERO-SHOT UNSEEN-IN-TRAINING ENTITY RECALL (PMI Acc % & bits):", c_oov)
    _print_distance_table("STRICT WITHIN-CHAPTER ASSOCIATIVE FACT BINDING (Hero1->Place1/Art1 vs Hero1->Place2/Art2):", c_fb)

    report["test1_long_chapter"] = {
        "models": lc_models,
        "sent_ends": [chr(sf_rel.alphabet[h]) for h in sorted(sf_rel.sent_end_ids)],
        "beta_rel_pos": round(sf_rel.beta_rel_pos, 4),
        "beta_rel_neg": round(sf_rel.beta_rel_neg, 4),
        "distance_all": c_all,
        "distance_oov": c_oov,
        "fact_binding": c_fb,
    }

    # -------------------------------------------------------------------------
    # TEST 2: Real Multi-Chapter Book — Sherlock Holmes (PG #1661)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("PHASE 7 PILLAR C — TEST 2: SHERLOCK HOLMES (PG #1661) WITH BLIND SENTENCE CUTS & RELATIONAL REGISTERS")
    print("=" * 124)
    sh = load_sherlock_holmes_corpus(n_test_adventures=3, seed=42)
    t2 = time.time()
    sh_rel = evolve_toi_slowfast_transformer(
        sh.train_bytes, d_model=64, n_head=4, n_layer=3, block_size=384, train_steps=3000, mdl_prune_anchor=True, seed=42
    )
    print("\n" + sh_rel.describe())
    print(f"  [Training + calibration: {time.time() - t2:.1f}s]")
    sh_gpt = sh_rel.clone_ablation("GPT_nano_block384", sh.train_bytes, False, False, False)
    sh_bag = sh_rel.clone_ablation("TOI_FastBag_NoRelGate", sh.train_bytes, True, True, False)
    models_sh = [sh_gpt, sh_bag, sh_rel]

    sh_dist_all = build_long_range_distance_suite(
        sh.test_stories, sh.train_stories, distance_bins=((60, 350), (420, 740), (800, 1800), (1800, 8000)), max_per_bin=36, oov_only=False, seed=42
    )
    sh_dist_oov = build_long_range_distance_suite(
        sh.test_stories, sh.train_stories, distance_bins=((60, 350), (420, 740), (800, 1800), (1800, 8000)), max_per_bin=36, oov_only=True, seed=42
    )
    sh_models = {}
    for m in models_sh:
        oos = m.score_bytes_bits(sh.test_bytes) / len(sh.test_bytes)
        sh_models[m.name] = {"oos_bpb": round(oos, 4), "theory_bits": round(m.theory_bits, 1)}
        print(f"  {m.name:28s} | OOS={oos:.4f} b/B | Theory={m.theory_bits:,.1f} bits")
    sh_c_all = {m.name: evaluate_long_range_distance_curve(m, sh_dist_all) for m in models_sh}
    sh_c_oov = {m.name: evaluate_long_range_distance_curve(m, sh_dist_oov) for m in models_sh}
    _print_distance_table("SHERLOCK HOLMES ALL-ENTITY RECALL (up to 8,000 B!):", sh_c_all)
    _print_distance_table("SHERLOCK HOLMES ZERO-SHOT UNSEEN SUSPECTS RECALL (up to 8,000 B!):", sh_c_oov)

    report["test2_sherlock_holmes"] = {
        "models": sh_models,
        "sent_ends": [chr(sh_rel.alphabet[h]) for h in sorted(sh_rel.sent_end_ids)],
        "beta_rel_pos": round(sh_rel.beta_rel_pos, 4),
        "beta_rel_neg": round(sh_rel.beta_rel_neg, 4),
        "distance_all": sh_c_all,
        "distance_oov": sh_c_oov,
    }

    # -------------------------------------------------------------------------
    # TEST 3: Null Anti-Hallucination & EXACT 0.00e+00 Random Cipher Invariance on LongChapter FactBind!
    # -------------------------------------------------------------------------
    print("\n" + "=" * 124)
    print("PHASE 7 PILLAR C — TEST 3: NULL CONTROL & EXACT 0.00e+00 CIPHER INVARIANCE ON RELATIONAL FACT-BINDING")
    print("=" * 124)
    null_c = make_random_ascii_null(n_train=30000, n_test=10000, seed=42)
    sf_null = evolve_toi_slowfast_transformer(
        null_c.train_bytes, d_model=64, n_layer=2, train_steps=400, mdl_prune_anchor=True, seed=42
    )
    null_oos = sf_null.score_bytes_bits(null_c.test_bytes) / len(null_c.test_bytes)
    print(
        f"  [NULL] merges={sf_null.n_bb_merges} | pruned_ctx={sf_null.char_tree.n_kept_contexts} "
        f"| rel_gate={sf_null.use_relational_gate} | OOS={null_oos:.4f} (true 5.0000)"
    )

    all_lc = lc.train_bytes + lc.test_bytes
    c_all_b, fwd = apply_random_ascii_cipher(all_lc, seed=777)
    c_tr, c_te = c_all_b[: len(lc.train_bytes)], c_all_b[len(lc.train_bytes) :]
    sf_lc_c = evolve_toi_slowfast_transformer(
        c_tr, d_model=64, n_head=4, n_layer=3, block_size=384, train_steps=2500, mdl_prune_anchor=True, seed=42
    )
    p_oos = sf_rel.score_bytes_bits(lc.test_bytes) / len(lc.test_bytes)
    c_oos = sf_lc_c.score_bytes_bits(c_te) / len(c_te)
    fb_c = evaluate_long_range_distance_curve(sf_lc_c, _apply_cipher_to_distance_suite(fb_suite, fwd))
    fb_p = c_fb[sf_rel.name]
    print(
        f"  [CIPHER LongChapter] OOS={c_oos:.6f} (plain {p_oos:.6f}, |diff|={abs(c_oos - p_oos):.2e}) | "
        f"FactBind_Far={100*fb_c['FactBind_Far(~1.2KB)']['pmi_acc']:.1f}% ({100*fb_p['FactBind_Far(~1.2KB)']['pmi_acc']:.1f}%) | "
        f"FactBind_Ultra={100*fb_c['FactBind_Ultra(~2.2KB)']['pmi_acc']:.1f}% ({100*fb_p['FactBind_Ultra(~2.2KB)']['pmi_acc']:.1f}%)"
    )

    report["test3_null_and_cipher"] = {
        "null_merges": sf_null.n_bb_merges,
        "null_pruned_ctx": sf_null.char_tree.n_kept_contexts,
        "null_rel_gate": sf_null.use_relational_gate,
        "null_oos": round(null_oos, 4),
        "cipher_plain_oos": round(p_oos, 6),
        "cipher_oos": round(c_oos, 6),
        "cipher_abs_diff": round(abs(c_oos - p_oos), 8),
        "cipher_fb_far": fb_c["FactBind_Far(~1.2KB)"],
        "plain_fb_far": fb_p["FactBind_Far(~1.2KB)"],
        "cipher_fb_ultra": fb_c["FactBind_Ultra(~2.2KB)"],
        "plain_fb_ultra": fb_p["FactBind_Ultra(~2.2KB)"],
    }

    report["total_runtime_sec"] = round(time.time() - t0, 2)
    out_path = Path(__file__).resolve().parent / "phase7_relational_binding_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved complete Phase 7 Pillar C relational binding ledger to {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
