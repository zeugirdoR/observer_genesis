"""Phase 2 End-to-End Experiment: Evolving Generative Language & World Models From Raw ASCII.

Runs the EXACT SAME domain-agnostic `evolve_language_observer` engine (zero English/math
hints!) across:
  1. Corpus 1: `MicroWorld_ASCII` (Grounded Micro-English physical world stories + QA)
  2. Corpus 2: `MathIdentities_ASCII` (Balanced-paren polymorphic algebraic identities)
  3. Corpus 3: `RandomASCII_Null` (Anti-hallucination uniform random ASCII control)
  4. Cipher-Invariance Proof: Random bijective ASCII cipher on BOTH Corpus 1 and Corpus 2
     (proves 0% leaked English/math knowledge!).
  5. Raw-Bit Byte-Framing Bridge: Feeds raw unpacked 0/1 bits of ASCII text into Phase 1's
     `run_observer_genesis` to verify blind discovery of 8-bit byte periodicity (lag 8!).

Benchmarks head-to-head against:
  - Byte Unigram (M_0 vacuum)
  - gzip -9 (LZ77)
  - Smoothed Byte 5-gram LM
  - Genuine PyTorch 2-Layer Causal Transformer (`GPT-nano`)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observer_genesis.ascii_corpora import (
    grade_math_samples,
    grade_micro_world_samples,
    make_math_identities_corpus,
    make_micro_english_corpus,
    make_random_ascii_null,
)
from observer_genesis.language_observer import evolve_language_observer
from observer_genesis.meta_simmy import EvolutionConfig, run_observer_genesis
from observer_genesis.neural_baselines import (
    run_gpt_nano_baseline,
    run_gzip_baseline,
    run_ngram_baseline,
    run_unigram_baseline,
)


def apply_random_ascii_cipher(data: bytes, seed: int = 999) -> tuple[bytes, dict[int, int], dict[int, int]]:
    """Random bijective substitution cipher on observed byte values (keeps printable ASCII for safe decoding)."""
    rng = np.random.default_rng(seed)
    uniq = sorted(set(data))
    perm = list(rng.permutation(uniq))
    fwd = {int(a): int(b) for a, b in zip(uniq, perm)}
    inv = {int(b): int(a) for a, b in zip(uniq, perm)}
    enc = bytes(fwd[b] for b in data)
    return enc, fwd, inv


def main() -> None:
    t0 = time.time()
    n_samples = 120
    report = {}

    # =========================================================================
    # 0. RAW-BIT BYTE-FRAMING BRIDGE (Phase 1 Bit-Observer on unpacked ASCII!)
    # =========================================================================
    print("=" * 108)
    print("PART 0: RAW-BIT TO BYTE-FRAMING BRIDGE (Phase 1 Bit-Observer on Raw 0/1 Bits of MicroWorld ASCII)")
    print("=" * 108)
    micro = make_micro_english_corpus(n_train_stories=320, n_test_stories=100, seed=42)
    raw_bits_tr = np.unpackbits(np.frombuffer(micro.train_bytes[:600], dtype=np.uint8))
    raw_bits_te = np.unpackbits(np.frombuffer(micro.test_bytes[:400], dtype=np.uint8))
    cfg_bit = EvolutionConfig.preset(
        "full_mutual_meta_simmy",
        n_islands=4,
        n_replicas=4,
        n_epochs=10,
        sweeps_per_epoch=16,
        max_lag=16,
        eval_start=24,
        seed=42,
    )
    res_bit = run_observer_genesis(raw_bits_tr, raw_bits_te, cfg_bit)
    active_bit_taps = res_bit.best_observer.dag.active_taps()
    print(f"  Raw ASCII bits (len={len(raw_bits_tr)} train): vacuum OOS={res_bit.vacuum_oos_bits_per_bit:.4f} -> evolved OOS={res_bit.oos_bits_per_bit:.4f}")
    print(f"  Discovered bit-level taps: {active_bit_taps} (lag 8 = byte framing! {'FOUND!' if 8 in active_bit_taps else 'not found'})")
    print(f"  Best bit DAG: {res_bit.best_observer.dag.describe()}")
    report["part0_raw_bit_byte_framing"] = {
        "vacuum_oos_bpb": round(res_bit.vacuum_oos_bits_per_bit, 4),
        "evolved_oos_bpb": round(res_bit.oos_bits_per_bit, 4),
        "discovered_taps": list(active_bit_taps),
        "discovered_byte_stride_8": (8 in active_bit_taps),
        "dag": res_bit.best_observer.dag.describe(),
    }

    # =========================================================================
    # 1. CORPUS 1: GROUNDED MICRO-ENGLISH WORLD (Raw ASCII)
    # =========================================================================
    print("\n" + "=" * 108)
    print(f"PART 1: {micro.name}  (train={len(micro.train_bytes):,} bytes, test={len(micro.test_bytes):,} bytes)")
    print("=" * 108)

    t1 = time.time()
    toi_micro = evolve_language_observer(micro.train_bytes, micro.test_bytes, seed=42)
    toi_micro_time = time.time() - t1
    toi_micro_samples = toi_micro.sample_records(n_records=n_samples, seed=101)
    toi_micro_oracle = grade_micro_world_samples(toi_micro_samples, micro.train_records)

    print(toi_micro.format_human_readable())
    print(f"\n  [Evolved in {toi_micro_time:.2f}s] Sample Micro-English outputs generated purely from evolved theory:")
    for si in range(2):
        print(f"  --- Sample {si+1} ---")
        for ln in toi_micro_samples[si].strip().splitlines():
            print(f"    {ln}")

    # Run un-handicapped baselines on identical train/test bytes!
    uni_m = run_unigram_baseline(micro.train_bytes, micro.test_bytes)
    gz_m = run_gzip_baseline(micro.train_bytes, micro.test_bytes)
    ng_m = run_ngram_baseline(micro.train_bytes, micro.test_bytes, order=5, record_delimiter="\n\n", n_samples=n_samples, seed=42)
    ng_m_oracle = grade_micro_world_samples(ng_m.samples, micro.train_records)

    t_gpt = time.time()
    gpt_m = run_gpt_nano_baseline(micro.train_bytes, micro.test_bytes, record_delimiter="\n\n", n_samples=n_samples, train_steps=2000, seed=42)
    gpt_m_time = time.time() - t_gpt
    gpt_m_oracle = grade_micro_world_samples(gpt_m.samples, micro.train_records)

    print(f"\n  HEAD-TO-HEAD BENCHMARK — {micro.name} (GPT-nano trained in {gpt_m_time:.1f}s):")
    print(f"  {'Model':26s} | {'OOS b/B':>7s} | {'Theory bits':>11s} | {'Total MDL':>10s} | {'Gram%':>6s} | {'ActOK%':>6s} | {'QA%':>6s} | {'0-Halluc%':>9s} | {'Novel%':>6s}")
    print("  " + "-" * 105)
    print(f"  {uni_m.name:26s} | {uni_m.oos_bits_per_byte:7.4f} | {uni_m.model_bits:11.1f} | {uni_m.total_two_part_mdl_bits:10.1f} | {'—':>6s} | {'—':>6s} | {'—':>6s} | {'—':>9s} | {'—':>6s}")
    print(f"  {gz_m.name:26s} | {gz_m.oos_bits_per_byte:7.4f} | {'—':>11s} | {gz_m.total_two_part_mdl_bits:10.1f} | {'—':>6s} | {'—':>6s} | {'—':>6s} | {'—':>9s} | {'—':>6s}")
    print(
        f"  {ng_m.name:26s} | {ng_m.oos_bits_per_byte:7.4f} | {ng_m.model_bits:11.1f} | {ng_m.total_two_part_mdl_bits:10.1f} "
        f"| {100*ng_m_oracle.grammatical_rate:5.1f}% | {100*ng_m_oracle.action_consistent_rate:5.1f}% | {100*ng_m_oracle.qa_correct_rate:5.1f}% "
        f"| {100*ng_m_oracle.physically_consistent_rate:8.1f}% | {100*ng_m_oracle.novelty_rate:5.1f}%"
    )
    print(
        f"  {gpt_m.name:26s} | {gpt_m.oos_bits_per_byte:7.4f} | {gpt_m.model_bits:11.1f} | {gpt_m.total_two_part_mdl_bits:10.1f} "
        f"| {100*gpt_m_oracle.grammatical_rate:5.1f}% | {100*gpt_m_oracle.action_consistent_rate:5.1f}% | {100*gpt_m_oracle.qa_correct_rate:5.1f}% "
        f"| {100*gpt_m_oracle.physically_consistent_rate:8.1f}% | {100*gpt_m_oracle.novelty_rate:5.1f}%"
    )
    print(
        f"  {'TOI_MetaSimmy_Observer':26s} | {toi_micro.test_oos_bits_per_byte:7.4f} | {toi_micro.theory_bits:11.1f} | {toi_micro.train_total_mdl_bits:10.1f} "
        f"| {100*toi_micro_oracle.grammatical_rate:5.1f}% | {100*toi_micro_oracle.action_consistent_rate:5.1f}% | {100*toi_micro_oracle.qa_correct_rate:5.1f}% "
        f"| {100*toi_micro_oracle.physically_consistent_rate:8.1f}% | {100*toi_micro_oracle.novelty_rate:5.1f}%"
    )

    report["part1_micro_world"] = {
        "train_bytes": len(micro.train_bytes),
        "test_bytes": len(micro.test_bytes),
        "unigram": {"oos_bpb": round(uni_m.oos_bits_per_byte, 4), "total_mdl": round(uni_m.total_two_part_mdl_bits, 1)},
        "gzip": {"oos_bpb": round(gz_m.oos_bits_per_byte, 4), "total_mdl": round(gz_m.total_two_part_mdl_bits, 1)},
        "ngram5": {
            "oos_bpb": round(ng_m.oos_bits_per_byte, 4),
            "theory_bits": round(ng_m.model_bits, 1),
            "total_mdl": round(ng_m.total_two_part_mdl_bits, 1),
            "oracle": asdict(ng_m_oracle),
        },
        "gpt_nano": {
            "name": gpt_m.name,
            "num_params": gpt_m.num_parameters,
            "oos_bpb": round(gpt_m.oos_bits_per_byte, 4),
            "theory_bits_4bit": round(gpt_m.model_bits, 1),
            "total_mdl": round(gpt_m.total_two_part_mdl_bits, 1),
            "oracle": asdict(gpt_m_oracle),
        },
        "toi_observer": {
            "oos_bpb": round(toi_micro.test_oos_bits_per_byte, 4),
            "theory_bits": round(toi_micro.theory_bits, 1),
            "total_mdl": round(toi_micro.train_total_mdl_bits, 1),
            "n_vocab_merges": len(toi_micro.vocab.merges),
            "n_variable_classes": len(toi_micro.clustering.variable_classes),
            "n_templates": len(toi_micro.templates),
            "has_relational_registers": toi_micro.register_system is not None,
            "oracle": asdict(toi_micro_oracle),
            "sample_stories": toi_micro_samples[:3],
            "theory_summary": toi_micro.format_human_readable(),
        },
    }

    # =========================================================================
    # 2. CORPUS 2: VALID POLYMORPHIC ALGEBRAIC IDENTITIES (Raw ASCII)
    # =========================================================================
    math_c = make_math_identities_corpus(n_train=1200, n_test=350, seed=42)
    print("\n" + "=" * 108)
    print(f"PART 2: {math_c.name}  (train={len(math_c.train_bytes):,} bytes, test={len(math_c.test_bytes):,} bytes)")
    print("=" * 108)

    t2 = time.time()
    toi_math = evolve_language_observer(math_c.train_bytes, math_c.test_bytes, seed=42)
    toi_math_time = time.time() - t2
    toi_math_samples = toi_math.sample_records(n_records=n_samples, seed=202)
    toi_math_oracle = grade_math_samples(toi_math_samples, math_c.train_records)

    print(toi_math.format_human_readable())
    print(f"\n  [Evolved in {toi_math_time:.2f}s] Sample generated identities:")
    for si in range(5):
        print(f"    {toi_math_samples[si].strip()}")

    uni_a = run_unigram_baseline(math_c.train_bytes, math_c.test_bytes)
    gz_a = run_gzip_baseline(math_c.train_bytes, math_c.test_bytes)
    ng_a = run_ngram_baseline(math_c.train_bytes, math_c.test_bytes, order=5, record_delimiter="\n", n_samples=n_samples, seed=42)
    ng_a_oracle = grade_math_samples(ng_a.samples, math_c.train_records)

    t_gpt2 = time.time()
    gpt_a = run_gpt_nano_baseline(math_c.train_bytes, math_c.test_bytes, record_delimiter="\n", n_samples=n_samples, train_steps=2000, seed=42)
    gpt_a_time = time.time() - t_gpt2
    gpt_a_oracle = grade_math_samples(gpt_a.samples, math_c.train_records)

    print(f"\n  HEAD-TO-HEAD BENCHMARK — {math_c.name} (GPT-nano trained in {gpt_a_time:.1f}s):")
    print(f"  {'Model':26s} | {'OOS b/B':>7s} | {'Theory bits':>11s} | {'Total MDL':>10s} | {'Balanced%':>9s} | {'SymPyTrue%':>10s} | {'Novel%':>6s}")
    print("  " + "-" * 94)
    print(f"  {uni_a.name:26s} | {uni_a.oos_bits_per_byte:7.4f} | {uni_a.model_bits:11.1f} | {uni_a.total_two_part_mdl_bits:10.1f} | {'—':>9s} | {'—':>10s} | {'—':>6s}")
    print(f"  {gz_a.name:26s} | {gz_a.oos_bits_per_byte:7.4f} | {'—':>11s} | {gz_a.total_two_part_mdl_bits:10.1f} | {'—':>9s} | {'—':>10s} | {'—':>6s}")
    print(
        f"  {ng_a.name:26s} | {ng_a.oos_bits_per_byte:7.4f} | {ng_a.model_bits:11.1f} | {ng_a.total_two_part_mdl_bits:10.1f} "
        f"| {100*ng_a_oracle.balanced_syntax_rate:8.1f}% | {100*ng_a_oracle.exact_truth_rate:9.1f}% | {100*ng_a_oracle.novelty_rate:5.1f}%"
    )
    print(
        f"  {gpt_a.name:26s} | {gpt_a.oos_bits_per_byte:7.4f} | {gpt_a.model_bits:11.1f} | {gpt_a.total_two_part_mdl_bits:10.1f} "
        f"| {100*gpt_a_oracle.balanced_syntax_rate:8.1f}% | {100*gpt_a_oracle.exact_truth_rate:9.1f}% | {100*gpt_a_oracle.novelty_rate:5.1f}%"
    )
    print(
        f"  {'TOI_MetaSimmy_Observer':26s} | {toi_math.test_oos_bits_per_byte:7.4f} | {toi_math.theory_bits:11.1f} | {toi_math.train_total_mdl_bits:10.1f} "
        f"| {100*toi_math_oracle.balanced_syntax_rate:8.1f}% | {100*toi_math_oracle.exact_truth_rate:9.1f}% | {100*toi_math_oracle.novelty_rate:5.1f}%"
    )

    report["part2_math_identities"] = {
        "train_bytes": len(math_c.train_bytes),
        "test_bytes": len(math_c.test_bytes),
        "unigram": {"oos_bpb": round(uni_a.oos_bits_per_byte, 4), "total_mdl": round(uni_a.total_two_part_mdl_bits, 1)},
        "gzip": {"oos_bpb": round(gz_a.oos_bits_per_byte, 4), "total_mdl": round(gz_a.total_two_part_mdl_bits, 1)},
        "ngram5": {
            "oos_bpb": round(ng_a.oos_bits_per_byte, 4),
            "theory_bits": round(ng_a.model_bits, 1),
            "total_mdl": round(ng_a.total_two_part_mdl_bits, 1),
            "oracle": asdict(ng_a_oracle),
        },
        "gpt_nano": {
            "name": gpt_a.name,
            "num_params": gpt_a.num_parameters,
            "oos_bpb": round(gpt_a.oos_bits_per_byte, 4),
            "theory_bits_4bit": round(gpt_a.model_bits, 1),
            "total_mdl": round(gpt_a.total_two_part_mdl_bits, 1),
            "oracle": asdict(gpt_a_oracle),
        },
        "toi_observer": {
            "oos_bpb": round(toi_math.test_oos_bits_per_byte, 4),
            "theory_bits": round(toi_math.theory_bits, 1),
            "total_mdl": round(toi_math.train_total_mdl_bits, 1),
            "n_vocab_merges": len(toi_math.vocab.merges),
            "n_variable_classes": len(toi_math.clustering.variable_classes),
            "n_templates": len(toi_math.templates),
            "n_coref_laws": len(toi_math.coref_laws),
            "oracle": asdict(toi_math_oracle),
            "sample_equations": [s.strip() for s in toi_math_samples[:6]],
            "theory_summary": toi_math.format_human_readable(),
        },
    }

    # =========================================================================
    # 3. CORPUS 3: RANDOM PRINTABLE ASCII NULL CONTROL (Anti-Hallucination!)
    # =========================================================================
    null_c = make_random_ascii_null(n_train=30000, n_test=10000, seed=42)
    print("\n" + "=" * 108)
    print(f"PART 3: {null_c.name}  (Anti-Hallucination Null Control: uniform 32-char ASCII, true h = 5.000 bits/byte)")
    print("=" * 108)
    toi_null = evolve_language_observer(null_c.train_bytes, null_c.test_bytes, seed=42)
    print(
        f"  Minted blackboard merges: {len(toi_null.vocab.merges)} | Variable classes: {len(toi_null.clustering.variable_classes)} "
        f"| Structured grammar: {toi_null.used_structured_grammar} | OOS={toi_null.test_oos_bits_per_byte:.4f} bits/byte (true 5.0000)"
    )
    report["part3_random_null"] = {
        "n_vocab_merges": len(toi_null.vocab.merges),
        "n_variable_classes": len(toi_null.clustering.variable_classes),
        "used_structured_grammar": toi_null.used_structured_grammar,
        "oos_bpb": round(toi_null.test_oos_bits_per_byte, 4),
    }

    # =========================================================================
    # 4. RANDOM BIJECTIVE ASCII CIPHER-INVARIANCE PROOF!
    # =========================================================================
    print("\n" + "=" * 108)
    print("PART 4: RANDOM BIJECTIVE ASCII CIPHER-INVARIANCE PROOF (Proving ZERO English/Math Hardcoding!)")
    print("=" * 108)

    # Cipher Corpus 1 (MicroWorld)
    c_all_m, fwd_m, inv_m = apply_random_ascii_cipher(micro.train_bytes + micro.test_bytes, seed=777)
    c_tr_m = c_all_m[: len(micro.train_bytes)]
    c_te_m = c_all_m[len(micro.train_bytes) :]
    toi_cipher_m = evolve_language_observer(c_tr_m, c_te_m, seed=42)
    raw_c_samples_m = toi_cipher_m.sample_records(n_records=n_samples, seed=303)
    dec_samples_m = [
        bytes(inv_m.get(b, b) for b in s.encode("ascii", errors="ignore")).decode("ascii", errors="replace")
        for s in raw_c_samples_m
    ]
    cipher_m_oracle = grade_micro_world_samples(dec_samples_m, micro.train_records)
    print(
        f"  Ciphered MicroWorld | OOS={toi_cipher_m.test_oos_bits_per_byte:.4f} (plain {toi_micro.test_oos_bits_per_byte:.4f}) "
        f"| Vars={len(toi_cipher_m.clustering.variable_classes)} (plain {len(toi_micro.clustering.variable_classes)}) "
        f"| 0-Halluc={100*cipher_m_oracle.physically_consistent_rate:.1f}% | QA={100*cipher_m_oracle.qa_correct_rate:.1f}% "
        f"| Novel={100*cipher_m_oracle.novelty_rate:.1f}%"
    )

    # Cipher Corpus 2 (MathIdentities)
    c_all_a, fwd_a, inv_a = apply_random_ascii_cipher(math_c.train_bytes + math_c.test_bytes, seed=888)
    c_tr_a = c_all_a[: len(math_c.train_bytes)]
    c_te_a = c_all_a[len(math_c.train_bytes) :]
    toi_cipher_a = evolve_language_observer(c_tr_a, c_te_a, seed=42)
    raw_c_samples_a = toi_cipher_a.sample_records(n_records=n_samples, seed=404)
    dec_samples_a = [
        bytes(inv_a.get(b, b) for b in s.encode("ascii", errors="ignore")).decode("ascii", errors="replace")
        for s in raw_c_samples_a
    ]
    cipher_a_oracle = grade_math_samples(dec_samples_a, math_c.train_records)
    print(
        f"  Ciphered MathIdent  | OOS={toi_cipher_a.test_oos_bits_per_byte:.4f} (plain {toi_math.test_oos_bits_per_byte:.4f}) "
        f"| Vars={len(toi_cipher_a.clustering.variable_classes)} (plain {len(toi_math.clustering.variable_classes)}) "
        f"| Balanced={100*cipher_a_oracle.balanced_syntax_rate:.1f}% | SymPyTrue={100*cipher_a_oracle.exact_truth_rate:.1f}% "
        f"| Novel={100*cipher_a_oracle.novelty_rate:.1f}%"
    )

    report["part4_cipher_invariance"] = {
        "micro_world_cipher": {
            "oos_bpb": round(toi_cipher_m.test_oos_bits_per_byte, 4),
            "n_vars": len(toi_cipher_m.clustering.variable_classes),
            "oracle": asdict(cipher_m_oracle),
        },
        "math_identities_cipher": {
            "oos_bpb": round(toi_cipher_a.test_oos_bits_per_byte, 4),
            "n_vars": len(toi_cipher_a.clustering.variable_classes),
            "oracle": asdict(cipher_a_oracle),
        },
    }

    out_path = Path(__file__).resolve().parent / "language_genesis_results.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full Phase 2 ledger to {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
