"""Phase 5 Pillar 1 Experiment: Neuro-Symbolic TOI + Transformer (Hinton Slow/Fast Weights).

Strict 4-Way Controlled Ablation across 3 open-domain prose corpora + MicroWorld Logical Gate + Null + Cipher:
  (A) `GPT_nano_SlowOnly`   — Slow Byte Transformer ONLY (3L 186k params, NO TOI!)
  (B) `TOI_HierProse_K24`   — Pure Symbolic/Fast TOI ONLY (NO neural weights!)
  (C) `TOI_SlowSym_NoFast`  — Slow Transformer + Symbolic TOI Anchor (Fast Episode/Parity Weights OFF!)
  (D) `TOI_SlowFast_Hybrid` — FULL HYBRID: Slow Transformer + Symbolic TOI + Fast Hinton/TOI Weights!

Plus:
  - `MicroWorld_ASCII` Neuro-Symbolic Logical Fast-Weight Gate (`GPT_nano_SlowOnly` vs `Pure TOI` vs `TOI_SlowFast_LogicalGate`)
  - `RandomASCII_Null` Anti-Hallucination Control
  - Exact Bit-for-Bit Random Bijective ASCII Cipher Invariance Check on Aesop!
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from observer_genesis.ascii_corpora import (
    grade_micro_world_samples,
    make_micro_english_corpus,
    make_random_ascii_null,
)
from observer_genesis.prose_corpora import (
    ProseCorpusSpec,
    load_aesops_fables_corpus,
    load_grimms_fairy_tales_corpus,
    make_noisy_narrative_corpus,
)
from observer_genesis.prose_metrics import (
    apply_cipher_to_suite,
    build_minimal_pair_suite,
    evaluate_coherence_and_calibration,
    evaluate_generative_fidelity,
)
from observer_genesis.prose_observer import evolve_soft_prose_observer
from observer_genesis.toi_transformer import (
    evolve_toi_logical_slowfast_microworld,
    evolve_toi_slowfast_transformer,
)


def apply_random_ascii_cipher(data: bytes, seed: int = 999) -> Tuple[bytes, Dict[int, int], Dict[int, int]]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(data))
    perm = list(rng.permutation(uniq))
    fwd = {int(a): int(b) for a, b in zip(uniq, perm)}
    inv = {int(b): int(a) for a, b in zip(uniq, perm)}
    return bytes(fwd[b] for b in data), fwd, inv


def _run_4way_corpus(
    corpus: ProseCorpusSpec,
    n_samples: int = 60,
    train_steps: int = 2500,
    seed: int = 42,
) -> dict:
    print("\n" + "=" * 122)
    print(
        f"4-WAY SLOW/FAST ABLATION: {corpus.name}  "
        f"(train={len(corpus.train_bytes):,} B / {len(corpus.train_stories)}, "
        f"test={len(corpus.test_bytes):,} B / {len(corpus.test_stories)})"
    )
    print("=" * 122)

    suite = build_minimal_pair_suite(corpus.test_stories, seed=123)
    test_ceil = evaluate_generative_fidelity(corpus.test_stories, corpus.train_stories, corpus.test_stories)

    # (B) Pure Symbolic/Fast TOI ONLY
    t0 = time.time()
    toi_pure = evolve_soft_prose_observer(corpus.train_bytes, seed=seed)
    t_tp = time.time() - t0

    # (D) Full TOI Slow/Fast Hybrid + EXACT Ablation Clones (A) Slow-Only and (C) Slow+Sym (No Fast)!
    t0 = time.time()
    toi_sf = evolve_toi_slowfast_transformer(
        corpus.train_bytes,
        d_model=64,
        n_head=4,
        n_layer=3,
        block_size=384,
        train_steps=train_steps,
        seed=seed,
    )
    t_sf = time.time() - t0

    gpt_slow_only = toi_sf.clone_ablation(
        f"GPT_nano_SlowOnly_{toi_sf.num_parameters//1000}k",
        corpus.train_bytes,
        use_sym_anchor=False,
        use_fast_weights=False,
    )
    toi_slow_sym = toi_sf.clone_ablation(
        f"TOI_SlowSym_NoFast_{toi_sf.num_parameters//1000}k",
        corpus.train_bytes,
        use_sym_anchor=True,
        use_fast_weights=False,
    )

    print("\n" + toi_sf.describe())
    print(f"  [Timings: Pure-TOI {t_tp:.1f}s CPU | TOI+GPT Slow/Fast Hybrid {t_sf:.1f}s GPU]")
    print(
        f"\n  {'Model':25s} | {'OOS b/B':>7s} | {'Theory bits':>11s} | {'Total MDL':>11s} | "
        f"{'RealW%':>6s} | {'dH2':>5s} | {'Struct%':>7s} | {'Syn%':>6s} | {'EntPMI%':>7s} | {'DiscPMI%':>8s} | {'OOD_N':>5s}"
    )
    print("  " + "-" * 120)

    out_models = {}
    for m in [gpt_slow_only, toi_pure, toi_slow_sym, toi_sf]:
        oos = m.score_bytes_bits(corpus.test_bytes) / max(len(corpus.test_bytes), 1)
        coh = evaluate_coherence_and_calibration(m, suite)
        smps = m.sample_passages(n_samples, seed=101)
        fid = evaluate_generative_fidelity(smps, corpus.train_stories, corpus.test_stories)
        out_models[m.name] = {
            "oos_bpb": round(oos, 4),
            "byte_ppl": round(2.0 ** oos, 3),
            "theory_bits": round(m.theory_bits, 1),
            "total_mdl_bits": round(m.train_total_mdl_bits, 1),
            "fidelity": asdict(fid),
            "coherence": asdict(coh),
            "sample_excerpts": [s[:380] for s in smps[:2]],
        }
        print(
            f"  {m.name:25s} | {oos:7.4f} | {m.theory_bits:11,.1f} | {m.train_total_mdl_bits:11,.1f} | "
            f"{100*fid.real_word_rate:5.1f}% | {fid.hellinger_bigram:5.3f} | {100*fid.surface_structure_rate:6.1f}% | "
            f"{100*coh.syntax_acc:5.1f}% | {100*coh.entity_coh_pmi_acc:6.1f}% | {100*coh.discourse_pmi_acc:7.1f}% | "
            f"{coh.ood_noise_auroc:5.3f}"
        )

    print(f"  [Test Ceiling: RealW={100*test_ceil.real_word_rate:.1f}%, Struct={100*test_ceil.surface_structure_rate:.1f}%]")
    print("\n  UN-CHERRY-PICKED FREE-RUNNING SAMPLES (Sample #1):")
    for m in [gpt_slow_only, toi_pure, toi_sf]:
        ex = out_models[m.name]["sample_excerpts"][0][:290].replace("\n", " // ")
        print(f"  [{m.name:23s}]: {ex}")

    return {
        "corpus": {
            "name": corpus.name,
            "train_bytes": len(corpus.train_bytes),
            "test_bytes": len(corpus.test_bytes),
            "test_ceiling": asdict(test_ceil),
        },
        "models": out_models,
        "toi_sf_obj": toi_sf,
        "suite_obj": suite,
    }


def main() -> None:
    t_all = time.time()
    report = {}

    aesop = load_aesops_fables_corpus(train_frac=0.80, seed=42)
    noisy = make_noisy_narrative_corpus(n_train_stories=260, n_test_stories=65, noise_rate=0.03, seed=42)
    grimm = load_grimms_fairy_tales_corpus(train_frac=0.80, seed=42)

    r_aesop = _run_4way_corpus(aesop, n_samples=60, train_steps=2500, seed=42)
    sf_aesop = r_aesop.pop("toi_sf_obj")
    suite_aesop = r_aesop.pop("suite_obj")
    report["aesop"] = r_aesop

    r_noisy = _run_4way_corpus(noisy, n_samples=60, train_steps=2500, seed=42)
    r_noisy.pop("toi_sf_obj")
    r_noisy.pop("suite_obj")
    report["noisy"] = r_noisy

    r_grimm = _run_4way_corpus(grimm, n_samples=60, train_steps=3000, seed=42)
    r_grimm.pop("toi_sf_obj")
    r_grimm.pop("suite_obj")
    report["grimm"] = r_grimm

    # ------------------------------------------------------------------
    # MICROWORLD NEURO-SYMBOLIC LOGICAL FAST-WEIGHT GATE TEST
    # ------------------------------------------------------------------
    print("\n" + "=" * 122)
    print("NEURO-SYMBOLIC LOGICAL FAST-WEIGHT GATE: MicroWorld_ASCII (Strict Physical Laws & QA)")
    print("=" * 122)
    mw = make_micro_english_corpus(n_train_stories=320, n_test_stories=100, seed=42)
    mw_slow, mw_logic, mw_hyb = evolve_toi_logical_slowfast_microworld(mw.train_bytes, train_steps=1200, seed=42)
    mw_out = {}
    for label, obj in [
        ("GPT_nano_SlowOnly", mw_slow),
        ("TOI_Pure_Relational", mw_logic),
        ("TOI_SlowFast_LogicalGate", mw_hyb),
    ]:
        if hasattr(obj, "evaluate_bytes_nll_bits"):
            oos = obj.evaluate_bytes_nll_bits(mw.test_bytes) / len(mw.test_bytes)
        else:
            oos = obj.score_bytes_bits(mw.test_bytes) / len(mw.test_bytes)
        if hasattr(obj, "sample_episodes"):
            smps = obj.sample_episodes(120, seed=101)
        elif hasattr(obj, "sample_records"):
            smps = obj.sample_records(120, seed=101)
        else:
            smps = obj.sample_passages(120, seed=101, max_chars=360, record_delimiter="\n\n", min_chars=40)
        g = grade_micro_world_samples(smps, mw.train_records)
        qa_ok = int(round(g.qa_correct_rate * g.n_qa_checked))
        mw_out[label] = {
            "oos_bpb": round(oos, 4),
            "grammatical_rate": round(g.grammatical_rate, 4),
            "physically_consistent_rate": round(g.physically_consistent_rate, 4),
            "qa_correct_rate": round(g.qa_correct_rate, 4),
            "qa_correct": qa_ok,
            "qa_total": g.n_qa_checked,
            "novelty_rate": round(g.novelty_rate, 4),
        }
        print(
            f"  {label:26s} | OOS={oos:.4f} b/B | Gram={100*g.grammatical_rate:5.1f}% "
            f"| 0-Halluc={100*g.physically_consistent_rate:5.1f}% "
            f"| QA={100*g.qa_correct_rate:5.1f}% ({qa_ok}/{g.n_qa_checked}) | Novel={100*g.novelty_rate:5.1f}%"
        )
    report["microworld_logical_gate"] = mw_out

    # ------------------------------------------------------------------
    # NULL CONTROL & EXACT BIT-FOR-BIT RANDOM ASCII CIPHER INVARIANCE
    # ------------------------------------------------------------------
    print("\n" + "=" * 122)
    print("NULL CONTROL & EXACT RANDOM BIJECTIVE ASCII CIPHER-INVARIANCE CHECK (TOI + Transformer Hybrid)")
    print("=" * 122)
    null_c = make_random_ascii_null(n_train=30000, n_test=10000, seed=42)
    sf_null = evolve_toi_slowfast_transformer(null_c.train_bytes, d_model=64, n_layer=2, train_steps=400, seed=42)
    null_oos = sf_null.score_bytes_bits(null_c.test_bytes) / len(null_c.test_bytes)
    print(
        f"  [NULL] merges={sf_null.n_bb_merges} phrases={sf_null.n_bb_phrases} "
        f"sym_anchor={sf_null.use_sym_anchor} fast_weights={sf_null.use_fast_weights} "
        f"OOS={null_oos:.4f} (true 5.0000)"
    )
    report["null_control"] = {
        "merges": sf_null.n_bb_merges,
        "phrases": sf_null.n_bb_phrases,
        "sym_anchor_active": sf_null.use_sym_anchor,
        "fast_weights_active": sf_null.use_fast_weights,
        "oos_bpb": round(null_oos, 4),
    }

    # Exact Bit-for-Bit Cipher Invariance on Aesop!
    all_a = aesop.train_bytes + aesop.test_bytes
    c_all, fwd, _ = apply_random_ascii_cipher(all_a, seed=777)
    c_tr, c_te = c_all[: len(aesop.train_bytes)], c_all[len(aesop.train_bytes) :]
    sf_c = evolve_toi_slowfast_transformer(c_tr, d_model=64, n_head=4, n_layer=3, block_size=384, train_steps=2500, seed=42)
    c_oos = sf_c.score_bytes_bits(c_te) / len(c_te)
    p_oos = sf_aesop.score_bytes_bits(aesop.test_bytes) / len(aesop.test_bytes)
    c_coh = evaluate_coherence_and_calibration(sf_c, apply_cipher_to_suite(suite_aesop, fwd))
    p_coh = evaluate_coherence_and_calibration(sf_aesop, suite_aesop)
    print(
        f"  [CIPHER Aesop] OOS={c_oos:.6f} (plain {p_oos:.6f}, |diff|={abs(c_oos - p_oos):.2e}) | "
        f"Syn={100*c_coh.syntax_acc:.1f}% ({100*p_coh.syntax_acc:.1f}%) | "
        f"EntPMI={100*c_coh.entity_coh_pmi_acc:.1f}% ({100*p_coh.entity_coh_pmi_acc:.1f}%) | "
        f"DiscPMI={100*c_coh.discourse_pmi_acc:.1f}% ({100*p_coh.discourse_pmi_acc:.1f}%)"
    )
    report["cipher_aesop"] = {
        "plain_oos": round(p_oos, 6),
        "cipher_oos": round(c_oos, 6),
        "abs_diff": round(abs(c_oos - p_oos), 8),
        "plain_syn": round(p_coh.syntax_acc, 4),
        "cipher_syn": round(c_coh.syntax_acc, 4),
        "plain_ent_pmi": round(p_coh.entity_coh_pmi_acc, 4),
        "cipher_ent_pmi": round(c_coh.entity_coh_pmi_acc, 4),
        "plain_disc_pmi": round(p_coh.discourse_pmi_acc, 4),
        "cipher_disc_pmi": round(c_coh.discourse_pmi_acc, 4),
    }

    out_path = Path(__file__).resolve().parent / "toi_transformer_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Pillar 1 TOI+Transformer 4-way ablation ledger to {out_path} in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
