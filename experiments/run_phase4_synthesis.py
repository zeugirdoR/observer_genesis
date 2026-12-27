"""Phase 4 Unified Synthesis Experiment: Tracks (1) + (2) + (3) End-to-End!

Executes all three requested research tracks in one clean, reproducible script:

  SECTION A — Track (1) Hierarchical Soft-TOI (Recursive Phrases + 1-Bit Delimiter Parity +
              2nd-Order Soft Hellinger HMM) & Track (2) Scaling to ~516 KB Real Prose:
    1. `AesopsFables_ASCII` (~154 KB train / 35 KB test)
    2. `NoisyNarrative_ASCII_3pct` (~163 KB train / 40 KB test, 3% char typos, 9 polysemous words)
    3. `GrimmsFairyTales_ASCII` (~420 KB train / 96 KB test, 50/12 full classic fairy tales)
    4. Multi-Scale Real Prose Learning Curve: 35 KB -> 72 KB -> 154 KB (Aesop) -> 420 KB (Grimm)
    5. `RandomASCII_Null` Anti-Hallucination Control + Random Bijective ASCII Cipher Invariance!

  SECTION B — Track (3) Bridging Phase 1's Emergent (1+3) Epistemic Spacetime to Real-Prose Observers:
    3.1 Exact Hellinger Concept Manifold Geometry (S^{|V|-1}_+(2), Participation Ratio, Lorentzian
        (1, d_eff) signature with c_{1/2}=1, MDS stress, Epistemic Proper Time dilation, 3D chart!)
    3.2 Online Seamless 3-Regime Narrative Horizon Extinction (Held-out Aesop -> Held-out Grimm ->
        15%-Corrupted Shuffled OOD Prose, zero boundary hints!)
    3.3 Competing Language Observers Observing Each Other (Aesop vs. Grimm mutual cross-entropy on
        real & generated prose + Horizontal Meta-Simmy Blackboard pooling Two-Part MDL gain!)
    3.4 Real-Prose Theorem 6.1 (1+3) Concept-Spacetime Pincer (Bare_Prose_MDL Anti-Kool-Aid control
        vs. Attractive_Only vs. UV_Packing_Only vs. Pure_TOI_Pincer on both Aesop & Grimm!)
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

from observer_genesis.ascii_corpora import make_random_ascii_null
from observer_genesis.neural_baselines import (
    ByteNgramProseBaseline,
    GPTNanoProseBaseline,
    UnigramProseBaseline,
    run_gzip_baseline,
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
from observer_genesis.spacetime_language_bridge import (
    analyze_language_hellinger_manifold,
    run_language_mutual_ecosystem,
    run_prose_regime_shift_extinction,
    run_prose_spacetime_1plus3_pincer,
)


def apply_random_ascii_cipher(data: bytes, seed: int = 999) -> Tuple[bytes, Dict[int, int], Dict[int, int]]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(data))
    perm = list(rng.permutation(uniq))
    fwd = {int(a): int(b) for a, b in zip(uniq, perm)}
    inv = {int(b): int(a) for a, b in zip(uniq, perm)}
    return bytes(fwd[b] for b in data), fwd, inv


def _eval_corpus(corpus: ProseCorpusSpec, n_samples: int = 80, gpt_steps: int = 2500, seed: int = 42) -> dict:
    print("\n" + "=" * 118)
    print(f"CORPUS: {corpus.name}  (train={len(corpus.train_bytes):,} B / {len(corpus.train_stories)} stories, "
          f"test={len(corpus.test_bytes):,} B / {len(corpus.test_stories)} stories)")
    print("=" * 118)

    suite = build_minimal_pair_suite(corpus.test_stories, seed=123)
    test_ceil = evaluate_generative_fidelity(corpus.test_stories, corpus.train_stories, corpus.test_stories)
    print(
        f"  Suite: {len(suite.syntax_pairs)} syntax | {len(suite.entity_pairs)} entity-PMI | "
        f"{len(suite.discourse_pairs)} discourse-PMI | {len(suite.real_passages)} OOD pairs"
    )

    t0 = time.time()
    toi = evolve_soft_prose_observer(corpus.train_bytes, seed=seed)
    t_toi = time.time() - t0
    assert toi.encoder.decode(toi.encoder.encode(corpus.test_bytes)) == corpus.test_bytes
    print("\n" + toi.inspect_polysemy_and_states(top_k_states=6, top_words=6))

    uni = UnigramProseBaseline(corpus.train_bytes)
    gz = run_gzip_baseline(corpus.train_bytes, corpus.test_bytes)
    ng = ByteNgramProseBaseline(corpus.train_bytes, order=5, record_delimiter=corpus.record_delimiter)
    t_g = time.time()
    gpt = GPTNanoProseBaseline(
        corpus.train_bytes,
        block_size=384,
        d_model=64,
        n_head=4,
        n_layer=3,
        train_steps=gpt_steps,
        record_delimiter=corpus.record_delimiter,
        seed=seed,
    )
    t_gpt = time.time() - t_g

    print(f"\n  [TOI evolved in {t_toi:.1f}s CPU | GPT-nano trained in {t_gpt:.1f}s GPU ({gpt_steps} steps)]")
    print(f"  {'Model':22s} | {'OOS b/B':>7s} | {'Theory bits':>11s} | {'Total MDL':>11s} | {'RealW%':>6s} | {'dH2':>5s} | {'Struct%':>7s} | {'Syn%':>6s} | {'EntPMI%':>7s} | {'DiscPMI%':>8s}")
    print("  " + "-" * 114)

    models_out: Dict[str, dict] = {}
    models_out[gz.name] = {
        "oos_bpb": round(gz.oos_bits_per_byte, 4),
        "theory_bits": None,
        "total_mdl_bits": round(gz.total_two_part_mdl_bits, 1),
    }

    for m in [uni, ng, gpt, toi]:
        oos = m.score_bytes_bits(corpus.test_bytes) / max(len(corpus.test_bytes), 1)
        coh = evaluate_coherence_and_calibration(m, suite)
        smps = m.sample_passages(n_samples, seed=101) if m is not uni else []
        fid = evaluate_generative_fidelity(smps, corpus.train_stories, corpus.test_stories) if smps else None
        models_out[m.name] = {
            "oos_bpb": round(oos, 4),
            "byte_ppl": round(2.0 ** oos, 3),
            "theory_bits": round(m.theory_bits, 1),
            "total_mdl_bits": round(m.train_total_mdl_bits, 1),
            "fidelity": asdict(fid) if fid else None,
            "coherence": asdict(coh),
            "sample_excerpts": [s[:360] for s in smps[:2]],
        }
        rw = f"{100*fid.real_word_rate:5.1f}%" if fid else "    —"
        dh2 = f"{fid.hellinger_bigram:5.3f}" if fid else "    —"
        st = f"{100*fid.surface_structure_rate:6.1f}%" if fid else "      —"
        print(
            f"  {m.name:22s} | {oos:7.4f} | {m.theory_bits:11,.1f} | {m.train_total_mdl_bits:11,.1f} | "
            f"{rw:>6s} | {dh2:>5s} | {st:>7s} | {100*coh.syntax_acc:5.1f}% | {100*coh.entity_coh_pmi_acc:6.1f}% | {100*coh.discourse_pmi_acc:7.1f}%"
        )
        if m is uni:
            print(
                f"  {gz.name:22s} | {gz.oos_bits_per_byte:7.4f} | {'—':>11s} | {gz.total_two_part_mdl_bits:11,.1f} | "
                f"{'—':>6s} | {'—':>5s} | {'—':>7s} | {'—':>6s} | {'—':>7s} | {'—':>8s}"
            )

    print(f"  [Test Ceiling: RealW={100*test_ceil.real_word_rate:.1f}%, Struct={100*test_ceil.surface_structure_rate:.1f}%]")
    print(f"  Sample [GPT]: {models_out[gpt.name]['sample_excerpts'][0][:260].replace(chr(10), ' // ')}")
    print(f"  Sample [TOI]: {models_out[toi.name]['sample_excerpts'][0][:260].replace(chr(10), ' // ')}")

    return {
        "corpus": {
            "name": corpus.name,
            "train_bytes": len(corpus.train_bytes),
            "test_bytes": len(corpus.test_bytes),
            "n_train_stories": len(corpus.train_stories),
            "n_test_stories": len(corpus.test_stories),
            "test_ceiling": asdict(test_ceil),
        },
        "models": models_out,
        "toi_theory_summary": toi.inspect_polysemy_and_states(top_k_states=6, top_words=6),
        "toi_obj": toi,
        "suite_obj": suite,
    }


def main() -> None:
    t_start = time.time()
    report: dict = {}

    aesop = load_aesops_fables_corpus(train_frac=0.80, seed=42)
    noisy = make_noisy_narrative_corpus(n_train_stories=260, n_test_stories=65, noise_rate=0.03, seed=42)
    grimm = load_grimms_fairy_tales_corpus(train_frac=0.80, seed=42)

    # =========================================================================
    # SECTION A: TRACKS (1) + (2) — HIERARCHICAL SOFT-TOI ACROSS 3 CORPORA
    # =========================================================================
    r_aesop = _eval_corpus(aesop, n_samples=80, gpt_steps=2500, seed=42)
    toi_aesop = r_aesop.pop("toi_obj")
    suite_aesop = r_aesop.pop("suite_obj")
    report["part1_aesop"] = r_aesop

    r_noisy = _eval_corpus(noisy, n_samples=80, gpt_steps=2500, seed=42)
    toi_noisy = r_noisy.pop("toi_obj")
    suite_noisy = r_noisy.pop("suite_obj")
    report["part2_noisy"] = r_noisy

    r_grimm = _eval_corpus(grimm, n_samples=60, gpt_steps=3000, seed=42)
    toi_grimm = r_grimm.pop("toi_obj")
    suite_grimm = r_grimm.pop("suite_obj")
    report["part3_grimm_516kb"] = r_grimm

    # Null Control + Cipher Invariance Proof
    print("\n" + "=" * 118)
    print("PART 4: NULL CONTROL & RANDOM BIJECTIVE ASCII CIPHER-INVARIANCE PROOF")
    print("=" * 118)
    null_c = make_random_ascii_null(n_train=30000, n_test=10000, seed=42)
    toi_null = evolve_soft_prose_observer(null_c.train_bytes, seed=42)
    null_oos = toi_null.score_bytes_bits(null_c.test_bytes) / len(null_c.test_bytes)
    n_hctx = toi_null.lex_bdry_tree.num_higher_contexts + toi_null.lex_cont_tree.num_higher_contexts
    print(f"  [NULL] merges={len(toi_null.vocab.merges)} phrases={len(toi_null.phrase_merges)} K={toi_null.hmm.K} parity={toi_null.parity_model.parity_tok} higher_ctx={n_hctx} Tbits={toi_null.theory_bits:.1f} OOS={null_oos:.4f}")
    report["part4_null"] = {
        "merges": len(toi_null.vocab.merges),
        "phrases": len(toi_null.phrase_merges),
        "hmm_k": toi_null.hmm.K,
        "parity_tok": toi_null.parity_model.parity_tok,
        "higher_ctx": n_hctx,
        "theory_bits": round(toi_null.theory_bits, 1),
        "oos_bpb": round(null_oos, 4),
    }

    cipher_out = {}
    for key, corpus, p_obs, p_suite, c_seed in [
        ("aesop", aesop, toi_aesop, suite_aesop, 777),
        ("noisy", noisy, toi_noisy, suite_noisy, 888),
    ]:
        all_b = corpus.train_bytes + corpus.test_bytes
        c_all, fwd, _ = apply_random_ascii_cipher(all_b, seed=c_seed)
        c_tr, c_te = c_all[: len(corpus.train_bytes)], c_all[len(corpus.train_bytes) :]
        c_obs = evolve_soft_prose_observer(c_tr, seed=42)
        c_oos = c_obs.score_bytes_bits(c_te) / len(c_te)
        p_oos = p_obs.score_bytes_bits(corpus.test_bytes) / len(corpus.test_bytes)
        c_coh = evaluate_coherence_and_calibration(c_obs, apply_cipher_to_suite(p_suite, fwd))
        p_coh = evaluate_coherence_and_calibration(p_obs, p_suite)
        print(
            f"  [CIPHER] {corpus.name:25s} | OOS={c_oos:.4f} (plain {p_oos:.4f}) | "
            f"Syn={100*c_coh.syntax_acc:.1f}% ({100*p_coh.syntax_acc:.1f}%) | "
            f"EntPMI={100*c_coh.entity_coh_pmi_acc:.1f}% ({100*p_coh.entity_coh_pmi_acc:.1f}%) | "
            f"DiscPMI={100*c_coh.discourse_pmi_acc:.1f}% ({100*p_coh.discourse_pmi_acc:.1f}%)"
        )
        cipher_out[key] = {
            "plain_oos": round(p_oos, 4), "cipher_oos": round(c_oos, 4),
            "plain_syn": round(p_coh.syntax_acc, 4), "cipher_syn": round(c_coh.syntax_acc, 4),
            "plain_ent_pmi": round(p_coh.entity_coh_pmi_acc, 4), "cipher_ent_pmi": round(c_coh.entity_coh_pmi_acc, 4),
            "plain_disc_pmi": round(p_coh.discourse_pmi_acc, 4), "cipher_disc_pmi": round(c_coh.discourse_pmi_acc, 4),
        }
    report["part4_cipher_invariance"] = cipher_out

    # =========================================================================
    # SECTION B: TRACK (3) — PHASE 1 (1+3) SPACETIME <-> REAL-PROSE BRIDGE!
    # =========================================================================
    print("\n" + "=" * 118)
    print("SECTION B (TRACK 3): BRIDGING EMERGENT (1+3) EPISTEMIC SPACETIME TO REAL-PROSE LANGUAGE OBSERVERS")
    print("=" * 118)

    # 3.1 Hellinger Concept Manifold & Epistemic Proper Time Dilation
    print("\n  [3.1] EXACT HELLINGER CONCEPT MANIFOLD GEOMETRY & EPISTEMIC PROPER-TIME DILATION:")
    m_aesop = analyze_language_hellinger_manifold(toi_aesop, aesop.name, aesop.test_bytes)
    m_grimm = analyze_language_hellinger_manifold(toi_grimm, grimm.name, grimm.test_bytes)
    for m in (m_aesop, m_grimm):
        print(
            f"    {m.corpus_name:24s} | K={m.K}, |V|={m.vocab_size} | mean d_H={m.mean_hellinger_dist:.3f} rad | "
            f"Intrinsic d_PR={m.participation_ratio_d:.2f} | Lorentzian sig={m.lorentzian_signature} (c={m.epistemic_light_speed:.1f})"
        )
        print(
            f"      Epistemic Proper Time: mean dtau={m.mean_proper_time_step:.3f} rad | corr(dtau, surprisal)={m.corr_proper_time_vs_surprisal:+.3f} | "
            f"high-surp/low-surp time-dilation={m.time_dilation_ratio:.2f}x ({m.mean_proper_time_high_surprisal:.3f} vs {m.mean_proper_time_low_surprisal:.3f})"
        )
        print("      Emergent 3D Epistemic Concept Coordinates (top 5 states):")
        for item in m.concept_coords_3d[:5]:
            print(f"        {item['state']} xyz={item['xyz']} : {item['top_tokens']}")

    # 3.2 Online Seamless 3-Regime Narrative Horizon Extinction (Aesop -> Grimm -> OOD Noise)
    print("\n  [3.2] ONLINE SEAMLESS 3-REGIME NARRATIVE HORIZON EXTINCTION (Aesop -> Grimm -> 15%-Corrupted OOD):")
    reg_rep = run_prose_regime_shift_extinction(toi_aesop, toi_grimm, aesop.test_bytes, grimm.test_bytes, window_bytes=500, seed=42)
    print(
        f"    Regime 1 (Aesop, n={reg_rep.n_aesop_windows}): Aesop false extinctions={reg_rep.aesop_false_extinctions}/{reg_rep.n_aesop_windows} "
        f"(mean margin={reg_rep.mean_margin_aesop_in_r1:+.3f} b/B)"
    )
    print(
        f"    Regime 2 (Grimm, n={reg_rep.n_grimm_windows}): First Aesop extinction at window #{reg_rep.first_aesop_extinction_step_in_grimm} | "
        f"Aesop extinct={100*reg_rep.grimm_aesop_extinction_rate:.1f}% | Grimm survives={100*reg_rep.grimm_survival_rate:.1f}% "
        f"(margins A={reg_rep.mean_margin_aesop_in_r2:+.3f}, G={reg_rep.mean_margin_grimm_in_r2:+.3f})"
    )
    print(
        f"    Regime 3 (OOD Noise, n={reg_rep.n_noise_windows}): Mutual DOUBLE Extinction (t_A=t_G=0)={100*reg_rep.noise_mutual_double_extinction_rate:.1f}% "
        f"(margins A={reg_rep.mean_margin_both_in_r3[0]:+.3f}, G={reg_rep.mean_margin_both_in_r3[1]:+.3f})"
    )

    # 3.3 Competing Language Observers Observing Each Other + Horizontal Meta-Simmy Blackboard Transfer
    print("\n  [3.3] COMPETING LANGUAGE OBSERVERS & HORIZONTAL META-SIMMY BLACKBOARD TRANSFER (Aesop <-> Grimm):")
    eco = run_language_mutual_ecosystem(
        toi_aesop, toi_grimm, aesop.train_bytes, aesop.test_bytes, grimm.train_bytes, grimm.test_bytes, seed=42
    )
    print(
        f"    Cross-Domain Real OOS: Aesop->Aesop={eco.aesop_on_aesop_bpb:.4f}, Aesop->Grimm={eco.aesop_on_grimm_bpb:.4f} | "
        f"Grimm->Grimm={eco.grimm_on_grimm_bpb:.4f}, Grimm->Aesop={eco.grimm_on_aesop_bpb:.4f}"
    )
    print(
        f"    Mutual Peer-Sample OOS: Aesop->GenA={eco.aesop_on_gen_aesop_bpb:.4f}, Aesop->GenG={eco.aesop_on_gen_grimm_bpb:.4f} | "
        f"Grimm->GenG={eco.grimm_on_gen_grimm_bpb:.4f}, Grimm->GenA={eco.grimm_on_gen_aesop_bpb:.4f}"
    )
    print(
        f"    Shared Blackboard ({eco.shared_bb_merges} words + {eco.shared_bb_phrases} phrases): "
        f"Shared->Aesop={eco.shared_on_aesop_bpb:.4f} (vs {eco.aesop_on_aesop_bpb:.4f}!), "
        f"Shared->Grimm={eco.shared_on_grimm_bpb:.4f} (vs {eco.grimm_on_grimm_bpb:.4f}!)"
    )
    print(
        f"    Collective Two-Part MDL: Isolated={eco.isolated_total_mdl_bits:,.1f} vs Shared={eco.shared_total_mdl_bits:,.1f} "
        f"(Horizontal Transfer Gain = {eco.mdl_transfer_gain_bits:+,.1f} bits!)"
    )

    # 3.4 Real-Prose Theorem 6.1 (1+3) Concept-Spacetime Pincer (with Bare Control!)
    print("\n  [3.4] REAL-PROSE THEOREM 6.1 (1+3) CONCEPT-SPACETIME PINCER (24 Observers, d in 1..8, r_H: 1.0 -> 0.04):")
    pincer_out = {}
    for label, obs_p, te_b in [("AesopsFables_ASCII", toi_aesop, aesop.test_bytes), ("GrimmsFairyTales_ASCII", toi_grimm, grimm.test_bytes)]:
        nll_d, reg_list = run_prose_spacetime_1plus3_pincer(obs_p, te_b, n_observers=24, n_steps=36, seed=42)
        print(f"    [{label}] Real-prose HMM NLL by concept dim d=1..8: {nll_d}")
        for rr in reg_list:
            print(f"      {rr.regime:24s} | final d hist={rr.final_d_hist} | mean d={rr.mean_d:.2f} | locked 1+3={rr.locked_1plus3}")
        pincer_out[label] = {"nll_by_d": nll_d, "regimes": [asdict(r) for r in reg_list]}

    report["sectionB_spacetime_language_bridge"] = {
        "exp3_1_concept_manifold": {"aesop": asdict(m_aesop), "grimm": asdict(m_grimm)},
        "exp3_2_prose_regime_shift": asdict(reg_rep),
        "exp3_3_mutual_language_ecosystem": asdict(eco),
        "exp3_4_prose_1plus3_pincer": pincer_out,
    }

    out_path = Path(__file__).resolve().parent / "phase4_synthesis_results.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved complete Phase 4 synthesis ledger to {out_path} in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
