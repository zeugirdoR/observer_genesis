"""Phase 3 End-to-End Benchmark: Soft-TOI Open-Domain & Noisy Prose Genesis (6-Axis Suite).

Runs the EXACT SAME domain-agnostic, bijective-cipher-invariant `evolve_soft_prose_observer`
engine (zero English/ASCII hints!) across:
  Part 1: `AesopsFables_ASCII` — Real human-written public-domain prose (Project Gutenberg #21)
  Part 2: `NoisyNarrative_ASCII_3pct` — Controlled noisy (3% char typos) & polysemous open-world stories
  Part 3: Low-Data Sample-Efficiency Learning Curve (25% -> 50% -> 100% of Aesop's Fables)
  Part 4: `RandomASCII_Null` — Anti-hallucination uniform random ASCII control
  Part 5: Random Bijective ASCII Cipher-Invariance Proof across ALL minimal-pair & OOS metrics!

Benchmarked head-to-head across ALL 6 objective epistemic axes against:
  - `Byte_Unigram_M0`
  - `gzip_LZ77_L9`
  - `Byte_5gram_LM` (interpolated KT/Witten-Bell)
  - `GPT_nano_3L` (un-handicapped GPU 3-layer causal Transformer, block_size=384, 2,500 steps)
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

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
    make_noisy_narrative_corpus,
)
from observer_genesis.prose_metrics import (
    apply_cipher_to_suite,
    build_minimal_pair_suite,
    evaluate_coherence_and_calibration,
    evaluate_generative_fidelity,
)
from observer_genesis.prose_observer import evolve_soft_prose_observer


def apply_random_ascii_cipher(data: bytes, seed: int = 999) -> Tuple[bytes, Dict[int, int], Dict[int, int]]:
    rng = np.random.default_rng(seed)
    uniq = sorted(set(data))
    perm = list(rng.permutation(uniq))
    fwd = {int(a): int(b) for a, b in zip(uniq, perm)}
    inv = {int(b): int(a) for a, b in zip(uniq, perm)}
    return bytes(fwd[b] for b in data), fwd, inv


def _evaluate_corpus_head_to_head(
    corpus: ProseCorpusSpec,
    n_samples: int = 80,
    gpt_steps: int = 2500,
    seed: int = 42,
) -> dict:
    print("\n" + "=" * 116)
    print(f"CORPUS: {corpus.name}  (train={len(corpus.train_bytes):,} B / {len(corpus.train_stories)} stories, "
          f"test={len(corpus.test_bytes):,} B / {len(corpus.test_stories)} stories)")
    print("=" * 116)

    suite = build_minimal_pair_suite(corpus.test_stories, seed=123)
    test_oracle_fid = evaluate_generative_fidelity(corpus.test_stories, corpus.train_stories, corpus.test_stories)
    print(
        f"  Minimal-Pair Suite: {len(suite.syntax_pairs)} syntax | {len(suite.entity_pairs)} entity-PMI | "
        f"{len(suite.discourse_pairs)} discourse-PMI | {len(suite.real_passages)} OOD pairs"
    )
    print(
        f"  Held-Out Real Prose Ceiling: RealW={100*test_oracle_fid.real_word_rate:.1f}% | "
        f"Struct={100*test_oracle_fid.surface_structure_rate:.1f}% | "
        f"Nov4g={100*test_oracle_fid.novel_4gram_rate:.1f}% | NovSent={100*test_oracle_fid.novel_sentence_rate:.1f}%"
    )

    # 1. Evolve Soft-TOI Observer
    t0 = time.time()
    toi_obs = evolve_soft_prose_observer(corpus.train_bytes, seed=seed)
    toi_time = time.time() - t0
    print("\n" + toi_obs.inspect_polysemy_and_states(top_k_states=8, top_words=7))

    # 2. Fit un-handicapped baselines on identical `train_bytes`
    uni_m = UnigramProseBaseline(corpus.train_bytes)
    gz_m = run_gzip_baseline(corpus.train_bytes, corpus.test_bytes)
    ng_m = ByteNgramProseBaseline(corpus.train_bytes, order=5, record_delimiter=corpus.record_delimiter)

    t_gpt = time.time()
    gpt_m = GPTNanoProseBaseline(
        corpus.train_bytes,
        block_size=384,
        d_model=64,
        n_head=4,
        n_layer=3,
        train_steps=gpt_steps,
        record_delimiter=corpus.record_delimiter,
        seed=seed,
    )
    gpt_time = time.time() - t_gpt

    # 3. Score ALL models across ALL 6 axes identically!
    results: Dict[str, dict] = {}
    scored_models = [uni_m, ng_m, gpt_m, toi_obs]

    print(f"\n  [TOI evolved in {toi_time:.1f}s CPU | GPT-nano trained in {gpt_time:.1f}s GPU]")
    print("\n  AXIS 1 & 2 — PREDICTIVE ENTROPY & TWO-PART MDL:")
    print(f"  {'Model':24s} | {'OOS b/B':>7s} | {'BytePPL':>7s} | {'Theory bits':>11s} | {'Total MDL':>11s} | {'MDL vs Uni':>10s}")
    print("  " + "-" * 85)

    uni_mdl = uni_m.train_total_mdl_bits
    # Print gzip row first alongside unigram
    for m in scored_models:
        oos = m.score_bytes_bits(corpus.test_bytes) / max(len(corpus.test_bytes), 1)
        coh = evaluate_coherence_and_calibration(m, suite)
        smps = m.sample_passages(n_samples, seed=101) if m is not uni_m else []
        fid = evaluate_generative_fidelity(smps, corpus.train_stories, corpus.test_stories) if smps else None
        results[m.name] = {
            "oos_bpb": round(oos, 4),
            "byte_ppl": round(2.0 ** oos, 3),
            "theory_bits": round(m.theory_bits, 1),
            "total_mdl_bits": round(m.train_total_mdl_bits, 1),
            "fidelity": asdict(fid) if fid is not None else None,
            "coherence": asdict(coh),
            "sample_excerpts": [s[:420] for s in smps[:2]],
        }
        print(
            f"  {m.name:24s} | {oos:7.4f} | {2.0**oos:7.2f} | {m.theory_bits:11,.1f} | "
            f"{m.train_total_mdl_bits:11,.1f} | {m.train_total_mdl_bits / max(uni_mdl, 1.0):9.2f}x"
        )
        if m is uni_m:
            print(
                f"  {gz_m.name:24s} | {gz_m.oos_bits_per_byte:7.4f} | {2.0**gz_m.oos_bits_per_byte:7.2f} | "
                f"{'—':>11s} | {gz_m.total_two_part_mdl_bits:11,.1f} | {gz_m.total_two_part_mdl_bits / max(uni_mdl, 1.0):9.2f}x"
            )
            results[gz_m.name] = {
                "oos_bpb": round(gz_m.oos_bits_per_byte, 4),
                "byte_ppl": round(2.0 ** gz_m.oos_bits_per_byte, 3),
                "theory_bits": None,
                "total_mdl_bits": round(gz_m.total_two_part_mdl_bits, 1),
            }

    print("\n  AXIS 3 — FREE-RUNNING GENERATIVE FIDELITY (STATISTICAL & HELLINGER TURING TEST, N=80):")
    print(f"  {'Model':24s} | {'RealW%':>6s} | {'dH1':>5s} | {'dH2':>5s} | {'dH3':>5s} | {'dHlen':>5s} | {'Struct%':>7s} | {'Nov4g%':>6s} | {'NovS%':>6s}")
    print("  " + "-" * 94)
    print(
        f"  {'[Held-out Test Ceiling]':24s} | {100*test_oracle_fid.real_word_rate:5.1f}% | "
        f"{test_oracle_fid.hellinger_unigram:5.3f} | {test_oracle_fid.hellinger_bigram:5.3f} | "
        f"{test_oracle_fid.hellinger_trigram:5.3f} | {test_oracle_fid.hellinger_sent_len:5.3f} | "
        f"{100*test_oracle_fid.surface_structure_rate:6.1f}% | {100*test_oracle_fid.novel_4gram_rate:5.1f}% | "
        f"{100*test_oracle_fid.novel_sentence_rate:5.1f}%"
    )
    for m in [ng_m, gpt_m, toi_obs]:
        f = results[m.name]["fidelity"]
        print(
            f"  {m.name:24s} | {100*f['real_word_rate']:5.1f}% | {f['hellinger_unigram']:5.3f} | "
            f"{f['hellinger_bigram']:5.3f} | {f['hellinger_trigram']:5.3f} | {f['hellinger_sent_len']:5.3f} | "
            f"{100*f['surface_structure_rate']:6.1f}% | {100*f['novel_4gram_rate']:5.1f}% | "
            f"{100*f['novel_sentence_rate']:5.1f}%"
        )

    print("\n  AXIS 4 & 5 — OBJECTIVE MINIMAL-PAIR COHERENCE (PMI-NORMALIZED) & OOD CALIBRATION:")
    print(f"  {'Model':24s} | {'Syn%':>6s} | {'EntPMI%':>7s} | {'dEnt(b)':>7s} | {'DiscPMI%':>8s} | {'dDisc(b)':>8s} | {'OOD_Shuf':>8s} | {'OOD_Nois':>8s}")
    print("  " + "-" * 96)
    for m in scored_models:
        c = results[m.name]["coherence"]
        print(
            f"  {m.name:24s} | {100*c['syntax_acc']:5.1f}% | {100*c['entity_coh_pmi_acc']:6.1f}% | "
            f"{c['entity_pmi_delta_bits']:+7.2f} | {100*c['discourse_pmi_acc']:7.1f}% | "
            f"{c['discourse_pmi_delta_bits']:+8.2f} | {c['ood_shuffle_auroc']:8.3f} | {c['ood_noise_auroc']:8.3f}"
        )

    print("\n  UN-CHERRY-PICKED SIDE-BY-SIDE FREE-RUNNING SAMPLE #1:")
    print(f"  [{gpt_m.name}]:\n    " + results[gpt_m.name]["sample_excerpts"][0].replace("\n", "\n    "))
    print(f"  [{toi_obs.name}]:\n    " + results[toi_obs.name]["sample_excerpts"][0].replace("\n", "\n    "))

    return {
        "corpus": {
            "name": corpus.name,
            "train_bytes": len(corpus.train_bytes),
            "test_bytes": len(corpus.test_bytes),
            "n_train_stories": len(corpus.train_stories),
            "n_test_stories": len(corpus.test_stories),
            "test_ceiling_fidelity": asdict(test_oracle_fid),
        },
        "models": results,
        "toi_theory_summary": toi_obs.inspect_polysemy_and_states(top_k_states=8, top_words=7),
        "toi_observer_obj": toi_obs,
        "suite_obj": suite,
    }


def main() -> None:
    t_all = time.time()
    report: dict = {}

    aesop = load_aesops_fables_corpus(train_frac=0.80, seed=42)
    noisy = make_noisy_narrative_corpus(n_train_stories=260, n_test_stories=65, noise_rate=0.03, seed=42)

    # =========================================================================
    # PART 1: REAL HUMAN-WRITTEN PUBLIC-DOMAIN PROSE (AESOP'S FABLES)
    # =========================================================================
    res_aesop = _evaluate_corpus_head_to_head(aesop, n_samples=80, gpt_steps=2500, seed=42)
    toi_aesop = res_aesop.pop("toi_observer_obj")
    suite_aesop = res_aesop.pop("suite_obj")
    report["part1_aesops_fables"] = res_aesop

    # =========================================================================
    # PART 2: CONTROLLED NOISY & POLYSEMOUS NARRATIVE BRIDGE (3% TYPOS)
    # =========================================================================
    res_noisy = _evaluate_corpus_head_to_head(noisy, n_samples=80, gpt_steps=2500, seed=42)
    toi_noisy = res_noisy.pop("toi_observer_obj")
    suite_noisy = res_noisy.pop("suite_obj")
    report["part2_noisy_narrative"] = res_noisy

    # =========================================================================
    # PART 3: LOW-DATA SAMPLE-EFFICIENCY LEARNING CURVE ON AESOP'S FABLES
    # =========================================================================
    print("\n" + "=" * 116)
    print("PART 3: LOW-DATA SAMPLE-EFFICIENCY LEARNING CURVE ON AESOP'S FABLES (25% -> 50% -> 100% Train Stories)")
    print("=" * 116)
    print(f"  {'Train Fraction':16s} | {'TOI OOS':>8s} | {'GPT OOS':>8s} | {'5g OOS':>8s} | {'TOI MDL':>10s} | {'GPT MDL':>10s} | {'TOI Ent%':>8s} | {'GPT Ent%':>8s}")
    print("  " + "-" * 96)
    lc_rows = []
    for frac in (0.25, 0.50, 1.00):
        k_st = max(20, int(round(frac * len(aesop.train_stories))))
        sub_tr = ("\n\n".join(aesop.train_stories[:k_st]) + "\n\n").encode("ascii")
        if frac < 1.0:
            t_o = evolve_soft_prose_observer(sub_tr, seed=42)
            g_o = GPTNanoProseBaseline(sub_tr, block_size=384, d_model=64, n_head=4, n_layer=3, train_steps=1800, seed=42)
            n_o = ByteNgramProseBaseline(sub_tr, order=5)
            t_oos = t_o.score_bytes_bits(aesop.test_bytes) / len(aesop.test_bytes)
            g_oos = g_o.score_bytes_bits(aesop.test_bytes) / len(aesop.test_bytes)
            n_oos = n_o.score_bytes_bits(aesop.test_bytes) / len(aesop.test_bytes)
            t_ent = evaluate_coherence_and_calibration(t_o, suite_aesop).entity_coh_pmi_acc
            g_ent = evaluate_coherence_and_calibration(g_o, suite_aesop).entity_coh_pmi_acc
            t_mdl, g_mdl = t_o.train_total_mdl_bits, g_o.train_total_mdl_bits
        else:
            t_oos = res_aesop["models"][toi_aesop.name]["oos_bpb"]
            g_name = [k for k in res_aesop["models"] if k.startswith("GPT_nano")][0]
            g_oos = res_aesop["models"][g_name]["oos_bpb"]
            n_oos = res_aesop["models"]["Byte_5gram_LM"]["oos_bpb"]
            t_ent = res_aesop["models"][toi_aesop.name]["coherence"]["entity_coh_pmi_acc"]
            g_ent = res_aesop["models"][g_name]["coherence"]["entity_coh_pmi_acc"]
            t_mdl = res_aesop["models"][toi_aesop.name]["total_mdl_bits"]
            g_mdl = res_aesop["models"][g_name]["total_mdl_bits"]
        label = f"{int(100*frac)}% ({len(sub_tr)//1000} KB)"
        print(f"  {label:16s} | {t_oos:8.4f} | {g_oos:8.4f} | {n_oos:8.4f} | {t_mdl:10,.0f} | {g_mdl:10,.0f} | {100*t_ent:7.1f}% | {100*g_ent:7.1f}%")
        lc_rows.append({
            "frac": frac, "train_bytes": len(sub_tr),
            "toi_oos": round(t_oos, 4), "gpt_oos": round(g_oos, 4), "ngram5_oos": round(n_oos, 4),
            "toi_mdl": round(t_mdl, 1), "gpt_mdl": round(g_mdl, 1),
            "toi_ent_pmi": round(t_ent, 4), "gpt_ent_pmi": round(g_ent, 4),
        })
    report["part3_learning_curve_aesop"] = lc_rows

    # =========================================================================
    # PART 4: ANTI-HALLUCINATION NULL CONTROL (`RandomASCII_Null`)
    # =========================================================================
    print("\n" + "=" * 116)
    print("PART 4: ANTI-HALLUCINATION NULL CONTROL (RandomASCII_Null, uniform 32-char ASCII, true h = 5.0000 b/B)")
    print("=" * 116)
    null_c = make_random_ascii_null(n_train=30000, n_test=10000, seed=42)
    toi_null = evolve_soft_prose_observer(null_c.train_bytes, seed=42)
    null_oos = toi_null.score_bytes_bits(null_c.test_bytes) / len(null_c.test_bytes)
    n_hctx = toi_null.lex_bdry_tree.num_higher_contexts + toi_null.lex_cont_tree.num_higher_contexts
    print(
        f"  Minted merges: {len(toi_null.vocab.merges)} | HMM states K={toi_null.hmm.K} | "
        f"Higher-order contexts: {n_hctx} | Theory bits: {toi_null.theory_bits:.1f} | OOS={null_oos:.4f} b/B"
    )
    report["part4_random_null"] = {
        "n_merges": len(toi_null.vocab.merges),
        "hmm_k": toi_null.hmm.K,
        "higher_order_contexts": n_hctx,
        "theory_bits": round(toi_null.theory_bits, 1),
        "oos_bpb": round(null_oos, 4),
    }

    # =========================================================================
    # PART 5: RANDOM BIJECTIVE ASCII CIPHER-INVARIANCE PROOF (AXIS 6)
    # =========================================================================
    print("\n" + "=" * 116)
    print("PART 5: RANDOM BIJECTIVE ASCII CIPHER-INVARIANCE PROOF (Proving 0% English/ASCII Hardcoding!)")
    print("=" * 116)
    cipher_res = {}
    for key, corpus, plain_obs, plain_suite, c_seed in [
        ("aesop", aesop, toi_aesop, suite_aesop, 777),
        ("noisy", noisy, toi_noisy, suite_noisy, 888),
    ]:
        all_b = corpus.train_bytes + corpus.test_bytes
        c_all, fwd, _ = apply_random_ascii_cipher(all_b, seed=c_seed)
        c_tr = c_all[: len(corpus.train_bytes)]
        c_te = c_all[len(corpus.train_bytes) :]
        c_obs = evolve_soft_prose_observer(c_tr, seed=42)
        c_oos = c_obs.score_bytes_bits(c_te) / len(c_te)
        p_oos = plain_obs.score_bytes_bits(corpus.test_bytes) / len(corpus.test_bytes)
        c_suite = apply_cipher_to_suite(plain_suite, fwd)
        c_coh = evaluate_coherence_and_calibration(c_obs, c_suite)
        p_coh = evaluate_coherence_and_calibration(plain_obs, plain_suite)
        print(
            f"  Ciphered {corpus.name:26s} | OOS={c_oos:.4f} (plain {p_oos:.4f}) | "
            f"Syn={100*c_coh.syntax_acc:.1f}% ({100*p_coh.syntax_acc:.1f}%) | "
            f"EntPMI={100*c_coh.entity_coh_pmi_acc:.1f}% ({100*p_coh.entity_coh_pmi_acc:.1f}%) | "
            f"DiscPMI={100*c_coh.discourse_pmi_acc:.1f}% ({100*p_coh.discourse_pmi_acc:.1f}%)"
        )
        cipher_res[key] = {
            "plain_oos": round(p_oos, 4),
            "cipher_oos": round(c_oos, 4),
            "plain_coherence": asdict(p_coh),
            "cipher_coherence": asdict(c_coh),
        }
    report["part5_cipher_invariance"] = cipher_res

    out_path = Path(__file__).resolve().parent / "prose_genesis_results.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full Phase 3 6-Axis ledger to {out_path} in {time.time() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
