"""Strict Verification Suite for Phase 11 Route A (`observer_genesis/hybrid_lookup.py`).

Checks:
  1. Exhaustive numerical Kraft identity (`max |sum_{w,m} q(w, m) - 1.0| < 1e-13`)
     INCLUDING empty-word consecutive marks (`. `, `..`, `  `) across ALL three observer
     types: single-match lookup, multi-match TOI (nu=1/2) Droplet lookup, and recency cache.
  2. Exact lossless byte/chunk accounting on real Aesop's Fables (zero skipped bytes).
  3. Strengthened strict causality torture test: mutates `w[t:]` to BOTH random IN-VOCAB
     word IDs and OOV IDs, randomizes `bits[t:]` (slow-model surprise), and randomizes
     `mark_val[t:]` — verifies 0 changes across every observer family & causal context!
  4. `RandomBits` anti-hallucination null control (0 observers selected).
"""
from __future__ import annotations

import itertools
import math
import numpy as np

from observer_genesis import hybrid_lookup as H
from observer_genesis.infovol import choose_clock, chunk_values
from observer_genesis.prose_corpora import load_aesops_fables_corpus, make_long_chapter_memory_corpus


def test_1_exact_kraft_with_consecutive_marks() -> None:
    # Tiny alphabet: non-marks = {1:'a', 2:'b'}, marks = {3:'.', 4:' '}
    # Deliberately give marks huge probability (P(mark) = 0.55) so consecutive marks occur constantly!
    p_char = {1: 0.25, 2: 0.20, 3: 0.20, 4: 0.35}
    marks = [3, 4]
    p_mark_sum = p_char[3] + p_char[4]
    p_nonmark_sum = p_char[1] + p_char[2]

    # Build a sequence with repeated words AND consecutive marks (". ", "  ", "..")
    seq = np.array([1, 2, 4, 2, 1, 3, 4, 1, 2, 4, 1, 1, 4, 1, 2, 3, 4, 2, 1, 4, 4, 1, 2, 4], dtype=np.int64)
    costs = np.array([-math.log2(p_char[int(c)]) for c in seq], dtype=np.float64)
    ids = {b"": H.EMPTY_ID}
    T = H.FullText(seq, costs, marks, ids, allow_new_ids=True)
    assert T.n > 0 and (T.w == H.EMPTY_ID).any(), "Test sequence must include consecutive marks!"

    # Test single-match, multi-match TOI Droplet (nu=1/2), and doc recency cache
    observers = [
        (("back", 1, 0), 1, ("at", 1, 0)),
        (("back", 1, 0), ("toi", 1.5), ("at", 1, 0)),
        (("doc_cache",), ("cache", 0.05), ("self",)),
    ]
    kmap, m_probs = T.marks
    # Enumerate ALL strings w in {1, 2}^L up to L=10 (INCLUDING empty string L=0!) + exact tail > 10
    L_max = 10
    tail_nonmark_mass = p_nonmark_sum ** (L_max + 1)  # sum_{|w| > L_max, m in M} p_base(w, m)
    max_err = 0.0
    checked = 0
    for obs in observers:
        for t in range(T.n):
            dist = H.compute_proposal_distributions_at(T, obs, t)
            if dist is None:
                continue
            # Verify proposal distribution itself sums to 1 and puts 0 on EMPTY_ID
            assert H.EMPTY_ID not in dist
            assert abs(sum(dist.values()) - 1.0) < 1e-14
            # Check mixture q_t(w, m) = (1 - l)*p_base(w, m) + l * r_t(w) * pm(m) for arbitrary l in (0, 1)
            for lam in (0.15, 0.50, 0.92):
                total_q = 0.0
                # Exact enumeration for |w| = 0 .. L_max
                for L in range(L_max + 1):
                    for tup in itertools.product((1, 2), repeat=L):
                        p_w = 1.0
                        for ch in tup:
                            p_w *= p_char[ch]
                        key = np.array(tup, dtype=np.int64).tobytes() if L > 0 else b""
                        wid = ids.get(key, -999)
                        r_w = dist.get(wid, 0.0) if wid != H.EMPTY_ID else 0.0
                        for m in marks:
                            p_wm = p_w * p_char[m]
                            pm_m = float(m_probs[kmap[m]])
                            total_q += (1.0 - lam) * p_wm + lam * r_w * pm_m
                # Add exact analytical tail for |w| > L_max (all outside finite observed words -> r_w = 0)
                total_q += (1.0 - lam) * tail_nonmark_mass
                err = abs(total_q - 1.0)
                max_err = max(max_err, err)
                checked += 1

    assert checked >= 30 and max_err < 1e-13, f"Kraft violation! max_err={max_err:.3e}"
    print(f"[PASS 1/4] Exact Kraft identity (incl. consecutive marks): {checked} checks, max |sum q - 1| = {max_err:.3e}")


def test_2_exact_lossless_byte_accounting() -> None:
    aesop = load_aesops_fables_corpus(seed=42)
    b = aesop.train_bytes[:60_000]
    v = np.frombuffer(b, dtype=np.uint8).astype(np.int64)
    rng = np.random.default_rng(7)
    costs = rng.uniform(0.5, 6.0, size=len(v))
    marks = sorted(set(ord(ch) for ch in "\n \"(,.:;"))
    ids = {b"": H.EMPTY_ID}
    T = H.FullText(v, costs, marks, ids, allow_new_ids=True)
    n_empty = int(np.sum(T.w == H.EMPTY_ID))
    covered = int(np.sum(T.end - T.start + 1))
    assert n_empty > 500, "Aesop should contain many consecutive marks"
    assert covered + T.tail_len == len(v), f"Byte leak! {covered}+{T.tail_len} != {len(v)}"
    assert abs(float(T.bits.sum()) + T.tail_bits - float(costs.sum())) < 1e-8
    print(f"[PASS 2/4] Exact lossless byte accounting on Aesop: {len(v):,} B covered ({n_empty:,} consecutive marks kept), |bit diff| < 1e-8")


def test_3_strengthened_causality_torture() -> None:
    tr = make_long_chapter_memory_corpus(n_train_chapters=24, n_test_known=4, n_test_oov=4, seed=7).train_bytes
    te = make_long_chapter_memory_corpus(n_train_chapters=8, n_test_known=16, n_test_oov=16, seed=8).test_stories
    marks = [10, 32, 34, 44, 46, 63]  # Includes punctuation so consecutive marks (". ", ", ", ' "') occur!
    v_tr = np.frombuffer(tr, dtype=np.uint8).astype(np.int64)
    rng = np.random.default_rng(123)
    ids = {b"": H.EMPTY_ID}
    T0 = H.FullText(v_tr, rng.uniform(0.5, 8.0, size=len(v_tr)), marks, ids, allow_new_ids=True)
    kd = H.HellingerKinds(T0, K=8)

    items = [np.frombuffer((s + "\n").encode("ascii"), dtype=np.uint8).astype(np.int64) for s in te]
    x = np.concatenate(items)
    it = np.repeat(np.arange(len(items), dtype=np.int64), [len(i) for i in items])
    base_costs = rng.uniform(0.5, 8.0, size=len(x))
    T = H.FullText(x, base_costs, marks, ids, item=it, pm=T0.marks, allow_new_ids=False)
    T.set_kinds(*kd.label(T))
    seen = ({}, {})
    c1_base, c2_base = H._causal_contexts(T, seen, allow_new=True)

    # Test representative observers covering EVERY question/match/reading family including multi_toi & doc_cache
    F = H.build_family("hybrid_toi", kd.K) + H.build_family("recency_cache", 0)
    # Subsample 250 diverse observers covering all types cleanly & fast
    by_type = {}
    for f in F:
        key = (f[0][0], f[1][0] if isinstance(f[1], tuple) else f[1], f[2][0])
        by_type.setdefault(key, []).append(f)
    F_test = []
    for lst in by_type.values():
        F_test.extend(lst[:12])

    # Snapshot distributions & contexts at 80 random test places (mixing normal words AND empty consecutive-mark slots!)
    g = np.random.default_rng(2026)
    places = []
    for i in range(len(items)):
        m = np.flatnonzero(T.item == i)
        places.extend(g.choice(m[3:-2], size=2, replace=False).tolist())
    # Record baseline proposal dicts & causal contexts
    base_dists = [[H.compute_proposal_distributions_at(T, f, t) for f in F_test] for t in places]

    # Mutate EACH chosen place t AND ALL LATER TOKENS in its item:
    #   - random IN-VOCAB word IDs (0..kd.V-1) half the time, OOV IDs half the time!
    #   - random slow-model bit costs!
    #   - random ending mark values!
    bad_dist = 0
    bad_ctx = 0
    checked = 0
    w_orig = T.w.copy()
    bits_orig = T.bits.copy()
    mark_orig = T.mark_val.copy()

    for idx_p, t in enumerate(places):
        item_id = T.item[t]
        item_end = int(np.flatnonzero(T.item == item_id)[-1]) + 1
        span = item_end - t
        # Alternate IN-VOCAB mutations vs OOV mutations (including flipping to EMPTY_ID or non-empty!)
        if idx_p % 2 == 0:
            T.w[t:item_end] = g.integers(1, max(2, kd.V), size=span)
        else:
            T.w[t:item_end] = 10**6 + g.integers(0, 50, size=span)
        T.bits[t:item_end] = g.uniform(0.1, 25.0, size=span)
        T.mark_val[t:item_end] = g.choice(marks, size=span)

        # Rebuild all derived non-empty structures exactly as FullText.__init__ does
        ne_mask = T.w > H.EMPTY_ID
        T.ne_pos = np.flatnonzero(ne_mask).astype(np.int64)
        T.ne_w = T.w[ne_mask]
        T.ne_bits = T.bits[ne_mask]
        T.ne_item = T.item[ne_mask]
        T.ne_n = len(T.ne_w)
        T.ne_first = np.r_[True, T.ne_item[1:] != T.ne_item[:-1]]
        T.ne_lo = np.maximum.accumulate(np.where(T.ne_first, np.arange(T.ne_n), 0))
        ne_id_at = np.full(T.n, -1, dtype=np.int64)
        ne_id_at[T.ne_pos] = np.arange(T.ne_n, dtype=np.int64)
        cur = -1
        for pos_i in range(T.n):
            if T.first[pos_i]:
                cur = -1
            T.last_ne_before[pos_i] = cur
            if ne_id_at[pos_i] >= 0:
                cur = int(ne_id_at[pos_i])
        T._rebuild_ne_prev()
        T.set_kinds(*kd.label(T))
        c1_new, c2_new = H._causal_contexts(T, seen, allow_new=False)
        if c1_new[t] != c1_base[t] or c2_new[t] != c2_base[t]:
            bad_ctx += 1
        for j_f, f in enumerate(F_test):
            d_new = H.compute_proposal_distributions_at(T, f, t)
            d_old = base_dists[idx_p][j_f]
            if d_new != d_old:
                bad_dist += 1
            checked += 1

        # Restore
        T.w[:] = w_orig
        T.bits[:] = bits_orig
        T.mark_val[:] = mark_orig

    assert bad_ctx == 0 and bad_dist == 0, f"CAUSALITY LEAK! bad_ctx={bad_ctx}, bad_dist={bad_dist}"
    print(f"[PASS 3/4] Strengthened causality torture test (in-vocab + OOV + bits + marks): {checked:,} observer checks + {len(places)} contexts, 0 leaks!")


def test_4_random_bits_null() -> None:
    rng = np.random.default_rng(42)
    bits = rng.integers(0, 2, size=120_000, dtype=np.uint8)
    n, phase, _ = choose_clock(bits, sizes=range(1, 13))
    v = chunk_values(bits, n, phase)
    cut = int(0.6 * len(v))
    layer = H.HybridLookupLayer(v[:cut], v[cut:], np.ones(len(v) - cut, np.float64), arm="hybrid_toi")
    assert n == 1 and len(layer.chosen) == 0, f"Hallucinated on RandomBits! n={n}, chosen={layer.chosen}"
    print(f"[PASS 4/4] RandomBits anti-hallucination null control: n={n}, structured={layer.structured}, chosen=0 observers")


def test_5_c_vs_python_multi_toi_equivalence() -> None:
    tr = make_long_chapter_memory_corpus(n_train_chapters=12, n_test_known=4, n_test_oov=4, seed=7).train_bytes
    marks = [10, 32, 44, 46]
    v = np.frombuffer(tr[:15_000], dtype=np.uint8).astype(np.int64)
    rng = np.random.default_rng(9)
    ids = {b"": H.EMPTY_ID}
    T = H.FullText(v, rng.uniform(0.5, 8.0, size=len(v)), marks, ids, allow_new_ids=True)
    kd = H.HellingerKinds(T, K=8)
    T.set_kinds(*kd.label(T))
    obs = [
        (("back", 1, 0), ("toi", 1.5), ("at", 1, 0)),
        (("back", 3, 0), ("toi", 1.5), ("at", -2, 0)),
        (("kind", 0, 0), ("toi", 1.5), ("next", 1, 0)),
        (("kind", 2, 1), ("toi", 1.5), ("next", 3, 1)),
        (("afterkind", 1, 0), ("toi", 1.5), ("prev", 0, 0)),
    ]
    c_out = H.compute_hit_probs(T, obs)
    max_diff = 0.0
    for i, (q, h, vspec) in enumerate(obs):
        q_idx = H._eval_question(T, q)
        py_out = H._eval_multi_toi(T, q_idx, float(h[1]), vspec)
        max_diff = max(max_diff, float(np.max(np.abs(c_out[i] - py_out))))
    assert max_diff < 1e-13, f"C vs Python multi_toi mismatch: {max_diff:.3e}"
    print(f"[PASS 5/5] OpenMP C vs Python multi_toi equivalence: max |diff| = {max_diff:.3e}")


if __name__ == "__main__":
    test_1_exact_kraft_with_consecutive_marks()
    test_2_exact_lossless_byte_accounting()
    test_3_strengthened_causality_torture()
    test_4_random_bits_null()
    test_5_c_vs_python_multi_toi_equivalence()
    print("ALL 5/5 HYBRID LOOKUP VERIFICATION CHECKS PASSED!")
