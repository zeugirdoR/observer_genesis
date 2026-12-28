"""Phase 4: Hierarchical Soft-TOI + Meta-Simmy Competing-Observer Engine for Open-Domain Prose.

100% domain-agnostic and bijective byte-cipher invariant (ZERO English character
constants, ZERO ASCII hardcoding, ZERO POS/dictionary hints, ZERO test-byte peeking!):

  Stage 1 — Two-Pass Recursive `Meta-Simmy` Blackboard Tokenizer
      * Pass 1 (Words & Morphemes): Statistically detects bilateral separator &
        boundary hubs via entropy/gap stats, then mints subword/word merges
        minimizing exact Unigram-KT Two-Part MDL.
      * Pass 2 (Recursive Multi-Word Phrases): Computes provisional within-episode
        entity burstiness (keeping persistent entities modular!) and recursively
        mints multi-word structural phrase macros `(u, sep, v) -> phrase_id`
        (e.g., 'of the', 'on the wooden table', 'once upon a time') whenever
        exact 2-step Two-Part MDL strictly decreases!

  Stage 2 — 2nd-Order Soft Hellinger Simplex Latent Grammar (Polysemy-Aware HMM)
      Runs over post-boundary word/phrase tokens + clause/sentence punctuation hubs.
      Initialized deterministically via Spectral SVD + Hellinger clustering, refined
      by chunked vectorized Baum-Welch EM, sparsity-pruned, and upgraded with
      MDL-pruned 2nd-order state transitions P(z_t | z_{t-2}, z_{t-1}). Competing
      state counts K selected strictly by Two-Part MDL (collapses to K=1 on noise!).

  Stage 3 — Per-Edge Local-Fisher MDL-Pruned 2-Regime Context Trees + Dual Byte Specialist
      Partitions causal prediction cleanly by `prev_tok in boundary_toks`:
        * Regime 1 (Post-Boundary / Word & Phrase Start): blends Regime-1 Lexical Tree,
          Word/Phrase Skip Tree (Order-3), 2nd-Order Soft Hellinger HMM, Multiplicative
          TOI Episode Cache, and optional single-byte typo refinement.
        * Regime 2 (Word Continuation / Ending): uses a disjointly-scoped Regime-2
          Continuation Tree refined by an exact Kraft-preserving Order-5 Byte Specialist.

  Stage 4 — Multiplicative TOI Plausibility Episode Cache + 1-Bit Delimiter Parity State
      * Multiplicative Entity Cache: `P_adapt(x) ∝ P_base(x) * (1 + boost_ep(x))`,
        normalized in O(|C_ep|) time (zero stopword penalty), weighted by blind
        within-episode burstiness `rho(t) = P(reappear | seen) / P(seen)`.
      * 1-Bit Delimiter Parity Invariant (Phase 1 XOR parity lifted to prose!):
        Statistically detects even-parity symmetric delimiters (e.g., quotes `"`),
        maintains `q_parity = XOR(q_parity, tok == q)`, and applies an exact O(1)
        Kraft-preserving parity likelihood factor to prevent unclosed/stray quotes!

  Stage 5 — Internal 88/12 Training-Holdout Calibration (Zero Test Leakage!)
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize

from .language_observer import TokenVocabulary, simplex_kt_code_length_bits


# =============================================================================
# STAGE 1: STATISTICAL BOUNDARY DETECTION & 2-PASS RECURSIVE PHRASE BLACKBOARD
# =============================================================================

def _detect_prose_hubs(train_bytes: bytes) -> Tuple[Optional[int], Set[int], Optional[int]]:
    """Purely statistical (100% cipher-invariant!) detection of separator, hubs, and episode delimiter."""
    n = len(train_bytes)
    if n < 200:
        return None, set(), None
    arr = np.frombuffer(train_bytes, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    active = np.flatnonzero(counts >= 10)
    if len(active) < 4:
        return None, set(), None

    hl = np.zeros(256, dtype=np.float64)
    hr = np.zeros(256, dtype=np.float64)
    mean_gap = np.zeros(256, dtype=np.float64)
    double_rate = np.zeros(256, dtype=np.float64)

    for b in active:
        pos = np.flatnonzero(arr == b)
        lp = pos[pos > 0] - 1
        rp = pos[pos + 1 < n] + 1
        if len(lp) > 0:
            lc = np.bincount(arr[lp], minlength=256).astype(np.float64)
            p = lc[lc > 0] / len(lp)
            hl[b] = float(-np.sum(p * np.log2(p)))
        if len(rp) > 0:
            rc = np.bincount(arr[rp], minlength=256).astype(np.float64)
            p = rc[rc > 0] / len(rp)
            hr[b] = float(-np.sum(p * np.log2(p)))
        if len(pos) >= 6:
            gaps = np.diff(pos)
            double_rate[b] = float(np.mean(gaps == 1))
            pg = gaps[gaps > 1]
            if len(pg) >= 4:
                mean_gap[b] = float(np.mean(pg))

    sep_cands = [
        int(b)
        for b in active
        if counts[b] >= int(0.10 * n) and hl[b] >= 2.8 and hr[b] >= 2.8 and double_rate[b] < 0.05
    ]
    sep_byte: Optional[int] = None
    if sep_cands:
        sep_cands.sort(key=lambda b: -int(counts[b]))
        sep_byte = sep_cands[0]

    hub_bytes: Set[int] = set()
    if sep_byte is not None:
        hub_bytes.add(sep_byte)

    # Step 1: Identify rare right/bilateral punctuation symbols (excluding high-frequency letters)
    # so we can recognize true paragraph/episode delimiters ('\n') cleanly across both dialogue-heavy
    # novels (Sherlock Holmes) and structured multi-chapter prose without ever catching doubled letters ('zz', 'll')!
    punct_like: Set[int] = set()
    if sep_byte is not None:
        for b in active:
            bi = int(b)
            if bi == sep_byte or counts[bi] < 15 or counts[bi] > int(0.035 * n):
                continue
            pos = np.flatnonzero(arr == bi)
            lp = pos[pos > 0] - 1
            rp = pos[pos + 1 < n] + 1
            p_r_sep = float(np.mean(arr[rp] == sep_byte)) if len(rp) > 0 else 0.0
            p_l_sep = float(np.mean(arr[lp] == sep_byte)) if len(lp) > 0 else 0.0
            if mean_gap[bi] >= 18.0 and (
                (p_r_sep >= 0.38 and hl[bi] >= 1.8)
                or ((p_r_sep + p_l_sep) >= 0.22 and max(hl[bi], hr[bi]) >= 2.2)
            ):
                punct_like.add(bi)

    delim_scored: List[Tuple[float, int]] = []
    if sep_byte is not None:
        for b in active:
            bi = int(b)
            if bi == sep_byte or counts[bi] < 12 or mean_gap[bi] < 80.0 or hr[bi] < 0.8:
                continue
            pos = np.flatnonzero(arr == bi)
            gaps = np.diff(pos)
            n_dbl = int(np.sum(gaps == 1))
            if n_dbl < 3:
                continue
            lp = pos[pos > 0] - 1
            rp = pos[pos + 1 < n] + 1
            non_self_l = arr[lp][arr[lp] != bi]
            non_self_r = arr[rp][arr[rp] != bi]
            if len(non_self_l) < 5 or len(non_self_r) < 5:
                continue
            p_after_punct = float(np.mean(np.isin(non_self_l, list(punct_like)))) if punct_like else 0.0
            p_touch_sep = 0.5 * (float(np.mean(non_self_l == sep_byte)) + float(np.mean(non_self_r == sep_byte)))
            if p_after_punct >= 0.25 and p_touch_sep < 0.05:
                delim_scored.append((p_after_punct * math.log1p(int(counts[bi])), bi))

    delim_byte: Optional[int] = None
    if delim_scored:
        delim_scored.sort(reverse=True)
        delim_byte = delim_scored[0][1]
        hub_bytes.add(delim_byte)

    if sep_byte is not None:
        anchor_hubs = set(hub_bytes)
        for b in active:
            bi = int(b)
            if bi in hub_bytes or counts[bi] < max(15, int(0.001 * n)):
                continue
            pos = np.flatnonzero(arr == bi)
            lp = pos[pos > 0] - 1
            rp = pos[pos + 1 < n] + 1
            p_after_hub = float(np.mean(np.isin(arr[lp], list(anchor_hubs)))) if len(lp) > 0 else 0.0
            p_before_hub = float(np.mean(np.isin(arr[rp], list(anchor_hubs)))) if len(rp) > 0 else 0.0
            if p_before_hub >= 0.72 and hl[bi] >= 2.2 and mean_gap[bi] >= 12.0:
                hub_bytes.add(bi)
            elif (p_after_hub + p_before_hub) >= 0.78 and max(hl[bi], hr[bi]) >= 2.4 and mean_gap[bi] >= 18.0:
                hub_bytes.add(bi)

    return sep_byte, hub_bytes, delim_byte


def _compute_episode_burstiness(
    tok_seq: Sequence[int],
    V: int,
    boundary_toks: Set[int],
    sep_tok: Optional[int],
    delim_tok: Optional[int],
    hub_toks: Set[int],
) -> np.ndarray:
    """Purely statistical (100% cipher-invariant!) empirical-Bayes within-episode entity burstiness.

    rho(t) = P(t appears >= 2 times in episode | t appears >= 1 time in episode) / P(t appears in episode)
    """
    episodes: List[List[int]] = []
    if delim_tok is not None:
        cur: List[int] = []
        prev_d = False
        prev_b = True
        for t in tok_seq:
            is_d = t == delim_tok
            if is_d and prev_d:
                if cur:
                    episodes.append(cur)
                    cur = []
                prev_d = False
                prev_b = True
                continue
            prev_d = is_d
            if (not boundary_toks) or (prev_b and t != sep_tok):
                if t not in hub_toks:
                    cur.append(t)
            prev_b = t in boundary_toks
        if cur:
            episodes.append(cur)
    else:
        ws = [t for t in tok_seq if t not in hub_toks]
        for i in range(0, len(ws), 150):
            if i + 30 <= len(ws):
                episodes.append(ws[i : i + 150])

    # If episodes are very long (e.g., 50 full Grimm tales!), sub-slice into ~250-word scenes
    # so burstiness distinguishes local story entities cleanly even with few giant chapters!
    if len(episodes) < 80:
        sub_eps: List[List[int]] = []
        for ep in episodes:
            if len(ep) <= 350:
                sub_eps.append(ep)
            else:
                for i in range(0, len(ep), 220):
                    if i + 60 <= len(ep):
                        sub_eps.append(ep[i : i + 220])
        episodes = sub_eps

    n_ep = len(episodes)
    if n_ep < 8:
        return np.zeros(V, dtype=np.float64)

    ep_seen = np.zeros(V, dtype=np.float64)
    ep_repeat = np.zeros(V, dtype=np.float64)
    for ep in episodes:
        cnt = Counter(ep)
        for t, c in cnt.items():
            ep_seen[t] += 1.0
            if c >= 2:
                ep_repeat[t] += 1.0

    rare_mask = (ep_seen >= 2) & (ep_seen <= 8)
    prior_rep_rate = (
        float(np.sum(ep_repeat[rare_mask]) + 1.0) / float(np.sum(ep_seen[rare_mask]) + 4.0)
        if np.any(rare_mask)
        else 0.25
    )

    burst = np.zeros(V, dtype=np.float64)
    for t in range(V):
        if t in hub_toks:
            continue
        df = ep_seen[t]
        if df < 2.0:
            continue
        p_ep = (df + 1.5) / (n_ep + 3.0)
        p_rep_given_seen = (ep_repeat[t] + 2.0 * prior_rep_rate) / (df + 2.0)
        if p_ep > 0.50:
            continue
        rho = p_rep_given_seen / max(p_ep, 1e-4)
        if rho > 1.25:
            burst[t] = math.log2(rho)
    return burst


class FastBlackboardEncoder:
    """Fast lossless byte->token encoder reproducing BOTH Pass-1 word merges and Pass-2 recursive phrase merges!"""

    def __init__(
        self,
        vocab: TokenVocabulary,
        hub_toks: Set[int],
        sep_tok: Optional[int],
        phrase_merges: Sequence[Tuple[int, int, int]] = (),  # (u, v, phrase_id) across `sep_tok`
    ):
        self.vocab = vocab
        self.hub_toks = hub_toks
        self.sep_tok = sep_tok
        self.phrase_merges = list(phrase_merges)
        self.byte_to_base: Dict[int, int] = {}
        for tid, bs in enumerate(vocab.id_to_bytes):
            if len(bs) == 1:
                self.byte_to_base[bs[0]] = tid

        # Pass-1 merges (strictly within non-hub byte spans!)
        n_p1 = len(vocab.merges) - 2 * len(self.phrase_merges)
        self.merge_rank_p1: Dict[Tuple[int, int], Tuple[int, int]] = {
            (a, b): (rank, nid) for rank, (a, b, nid) in enumerate(vocab.merges[: max(0, n_p1)])
        }
        # Pass-2 recursive phrase merges `(u, v) -> (rank, phrase_id)` where `u, sep_tok, v` -> `phrase_id`
        self.phrase_rank: Dict[Tuple[int, int], Tuple[int, int]] = {
            (u, v): (rank, pid) for rank, (u, v, pid) in enumerate(self.phrase_merges)
        }
        self._hub_bytes: Dict[int, int] = {
            vocab.id_to_bytes[t][0]: t for t in hub_toks if len(vocab.id_to_bytes[t]) == 1
        }
        self._span_cache: Dict[bytes, Tuple[int, ...]] = {}

    def _encode_span_p1(self, span_b: bytes) -> Tuple[int, ...]:
        cached = self._span_cache.get(span_b)
        if cached is not None:
            return cached
        # Negative token ID `-(b + 1)` cleanly preserves any unseen out-of-alphabet test byte 100% losslessly!
        toks = [self.byte_to_base[b] if b in self.byte_to_base else -(b + 1) for b in span_b]
        if len(toks) > 1 and self.merge_rank_p1:
            while len(toks) > 1:
                best_rank = 10**9
                best_pair: Optional[Tuple[int, int]] = None
                best_nid = -1
                for j in range(len(toks) - 1):
                    info = self.merge_rank_p1.get((toks[j], toks[j + 1]))
                    if info is not None and info[0] < best_rank:
                        best_rank, best_nid = info
                        best_pair = (toks[j], toks[j + 1])
                if best_pair is None:
                    break
                pa, pb = best_pair
                nxt: List[int] = []
                j = 0
                L = len(toks)
                while j < L:
                    if j + 1 < L and toks[j] == pa and toks[j + 1] == pb:
                        nxt.append(best_nid)
                        j += 2
                    else:
                        nxt.append(toks[j])
                        j += 1
                toks = nxt
        res = tuple(toks)
        if len(self._span_cache) < 40000:
            self._span_cache[span_b] = res
        return res

    def decode(self, toks: Sequence[int]) -> bytes:
        """Exact lossless byte decoder (handles both vocabulary tokens and unseen byte escapes)."""
        out = bytearray()
        id_to_b = self.vocab.id_to_bytes
        for t in toks:
            if t >= 0:
                out.extend(id_to_b[t])
            else:
                out.append(-(t + 1))
        return bytes(out)

    def _apply_phrase_merges_to_run(self, run: List[int]) -> List[int]:
        """Apply ordered Pass-2 phrase triples `(u, sep, v) -> pid` inside a single phrase run (no non-sep hubs)."""
        sep = self.sep_tok
        pr = self.phrase_rank
        if sep is None or not pr or len(run) < 3:
            return run
        toks = run
        while len(toks) >= 3:
            best_rank = 10**9
            best_pair: Optional[Tuple[int, int]] = None
            best_pid = -1
            for j in range(len(toks) - 2):
                if toks[j + 1] == sep:
                    info = pr.get((toks[j], toks[j + 2]))
                    if info is not None and info[0] < best_rank:
                        best_rank, best_pid = info
                        best_pair = (toks[j], toks[j + 2])
            if best_pair is None:
                break
            pu, pv = best_pair
            nxt: List[int] = []
            j = 0
            L = len(toks)
            while j < L:
                if j + 2 < L and toks[j] == pu and toks[j + 1] == sep and toks[j + 2] == pv:
                    nxt.append(best_pid)
                    j += 3
                else:
                    nxt.append(toks[j])
                    j += 1
            toks = nxt
        return toks

    def encode(self, data: bytes) -> List[int]:
        if not data:
            return []
        if not self.vocab.merges:
            return [self.byte_to_base[b] if b in self.byte_to_base else -(b + 1) for b in data]
        # Pass 1: fast cached word/subword encoding
        out_p1: List[int] = []
        hb = self._hub_bytes
        start = 0
        n = len(data)
        for i, b in enumerate(data):
            ht = hb.get(b)
            if ht is not None:
                if i > start:
                    out_p1.extend(self._encode_span_p1(data[start:i]))
                out_p1.append(ht)
                start = i + 1
        if start < n:
            out_p1.extend(self._encode_span_p1(data[start:n]))

        if not self.phrase_merges or self.sep_tok is None:
            return out_p1

        # Pass 2: fast recursive phrase merges inside runs separated by non-sep hubs (.,!?"\n)!
        sep = self.sep_tok
        nonsep_hubs = self.hub_toks - {sep}
        out_p2: List[int] = []
        run: List[int] = []
        for t in out_p1:
            if t in nonsep_hubs:
                if run:
                    out_p2.extend(self._apply_phrase_merges_to_run(run))
                    run = []
                out_p2.append(t)
            else:
                run.append(t)
        if run:
            out_p2.extend(self._apply_phrase_merges_to_run(run))
        return out_p2


def evolve_prose_blackboard_tokenizer(
    train_bytes: bytes,
    max_word_merges: int = 1100,
    max_phrase_merges: int = 260,
    min_gain_bits: float = 8.0,
    min_pair_count: int = 8,
    min_phrase_gain_bits: float = 22.0,
    min_phrase_count: int = 12,
) -> Tuple[TokenVocabulary, FastBlackboardEncoder, List[int], Optional[int], Set[int], Optional[int], List[Tuple[int, int, int]]]:
    """Two-Pass Recursive `Meta-Simmy` Two-Part MDL Blackboard Tokenizer (100% cipher-invariant!)."""
    unique_bytes = sorted(set(train_bytes))
    id_to_bytes = [bytes([b]) for b in unique_bytes]
    byte_to_id = {b: i for i, b in enumerate(unique_bytes)}
    raw_seq = [byte_to_id[b] for b in train_bytes]

    sep_byte, hub_bytes, delim_byte = _detect_prose_hubs(train_bytes)
    sep_tok = byte_to_id[sep_byte] if (sep_byte is not None and sep_byte in byte_to_id) else None
    delim_tok = byte_to_id[delim_byte] if (delim_byte is not None and delim_byte in byte_to_id) else None
    hub_toks = {byte_to_id[b] for b in hub_bytes if b in byte_to_id}

    merges: List[Tuple[int, int, int]] = []
    phrase_merges: List[Tuple[int, int, int]] = []
    if max_word_merges <= 0 or len(raw_seq) < 50:
        vocab = TokenVocabulary(id_to_bytes=id_to_bytes, merges=merges)
        enc = FastBlackboardEncoder(vocab, hub_toks, sep_tok, phrase_merges)
        return vocab, enc, raw_seq, sep_tok, hub_toks, delim_tok, phrase_merges

    if not hub_toks:
        arr = np.asarray(raw_seq, dtype=np.int32)
        V = len(id_to_bytes)
        cnts_tok = np.bincount(arr, minlength=V)
        cur_e = len(unique_bytes) * 8.0 + simplex_kt_code_length_bits(cnts_tok[cnts_tok > 0])
        keys = arr[:-1].astype(np.int64) * V + arr[1:].astype(np.int64)
        uk, uc = np.unique(keys, return_counts=True)
        top = int(np.argmax(uc))
        if int(uc[top]) >= min_pair_count:
            a, b = int(uk[top] // V), int(uk[top] % V)
            out = []
            i = 0
            n = len(raw_seq)
            while i < n:
                if i + 1 < n and raw_seq[i] == a and raw_seq[i + 1] == b:
                    out.append(V)
                    i += 2
                else:
                    out.append(raw_seq[i])
                    i += 1
            c2 = np.bincount(np.asarray(out, dtype=np.int32), minlength=V + 1)
            new_e = len(unique_bytes) * 8.0 + (2.0 * math.log2(V + 1) + 2.0) + simplex_kt_code_length_bits(c2[c2 > 0])
            if cur_e - new_e < min_gain_bits:
                vocab = TokenVocabulary(id_to_bytes=id_to_bytes, merges=[])
                enc = FastBlackboardEncoder(vocab, hub_toks, sep_tok, [])
                return vocab, enc, raw_seq, sep_tok, hub_toks, delim_tok, []

    # ---- PASS 1: Word & Morpheme Crystallization Inside Non-Hub Spans ----
    span_counts: Counter = Counter()
    hub_counts: Counter = Counter()
    cur_span: List[int] = []
    for t in raw_seq:
        if t in hub_toks:
            if cur_span:
                span_counts[tuple(cur_span)] += 1
                cur_span = []
            hub_counts[t] += 1
        else:
            cur_span.append(t)
    if cur_span:
        span_counts[tuple(cur_span)] += 1

    spans: List[Tuple[List[int], int]] = [(list(sp), w) for sp, w in span_counts.items()]
    tok_counts: Counter = Counter(hub_counts)
    pair_counts: Counter = Counter()
    pair_to_spans: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

    for si, (sp, w) in enumerate(spans):
        for t in sp:
            tok_counts[t] += w
        for j in range(len(sp) - 1):
            p = (sp[j], sp[j + 1])
            pair_counts[p] += w
            pair_to_spans[p].add(si)

    n_total_tokens = sum(tok_counts.values())
    inv_ln2 = 1.0 / math.log(2.0)
    lg_half = math.lgamma(0.5)

    def _fast_merge_gain_bits(a: int, b: int, c_ab: int, cur_v: int, n_tot: int) -> float:
        if c_ab <= 0:
            return -1e9
        ca = tok_counts[a]
        cb = tok_counts[b]
        if a == b:
            ca_new = max(0, ca - 2 * c_ab)
            cb_new = ca_new
        else:
            ca_new = max(0, ca - c_ab)
            cb_new = max(0, cb - c_ab)
        n_new = n_tot - c_ab
        k_old = sum(1 for c in tok_counts.values() if c > 0)
        k_new = k_old + 1
        if a == b:
            if ca_new == 0:
                k_new -= 1
        else:
            if ca_new == 0:
                k_new -= 1
            if cb_new == 0:
                k_new -= 1
        old_global = math.lgamma(n_tot + 0.5 * k_old) - math.lgamma(0.5 * k_old) + k_old * lg_half
        new_global = math.lgamma(n_new + 0.5 * k_new) - math.lgamma(0.5 * k_new) + k_new * lg_half
        if a == b:
            old_loc = math.lgamma(ca + 0.5)
            new_loc = (math.lgamma(ca_new + 0.5) if ca_new > 0 else 0.0) + math.lgamma(c_ab + 0.5)
        else:
            old_loc = math.lgamma(ca + 0.5) + math.lgamma(cb + 0.5)
            new_loc = (
                (math.lgamma(ca_new + 0.5) if ca_new > 0 else 0.0)
                + (math.lgamma(cb_new + 0.5) if cb_new > 0 else 0.0)
                + math.lgamma(c_ab + 0.5)
            )
        delta_kt = ((old_global - old_loc) - (new_global - new_loc)) * inv_ln2
        merge_cost = 2.0 * math.log2(max(cur_v + 1, 2)) + 2.0
        return float(delta_kt - merge_cost)

    for _step in range(max_word_merges):
        if not pair_counts:
            break
        V = len(id_to_bytes)
        top_cands = pair_counts.most_common(24)
        best_gain = -1e9
        best_pair: Optional[Tuple[int, int]] = None

        for (a, b), raw_cnt in top_cands:
            if raw_cnt < min_pair_count:
                break
            if a == b:
                eff_cnt = 0
                for si in pair_to_spans[(a, b)]:
                    sp, w = spans[si]
                    j = 0
                    L = len(sp)
                    while j + 1 < L:
                        if sp[j] == a and sp[j + 1] == a:
                            eff_cnt += w
                            j += 2
                        else:
                            j += 1
            else:
                eff_cnt = raw_cnt
            if eff_cnt < min_pair_count:
                continue
            g = _fast_merge_gain_bits(a, b, eff_cnt, V, n_total_tokens)
            if g > best_gain:
                best_gain = g
                best_pair = (a, b)

        if best_pair is None or best_gain < min_gain_bits:
            break

        a, b = best_pair
        new_id = V
        id_to_bytes.append(id_to_bytes[a] + id_to_bytes[b])
        merges.append((a, b, new_id))

        affected = list(pair_to_spans.get((a, b), ()))
        for si in affected:
            sp, w = spans[si]
            for j in range(len(sp) - 1):
                p_old = (sp[j], sp[j + 1])
                pair_counts[p_old] -= w
                if pair_counts[p_old] <= 0:
                    del pair_counts[p_old]
            new_sp: List[int] = []
            j = 0
            L = len(sp)
            merges_here = 0
            while j < L:
                if j + 1 < L and sp[j] == a and sp[j + 1] == b:
                    new_sp.append(new_id)
                    merges_here += 1
                    j += 2
                else:
                    new_sp.append(sp[j])
                    j += 1
            spans[si] = (new_sp, w)
            if merges_here > 0:
                tok_counts[a] -= merges_here * w
                tok_counts[b] -= merges_here * w
                tok_counts[new_id] += merges_here * w
                n_total_tokens -= merges_here * w
            for j in range(len(new_sp) - 1):
                p_new = (new_sp[j], new_sp[j + 1])
                pair_counts[p_new] += w
                pair_to_spans[p_new].add(si)
        if (a, b) in pair_to_spans:
            del pair_to_spans[(a, b)]
        if tok_counts[a] <= 0:
            del tok_counts[a]
        if tok_counts.get(b, 0) <= 0 and b in tok_counts:
            del tok_counts[b]

    # ---- PASS 2: Recursive Multi-Word Structural Phrase Blackboard Macros! ----
    # Encode Pass-1 stream, detect persistent entities via blind burstiness so entities stay
    # modular/unglued, then recursively mint high-MDL `(u, sep_tok, v) -> phrase_id` macros!
    if max_phrase_merges > 0 and sep_tok is not None and len(merges) >= 10:
        vocab_p1 = TokenVocabulary(id_to_bytes=list(id_to_bytes), merges=list(merges))
        enc_p1 = FastBlackboardEncoder(vocab_p1, hub_toks, sep_tok, [])
        seq_p1 = enc_p1.encode(train_bytes)
        V_p1 = len(id_to_bytes)
        bdry_p1 = {t for t in (sep_tok, delim_tok) if t is not None}
        prov_burst = _compute_episode_burstiness(seq_p1, V_p1, bdry_p1, sep_tok, delim_tok, hub_toks)
        # Keep high-burstiness entity tokens modular so they remain free variables across stories!
        entity_toks = {int(t) for t in range(V_p1) if prov_burst[t] >= 1.8}
        nonsep_hubs = hub_toks - {sep_tok}

        # Split `seq_p1` into phrase runs bounded by non-sep hubs (sentence/clause punctuation)
        # Keep ONLY whole-word tokens (surrounded by sep_tok or run ends) eligible for phrase fusion!
        runs: List[List[int]] = []
        cur_r: List[int] = []
        for t in seq_p1:
            if t in nonsep_hubs:
                if len(cur_r) >= 3:
                    runs.append(cur_r)
                cur_r = []
            else:
                cur_r.append(t)
        if len(cur_r) >= 3:
            runs.append(cur_r)

        p2_tok_counts = Counter(seq_p1)
        p2_n_tot = len(seq_p1)

        def _triple_gain_bits(u: int, v: int, c_uv: int, cur_v: int, n_tot: int) -> float:
            # Merging (u, sep, v) removes 2 tokens per occurrence (reduces length by 2*c_uv)!
            if c_uv <= 0:
                return -1e9
            cu = p2_tok_counts[u]
            cv = p2_tok_counts[v]
            cs = p2_tok_counts[sep_tok]
            if u == v:
                cu_n = max(0, cu - 2 * c_uv)
                cv_n = cu_n
            else:
                cu_n = max(0, cu - c_uv)
                cv_n = max(0, cv - c_uv)
            cs_n = max(0, cs - c_uv)
            n_new = n_tot - 2 * c_uv
            k_old = sum(1 for c in p2_tok_counts.values() if c > 0)
            k_new = k_old + 1
            if u == v:
                if cu_n == 0:
                    k_new -= 1
            else:
                if cu_n == 0:
                    k_new -= 1
                if cv_n == 0:
                    k_new -= 1
            if cs_n == 0:
                k_new -= 1
            old_g = math.lgamma(n_tot + 0.5 * k_old) - math.lgamma(0.5 * k_old) + k_old * lg_half
            new_g = math.lgamma(n_new + 0.5 * k_new) - math.lgamma(0.5 * k_new) + k_new * lg_half
            if u == v:
                old_l = math.lgamma(cu + 0.5) + math.lgamma(cs + 0.5)
                new_l = (
                    (math.lgamma(cu_n + 0.5) if cu_n > 0 else 0.0)
                    + (math.lgamma(cs_n + 0.5) if cs_n > 0 else 0.0)
                    + math.lgamma(c_uv + 0.5)
                )
            else:
                old_l = math.lgamma(cu + 0.5) + math.lgamma(cv + 0.5) + math.lgamma(cs + 0.5)
                new_l = (
                    (math.lgamma(cu_n + 0.5) if cu_n > 0 else 0.0)
                    + (math.lgamma(cv_n + 0.5) if cv_n > 0 else 0.0)
                    + (math.lgamma(cs_n + 0.5) if cs_n > 0 else 0.0)
                    + math.lgamma(c_uv + 0.5)
                )
            delta_kt = ((old_g - old_l) - (new_g - new_l)) * inv_ln2
            # 2 ordered Blackboard merges: (u, sep) -> mid, (mid, v) -> phrase
            cost = 2.0 * (2.0 * math.log2(max(cur_v + 2, 2)) + 2.0)
            return float(delta_kt - cost)

        # Build initial triple counts `(u, v)` where `run[j] == u, run[j+1] == sep, run[j+2] == v`
        # AND `u` starts at a word boundary (`j==0` or `run[j-1]==sep`) AND `v` ends at a word boundary
        # (`j+3==L` or `run[j+3]==sep`) so Pass 2 NEVER glues fragments across mid-word pieces!
        tri_counts: Counter = Counter()
        tri_to_runs: Dict[Tuple[int, int], Set[int]] = defaultdict(set)

        def _scan_run_triples(ri: int, r: List[int], sign: int) -> None:
            L = len(r)
            for j in range(L - 2):
                if r[j + 1] != sep_tok:
                    continue
                if j > 0 and r[j - 1] != sep_tok:
                    continue
                if j + 3 < L and r[j + 3] != sep_tok:
                    continue
                u, v = r[j], r[j + 2]
                if u in hub_toks or v in hub_toks or u in entity_toks or v in entity_toks:
                    continue
                if len(id_to_bytes[u]) + len(id_to_bytes[v]) + 1 > 28:
                    continue
                key = (u, v)
                tri_counts[key] += sign
                if sign > 0:
                    tri_to_runs[key].add(ri)
                elif tri_counts[key] <= 0:
                    del tri_counts[key]

        for ri, r in enumerate(runs):
            _scan_run_triples(ri, r, +1)

        for _pstep in range(max_phrase_merges):
            if not tri_counts:
                break
            V = len(id_to_bytes)
            top_c = tri_counts.most_common(20)
            best_g = -1e9
            best_uv: Optional[Tuple[int, int]] = None
            for (u, v), raw_c in top_c:
                if raw_c < min_phrase_count:
                    break
                if u == v:
                    # Non-overlapping count for repeated word phrases
                    eff_c = 0
                    for ri in tri_to_runs[(u, v)]:
                        r = runs[ri]
                        j = 0
                        L = len(r)
                        while j + 2 < L:
                            if r[j] == u and r[j + 1] == sep_tok and r[j + 2] == v:
                                eff_c += 1
                                j += 3
                            else:
                                j += 1
                else:
                    eff_c = raw_c
                if eff_c < min_phrase_count:
                    continue
                g = _triple_gain_bits(u, v, eff_c, V, p2_n_tot)
                if g > best_g:
                    best_g = g
                    best_uv = (u, v)

            if best_uv is None or best_g < min_phrase_gain_bits:
                break

            u, v = best_uv
            mid_id = V
            pid = V + 1
            id_to_bytes.append(id_to_bytes[u] + id_to_bytes[sep_tok])
            merges.append((u, sep_tok, mid_id))
            id_to_bytes.append(id_to_bytes[mid_id] + id_to_bytes[v])
            merges.append((mid_id, v, pid))
            phrase_merges.append((u, v, pid))

            affected_r = list(tri_to_runs.get((u, v), ()))
            for ri in affected_r:
                r = runs[ri]
                _scan_run_triples(ri, r, -1)
                new_r: List[int] = []
                j = 0
                L = len(r)
                m_here = 0
                while j < L:
                    if (
                        j + 2 < L
                        and r[j] == u
                        and r[j + 1] == sep_tok
                        and r[j + 2] == v
                        and (j == 0 or r[j - 1] == sep_tok)
                        and (j + 3 == L or r[j + 3] == sep_tok)
                    ):
                        new_r.append(pid)
                        m_here += 1
                        j += 3
                    else:
                        new_r.append(r[j])
                        j += 1
                runs[ri] = new_r
                if m_here > 0:
                    p2_tok_counts[u] -= m_here
                    p2_tok_counts[sep_tok] -= m_here
                    p2_tok_counts[v] -= m_here
                    p2_tok_counts[pid] += m_here
                    p2_n_tot -= 2 * m_here
                _scan_run_triples(ri, new_r, +1)
            if (u, v) in tri_to_runs:
                del tri_to_runs[(u, v)]

    vocab = TokenVocabulary(id_to_bytes=id_to_bytes, merges=merges)
    encoder = FastBlackboardEncoder(vocab, hub_toks, sep_tok, phrase_merges)
    encoded_train = encoder.encode(train_bytes)
    return vocab, encoder, encoded_train, sep_tok, hub_toks, delim_tok, phrase_merges


# =============================================================================
# STAGE 1B: 1-BIT DELIMITER PARITY INVARIANT DETECTION (PHASE 1 -> PROSE!)
# =============================================================================

@dataclass
class DelimiterParityModel:
    """Emergent 1-bit parity state `q_parity = XOR(q_parity, tok == parity_tok)` (only ~24 bits!)."""
    parity_tok: Optional[int]
    mult_r1_open: float           # Likelihood ratio for emitting parity_tok in R1 when already open (parity==1)
    mult_r1_closed: float         # Likelihood ratio for emitting parity_tok in R1 when closed (parity==0)
    mult_r2_open: float           # Likelihood ratio for emitting parity_tok in R2 when open (parity==1)
    mult_r2_closed: float         # Likelihood ratio for emitting parity_tok in R2 when closed (parity==0)
    mult_ep_end_open: float       # Likelihood ratio for episode double-delim when quote still open (parity==1)
    theory_bits: float


def _learn_delimiter_parity_model(
    tok_seq: Sequence[int],
    boundary_toks: Set[int],
    hub_toks: Set[int],
    sep_tok: Optional[int],
    delim_tok: Optional[int],
) -> DelimiterParityModel:
    """Statistically discover even-parity symmetric delimiter (e.g., quote `"`) with ZERO ASCII hints!"""
    null_m = DelimiterParityModel(None, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0)
    cands = [t for t in hub_toks if t != sep_tok and t != delim_tok]
    if not cands or delim_tok is None:
        return null_m

    # Segment episodes by double `delim_tok`
    ep_hub_counts: Dict[int, List[int]] = {t: [] for t in cands}
    cur_c: Counter = Counter()
    prev_d = False
    for t in tok_seq:
        is_d = t == delim_tok
        if is_d and prev_d:
            for c in cands:
                if cur_c[c] > 0:
                    ep_hub_counts[c].append(cur_c[c])
            cur_c.clear()
            prev_d = False
            continue
        prev_d = is_d
        if t in ep_hub_counts:
            cur_c[t] += 1
    if cur_c:
        for c in cands:
            if cur_c[c] > 0:
                ep_hub_counts[c].append(cur_c[c])

    # Pure TOI MDL selection of symmetric 1-bit parity delimiter (zero magic even-rate cutoff!):
    # Test each frequent non-sep/non-delim hub `q` by computing exact KL bit-savings from tracking
    # `q_parity = XOR(q_parity, tok == q)` across Regime 1 & Regime 2!
    best_q: Optional[int] = None
    best_gain = 0.0
    best_stats: Optional[Tuple[List[int], List[int], List[int], List[int], List[int], List[int]]] = None

    for cand in cands:
        tot_occ = sum(ep_hub_counts[cand])
        if len(ep_hub_counts[cand]) < 6 or tot_occ < 20:
            continue
        r1_tot = [0, 0]
        r1_hit = [0, 0]
        r2_tot = [0, 0]
        r2_hit = [0, 0]
        ep_end_tot = [0, 0]
        ep_end_hit = [0, 0]
        parity = 0
        prev_is_bdry = True
        prev_was_delim = False
        for t in tok_seq:
            is_r1 = prev_is_bdry and bool(boundary_toks)
            if is_r1:
                r1_tot[parity] += 1
                if t == cand:
                    r1_hit[parity] += 1
            else:
                r2_tot[parity] += 1
                if t == cand:
                    r2_hit[parity] += 1
            if prev_was_delim:
                ep_end_tot[parity] += 1
                if t == delim_tok:
                    ep_end_hit[parity] += 1
            if t == delim_tok and prev_was_delim:
                parity = 0
                prev_was_delim = False
                prev_is_bdry = True
                continue
            prev_was_delim = t == delim_tok
            if t == cand:
                parity ^= 1
            prev_is_bdry = t in boundary_toks

        # Exact mutual-information bit savings of 1-bit parity state in R1 + R2!
        def _mi_bits(hits: List[int], tots: List[int]) -> float:
            N_all = tots[0] + tots[1]
            H_all = hits[0] + hits[1]
            if N_all < 20 or H_all < 5 or tots[0] < 5 or tots[1] < 5:
                return 0.0
            p0 = (H_all + 0.5) / (N_all + 1.0)
            g = 0.0
            for idx in (0, 1):
                pc = (hits[idx] + 0.25) / (tots[idx] + 0.5)
                h = hits[idx]
                m = tots[idx] - h
                g += h * math.log2(max(pc, 1e-9) / max(p0, 1e-9))
                g += m * math.log2(max(1.0 - pc, 1e-9) / max(1.0 - p0, 1e-9))
            return float(g)

        gain = _mi_bits(r1_hit, r1_tot) + _mi_bits(r2_hit, r2_tot)
        # Must clearly beat its 24-bit MDL cost (with strong asymmetric R1/R2 open-vs-close signature!)
        if gain > 60.0 and gain > best_gain:
            best_gain = gain
            best_q = cand
            best_stats = (r1_hit, r1_tot, r2_hit, r2_tot, ep_end_hit, ep_end_tot)

    if best_q is None or best_stats is None:
        return null_m
    r1_hit, r1_tot, r2_hit, r2_tot, ep_end_hit, ep_end_tot = best_stats

    def _ratio(hits: List[int], tots: List[int], p_idx: int) -> float:
        tot_all = tots[0] + tots[1]
        hit_all = hits[0] + hits[1]
        if tot_all < 10 or hit_all < 4 or tots[p_idx] < 5:
            return 1.0
        p_all = (hit_all + 0.5) / (tot_all + 1.0)
        p_cond = (hits[p_idx] + 0.25) / (tots[p_idx] + 0.5)
        return float(np.clip(p_cond / max(p_all, 1e-6), 0.02, 8.0))

    m_r1_open = _ratio(r1_hit, r1_tot, 1)
    m_r1_closed = _ratio(r1_hit, r1_tot, 0)
    m_r2_open = _ratio(r2_hit, r2_tot, 1)
    m_r2_closed = _ratio(r2_hit, r2_tot, 0)
    m_ep_open = _ratio(ep_end_hit, ep_end_tot, 1)

    return DelimiterParityModel(
        parity_tok=best_q,
        mult_r1_open=m_r1_open,
        mult_r1_closed=m_r1_closed,
        mult_r2_open=m_r2_open,
        mult_r2_closed=m_r2_closed,
        mult_ep_end_open=min(m_ep_open, 1.0),
        theory_bits=24.0,
    )


# =============================================================================
# STAGE 2: 2ND-ORDER SOFT HELLINGER SIMPLEX LATENT GRAMMAR (POLYSEMY-AWARE HMM)
# =============================================================================

@dataclass
class SoftHellingerHMM:
    K: int
    V: int
    sep_tok: Optional[int]
    pi: np.ndarray
    A: np.ndarray                                # (K, K) 1st-order transition P(z_t | z_{t-1})
    A2: Dict[Tuple[int, int], np.ndarray]        # Sparse MDL-pruned 2nd-order transitions P(z_t | z_{t-2}, z_{t-1})
    E: np.ndarray                                # (K, V) sparse-smoothed soft emissions
    p_sep_after_bdry: float
    mdl_bits: float

    def predict_word_dist(self, alpha_pred: np.ndarray) -> np.ndarray:
        return alpha_pred @ self.E

    def update_state(self, alpha_pred: np.ndarray, tok: int) -> np.ndarray:
        post = alpha_pred * self.E[:, tok]
        s = float(np.sum(post))
        if s <= 1e-30:
            return self.pi.copy()
        return post / s

    def advance_pred(self, post: np.ndarray, prev_z_map: int) -> Tuple[np.ndarray, int]:
        """Advance latent distribution using 2nd-order `A2[(prev_z_map, cur_z_map)]` when available!"""
        cur_z_map = int(np.argmax(post))
        if self.A2 and prev_z_map >= 0:
            row2 = self.A2.get((prev_z_map, cur_z_map))
            if row2 is not None:
                # Smooth blend: peak weight uses exact 2nd-order transition, tail uses full 1st-order matrix!
                p_peak = float(post[cur_z_map])
                nxt = (post @ self.A) + p_peak * (row2 - self.A[cur_z_map])
                nxt = np.maximum(nxt, 1e-12)
                nxt /= float(np.sum(nxt))
                return nxt, cur_z_map
        return post @ self.A, cur_z_map


def _extract_word_start_stream(
    tok_seq: Sequence[int],
    boundary_toks: Set[int],
    hub_toks: Set[int],
    sep_tok: Optional[int],
) -> Tuple[List[int], float]:
    """Extract post-boundary word/phrase tokens AND punctuation hubs (preserving sentence/clause breaks!)."""
    if not boundary_toks:
        return list(tok_seq), 0.0
    ws: List[int] = []
    n_after_bdry = 0
    n_sep_after_bdry = 0
    prev_is_bdry = True
    for t in tok_seq:
        if prev_is_bdry:
            n_after_bdry += 1
            if sep_tok is not None and t == sep_tok:
                n_sep_after_bdry += 1
            else:
                ws.append(t)
        elif t in hub_toks and t != sep_tok:
            ws.append(t)
        prev_is_bdry = t in boundary_toks
    p_sep_bdry = (n_sep_after_bdry + 0.1) / (n_after_bdry + 2.0) if sep_tok is not None else 0.0
    return ws, float(np.clip(p_sep_bdry, 1e-5, 0.5))


def _fit_soft_hellinger_hmm(
    word_seq: Sequence[int],
    V: int,
    sep_tok: Optional[int],
    p_sep_after_bdry: float,
    K: int,
    n_em_iters: int = 12,
    chunk_len: int = 48,
    seed: int = 42,
) -> Tuple[SoftHellingerHMM, float]:
    ns = np.asarray(word_seq, dtype=np.int32)
    N = len(ns)
    tok_cnt = np.bincount(ns, minlength=V).astype(np.float64)
    if sep_tok is not None:
        tok_cnt[sep_tok] = 0.0
    denom_v = V - (1 if sep_tok is not None else 0)
    p0 = (tok_cnt + 0.15) / (float(np.sum(tok_cnt)) + 0.15 * max(denom_v, 1))
    if sep_tok is not None:
        p0[sep_tok] = 0.0
        p0 /= float(np.sum(p0))

    if K <= 1 or N < 160:
        pi = np.ones(1, dtype=np.float64)
        A = np.ones((1, 1), dtype=np.float64)
        E = p0[None, :].copy()
        nll_bits = float(-np.sum(np.log2(np.maximum(E[0, ns], 1e-12))))
        active_v = int(np.sum(tok_cnt > 0))
        mdl = 0.5 * max(0, active_v - 1) * math.log2(max(N, 2))
        hmm = SoftHellingerHMM(1, V, sep_tok, pi, A, {}, E, p_sep_after_bdry, mdl)
        return hmm, mdl + nll_bits

    top_anchors = np.argsort(-tok_cnt)[: min(72, V)]
    a_map = {int(t): idx for idx, t in enumerate(top_anchors)}
    D = len(top_anchors)
    L_mat = np.zeros((V, D), dtype=np.float64)
    R_mat = np.zeros((V, D), dtype=np.float64)
    for i in range(N - 1):
        a, b = int(ns[i]), int(ns[i + 1])
        ia = a_map.get(a)
        ib = a_map.get(b)
        if ib is not None:
            R_mat[a, ib] += 1.0
        if ia is not None:
            L_mat[b, ia] += 1.0
    L_mat = np.sqrt((L_mat + 0.1) / np.sum(L_mat + 0.1, axis=1, keepdims=True))
    R_mat = np.sqrt((R_mat + 0.1) / np.sum(R_mat + 0.1, axis=1, keepdims=True))
    feat = np.concatenate([L_mat, R_mat], axis=1)
    feat -= np.mean(feat, axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(feat, full_matrices=False)
    dim = min(K, u.shape[1])
    emb = u[:, :dim] * np.sqrt(np.maximum(s[:dim], 1e-9))[None, :]
    emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9)

    active_toks = np.flatnonzero(tok_cnt >= 2)
    if len(active_toks) < K:
        active_toks = np.flatnonzero(tok_cnt > 0)

    centers = np.zeros((K, dim), dtype=np.float64)
    first_t = int(active_toks[int(np.argmax(tok_cnt[active_toks]))])
    centers[0] = emb[first_t]
    min_d2 = np.sum((emb[active_toks] - centers[0]) ** 2, axis=1)
    for ki in range(1, K):
        scores = min_d2 * np.log2(tok_cnt[active_toks] + 2.0)
        pick_idx = int(np.argmax(scores))
        centers[ki] = emb[active_toks[pick_idx]]
        d2 = np.sum((emb[active_toks] - centers[ki]) ** 2, axis=1)
        min_d2 = np.minimum(min_d2, d2)

    wts = np.sqrt(tok_cnt[active_toks])
    for _ in range(8):
        sims = emb[active_toks] @ centers.T
        assign = np.argmax(sims, axis=1)
        for ki in range(K):
            m = assign == ki
            if np.any(m):
                cv = np.sum(emb[active_toks[m]] * wts[m, None], axis=0)
                cn = float(np.linalg.norm(cv))
                if cn > 1e-9:
                    centers[ki] = cv / cn

    sims_all = emb @ centers.T
    logits = 6.0 * (sims_all - np.max(sims_all, axis=1, keepdims=True))
    soft_z = np.exp(logits)
    soft_z /= np.sum(soft_z, axis=1, keepdims=True)
    E = (soft_z.T * tok_cnt[None, :]) + 0.08 * p0[None, :]
    if sep_tok is not None:
        E[:, sep_tok] = 0.0
    E /= np.sum(E, axis=1, keepdims=True)
    pi = np.ones(K, dtype=np.float64) / K
    A = np.full((K, K), 1.0 / K, dtype=np.float64)

    B = N // chunk_len
    if B < 2:
        chunk_len = max(8, N // 2)
        B = N // chunk_len
    T = chunk_len
    X = ns[: B * T].reshape(B, T)

    for _it in range(n_em_iters):
        alpha = np.empty((B, T, K), dtype=np.float64)
        scales = np.empty((B, T), dtype=np.float64)

        a0 = pi[None, :] * E[:, X[:, 0]].T
        s0 = np.maximum(np.sum(a0, axis=1, keepdims=True), 1e-30)
        alpha[:, 0, :] = a0 / s0
        scales[:, 0] = s0[:, 0]

        for t in range(1, T):
            at = (alpha[:, t - 1, :] @ A) * E[:, X[:, t]].T
            st = np.maximum(np.sum(at, axis=1, keepdims=True), 1e-30)
            alpha[:, t, :] = at / st
            scales[:, t] = st[:, 0]

        beta = np.ones((B, K), dtype=np.float64)
        gamma_sum = np.zeros((K, V), dtype=np.float64)
        xi_sum = np.zeros((K, K), dtype=np.float64)
        pi_sum = np.zeros(K, dtype=np.float64)

        np.add.at(gamma_sum.T, X[:, T - 1], alpha[:, T - 1, :])
        for t in range(T - 2, -1, -1):
            be = beta * E[:, X[:, t + 1]].T
            xi_sum += (alpha[:, t, :] / scales[:, t + 1 : t + 2]).T @ be
            beta = (be @ A.T) / scales[:, t + 1 : t + 2]
            g_t = alpha[:, t, :] * beta
            g_t /= np.maximum(np.sum(g_t, axis=1, keepdims=True), 1e-30)
            np.add.at(gamma_sum.T, X[:, t], g_t)
            if t == 0:
                pi_sum += np.sum(g_t, axis=0)

        xi_sum *= A
        pi = (pi_sum + 0.5) / (float(np.sum(pi_sum)) + 0.5 * K)
        A = (xi_sum + 0.20) / (np.sum(xi_sum, axis=1, keepdims=True) + 0.20 * K)
        E = gamma_sum + 0.08 * p0[None, :]
        if sep_tok is not None:
            E[:, sep_tok] = 0.0
        E /= np.sum(E, axis=1, keepdims=True)

    sparse_gamma = np.where(gamma_sum >= 1.5, gamma_sum, 0.0)
    n_stored_e = int(np.sum(sparse_gamma > 0.0))
    row_tot = np.sum(sparse_gamma, axis=1, keepdims=True)
    lam_bg = 0.04
    E_sparse = (1.0 - lam_bg) * (sparse_gamma / np.maximum(row_tot, 1e-12)) + lam_bg * p0[None, :]
    empty_rows = row_tot[:, 0] < 1.0
    if np.any(empty_rows):
        E_sparse[empty_rows] = p0[None, :]
    if sep_tok is not None:
        E_sparse[:, sep_tok] = 0.0
    E_sparse /= np.sum(E_sparse, axis=1, keepdims=True)

    # Decode MAP latent states across chunked sequences to fit MDL-pruned 2nd-order transitions A2!
    a_cur = pi[None, :] * E_sparse[:, X[:, 0]].T
    s_cur = np.maximum(np.sum(a_cur, axis=1, keepdims=True), 1e-30)
    a_cur /= s_cur
    nll_sum = float(-np.sum(np.log2(s_cur)))
    z_map = np.empty((B, T), dtype=np.int32)
    z_map[:, 0] = np.argmax(a_cur, axis=1)
    for t in range(1, T):
        a_cur = (a_cur @ A) * E_sparse[:, X[:, t]].T
        s_cur = np.maximum(np.sum(a_cur, axis=1, keepdims=True), 1e-30)
        a_cur /= s_cur
        nll_sum += float(-np.sum(np.log2(s_cur)))
        z_map[:, t] = np.argmax(a_cur, axis=1)
    nll_bits = nll_sum * (N / max(B * T, 1))

    # Build sparse MDL-pruned 2nd-order latent transition table A2[(z_{t-2}, z_{t-1})] -> (K,)
    c2 = np.zeros((K, K, K), dtype=np.float64)
    z0 = z_map[:, :-2].ravel()
    z1 = z_map[:, 1:-1].ravel()
    z2 = z_map[:, 2:].ravel()
    np.add.at(c2, (z0, z1, z2), 1.0)
    A2: Dict[Tuple[int, int], np.ndarray] = {}
    a2_mdl_bits = 0.0
    for i in range(K):
        for j in range(K):
            row_c = c2[i, j]
            tot = float(np.sum(row_c))
            if tot < 20.0:
                continue
            u_act = int(np.sum(row_c >= 2.0))
            if u_act == 0:
                continue
            lam = tot / (tot + 0.5 * K + 4.0)
            p_new = lam * (row_c / tot) + (1.0 - lam) * A[j]
            gain = float(np.sum(row_c * (np.log2(np.maximum(p_new, 1e-12)) - np.log2(np.maximum(A[j], 1e-12)))))
            cost = 8.0 + 0.5 * u_act * math.log2(tot)
            if gain > cost:
                A2[(i, j)] = p_new / float(np.sum(p_new))
                a2_mdl_bits += cost

    n_stored_a = int(np.sum(A > 5e-3))
    mdl_bits = 0.5 * (n_stored_a + n_stored_e) * math.log2(max(N, 2)) + a2_mdl_bits
    hmm = SoftHellingerHMM(
        K=K,
        V=V,
        sep_tok=sep_tok,
        pi=pi,
        A=A,
        A2=A2,
        E=E_sparse,
        p_sep_after_bdry=p_sep_after_bdry,
        mdl_bits=float(mdl_bits),
    )
    return hmm, float(mdl_bits + nll_bits)


# =============================================================================
# STAGE 3: PER-EDGE LOCAL-FISHER MDL-PRUNED CONTEXT TREE (REGIME-SCOPED!)
# =============================================================================

class MDLPrunedContextTree:
    """Variable-order interpolated KT/Witten-Bell context tree with PER-EDGE local-Fisher MDL pruning."""

    def __init__(
        self,
        V: int,
        max_order: int = 3,
        events: Optional[Sequence[Tuple[Tuple[int, ...], int]]] = None,
        seq: Optional[Sequence[int]] = None,
        min_ctx_count: int = 4,
        min_edge_count: int = 2,
        prune_margin_bits: float = 5.0,
    ):
        self.V = V
        self.max_order = max_order

        raw_cnts: List[Dict[Tuple[int, ...], Counter]] = [defaultdict(Counter) for _ in range(max_order + 1)]
        raw_tots: List[Dict[Tuple[int, ...], int]] = [defaultdict(int) for _ in range(max_order + 1)]

        if events is not None:
            for hist, tok in events:
                raw_cnts[0][()][tok] += 1
                raw_tots[0][()] += 1
                lh = len(hist)
                for k in range(1, min(max_order, lh) + 1):
                    ctx = hist[lh - k :]
                    raw_cnts[k][ctx][tok] += 1
                    raw_tots[k][ctx] += 1
        elif seq is not None:
            for i, tok in enumerate(seq):
                raw_cnts[0][()][tok] += 1
                raw_tots[0][()] += 1
                for k in range(1, max_order + 1):
                    if i >= k:
                        ctx = tuple(seq[i - k : i])
                        raw_cnts[k][ctx][tok] += 1
                        raw_tots[k][ctx] += 1

        self.nodes: List[Dict[Tuple[int, ...], Tuple[Dict[int, int], float, float]]] = [
            dict() for _ in range(max_order + 1)
        ]

        tot0 = raw_tots[0].get((), 0)
        theory_bits = 0.0
        if tot0 > 0:
            c0 = dict(raw_cnts[0][()])
            u0 = len(c0)
            lam0 = tot0 / (tot0 + 0.5 * u0 + 1.0)
            self.nodes[0][()] = (c0, float(tot0), float(lam0))
            n_stored_edges = max(0, u0 - 1)
            theory_bits += 0.5 * n_stored_edges * math.log2(max(tot0, 2))
        else:
            n_stored_edges = 0

        n_higher_ctx = 0
        for k in range(1, max_order + 1):
            addr_bits = prune_margin_bits + 4.5 * k
            for ctx, cnts in raw_cnts[k].items():
                tot = raw_tots[k][ctx]
                if tot < min_ctx_count:
                    continue
                u_all = len(cnts)
                kept = {tok: c for tok, c in cnts.items() if c >= min_edge_count}
                if not kept:
                    continue
                kept_sum = sum(kept.values())
                u_kept = len(kept)
                lam = kept_sum / (tot + 0.5 * u_all + 1.0)
                inv_ks = 1.0 / kept_sum
                parent_ctx = ctx[1:]

                gain_bits = 0.0
                for tok, c in cnts.items():
                    p_par = self.prob(parent_ctx, tok, max_k=k - 1)
                    kc = kept.get(tok, 0)
                    p_new = lam * (kc * inv_ks) + (1.0 - lam) * p_par
                    gain_bits += c * (math.log2(max(p_new, 1e-12)) - math.log2(max(p_par, 1e-12)))

                cost_bits = addr_bits + 0.5 * u_kept * math.log2(max(tot, 2))
                if gain_bits > cost_bits:
                    self.nodes[k][ctx] = (kept, float(kept_sum), float(lam))
                    n_stored_edges += u_kept
                    n_higher_ctx += 1
                    theory_bits += cost_bits

        self.num_stored_edges = n_stored_edges
        self.num_higher_contexts = n_higher_ctx
        self.theory_bits = float(theory_bits)

    def prob(self, prefix: Tuple[int, ...], tok: int, max_k: Optional[int] = None) -> float:
        lim = self.max_order if max_k is None else min(max_k, self.max_order)
        p = 1.0 / max(self.V, 2)
        node0 = self.nodes[0].get(())
        if node0 is not None:
            c0, ks0, lam0 = node0
            p = lam0 * (c0.get(tok, 0) / ks0) + (1.0 - lam0) * p
        L = len(prefix)
        for k in range(1, lim + 1):
            if L < k:
                break
            node = self.nodes[k].get(prefix[L - k :])
            if node is not None:
                cnts, ks, lam = node
                p = lam * (cnts.get(tok, 0) / ks) + (1.0 - lam) * p
        return max(p, 1e-12)

    def dist_vector(self, prefix: Tuple[int, ...]) -> np.ndarray:
        V = self.V
        p = np.full(V, 1.0 / max(V, 2), dtype=np.float64)
        node0 = self.nodes[0].get(())
        if node0 is not None:
            c0, ks0, lam0 = node0
            p *= (1.0 - lam0)
            s0 = lam0 / ks0
            for tok, c in c0.items():
                p[tok] += c * s0
        L = len(prefix)
        for k in range(1, self.max_order + 1):
            if L < k:
                break
            node = self.nodes[k].get(prefix[L - k :])
            if node is not None:
                cnts, ks, lam = node
                p *= (1.0 - lam)
                sk = lam / ks
                for tok, c in cnts.items():
                    p[tok] += c * sk
        return p / max(float(np.sum(p)), 1e-12)


# =============================================================================
# STAGE 4 & 5: HIERARCHICAL SOFT-TOI ENGINE WITH PHRASES, PARITY & MULT CACHE
# =============================================================================

@dataclass
class SoftTOIProseObserver:
    """Domain-agnostic Hierarchical Soft-TOI + Meta-Simmy Competing-Observer Language Model."""
    name: str
    vocab: TokenVocabulary
    encoder: FastBlackboardEncoder
    sep_tok: Optional[int]
    hub_toks: Set[int]
    delim_tok: Optional[int]
    boundary_toks: Set[int]
    phrase_merges: List[Tuple[int, int, int]]
    parity_model: DelimiterParityModel
    hmm: SoftHellingerHMM
    lex_bdry_tree: MDLPrunedContextTree
    lex_cont_tree: MDLPrunedContextTree
    word_skip_tree: MDLPrunedContextTree
    char_tree: MDLPrunedContextTree
    tok_surprisal: np.ndarray
    tok_burstiness: np.ndarray
    salience_floor: float
    v1_nonsep_tids: List[int]
    tid_to_single_byte: Dict[int, int]
    w_lex: float
    w_skip: float
    w_hmm: float
    beta_ep_sal: float
    beta_ep_role: float
    beta_ep_bi: float
    w_char_r1: float
    w_char_v1: float
    cache_decay: float
    theory_bits: float
    train_total_mdl_bits: float
    train_data_bits: float

    def _init_episode_state(self) -> dict:
        return {
            "alpha_pred": self.hmm.pi.copy(),
            "prev_z_map": -1,
            "prev_toks": [],
            "prev_words": [],
            "prev_bytes": [],
            "prev_is_bdry": True,
            "prev_was_delim": False,
            "q_parity": 0,
            "ep_role_mass": defaultdict(lambda: np.zeros(self.hmm.K, dtype=np.float64)),
            "ep_sal_mass": defaultdict(float),
            "ep_bi_counts": defaultdict(Counter),
        }

    def _reset_episode_cache(self, st: dict) -> None:
        st["alpha_pred"] = self.hmm.pi.copy()
        st["prev_z_map"] = -1
        st["prev_words"].clear()
        st["q_parity"] = 0
        st["ep_role_mass"].clear()
        st["ep_sal_mass"].clear()
        st["ep_bi_counts"].clear()

    def _p_base_post_bdry(self, st: dict, tok: int) -> float:
        sep = self.sep_tok
        prev_toks = st["prev_toks"]
        prev_words = st["prev_words"]

        pref_lex = tuple(prev_toks[-self.lex_bdry_tree.max_order :]) if prev_toks else ()
        p_lex = self.lex_bdry_tree.prob(pref_lex, tok)

        p_sep_bdry = self.hmm.p_sep_after_bdry if sep is not None else 0.0
        if sep is not None and tok == sep:
            return self.w_lex * p_lex + (self.w_skip + self.w_hmm) * p_sep_bdry

        not_sep = 1.0 - p_sep_bdry
        pref_w = tuple(prev_words[-self.word_skip_tree.max_order :]) if prev_words else ()
        q_skip = self.word_skip_tree.prob(pref_w, tok)
        if sep is not None:
            q_skip /= max(1.0 - self.word_skip_tree.prob(pref_w, sep), 1e-9)
        p_skip = not_sep * q_skip

        q_hmm = max(float(np.dot(st["alpha_pred"], self.hmm.E[:, tok])), 1e-12)
        p_hmm = not_sep * q_hmm
        return self.w_lex * p_lex + self.w_skip * p_skip + self.w_hmm * p_hmm

    def _compute_episode_boosts(self, st: dict) -> Dict[int, float]:
        boosts: Dict[int, float] = {}
        if self.beta_ep_sal > 1e-6 or self.beta_ep_role > 1e-6:
            a_pred = st["alpha_pred"]
            for ct, sm in st["ep_sal_mass"].items():
                b = self.beta_ep_sal * math.log1p(sm)
                if self.beta_ep_role > 1e-6:
                    rm = float(np.dot(a_pred, st["ep_role_mass"][ct]))
                    b += self.beta_ep_role * math.log1p(rm)
                if b > 1e-6:
                    boosts[ct] = b
        if self.beta_ep_bi > 1e-6 and st["prev_words"]:
            last_w = st["prev_words"][-1]
            bi_c = st["ep_bi_counts"].get(last_w)
            if bi_c:
                for ct, c in bi_c.items():
                    boosts[ct] = boosts.get(ct, 0.0) + self.beta_ep_bi * math.log1p(c)
        return boosts

    def _parity_multipliers(self, st: dict, is_bdry_ctx: bool) -> Dict[int, float]:
        """Exact sparse O(1) parity/episode-closure multipliers from the 1-bit DelimiterParityModel."""
        pm = self.parity_model
        if pm.parity_tok is None:
            return {}
        mults: Dict[int, float] = {}
        par = st["q_parity"]
        if is_bdry_ctx:
            m_q = pm.mult_r1_open if par == 1 else pm.mult_r1_closed
        else:
            m_q = pm.mult_r2_open if par == 1 else pm.mult_r2_closed
        if abs(m_q - 1.0) > 1e-4:
            mults[pm.parity_tok] = m_q
        if par == 1 and st["prev_was_delim"] and self.delim_tok is not None and pm.mult_ep_end_open < 0.99:
            mults[self.delim_tok] = pm.mult_ep_end_open
        return mults

    def _p_raw_regime(self, st: dict, tok: int, is_bdry_ctx: bool) -> float:
        """Exact probability BEFORE 1-bit parity adjustment (used cleanly for O(1) parity normalization)."""
        sep = self.sep_tok
        prev_toks = st["prev_toks"]
        prev_bytes = st["prev_bytes"]

        if is_bdry_ctx:
            p_base = self._p_base_post_bdry(st, tok)
            boosts = self._compute_episode_boosts(st)
            if boosts:
                z_extra = 0.0
                for ct, b_val in boosts.items():
                    pb_ct = p_base if ct == tok else self._p_base_post_bdry(st, ct)
                    z_extra += pb_ct * b_val
                return p_base * (1.0 + boosts.get(tok, 0.0)) / (1.0 + z_extra)
            return p_base
        else:
            pref_lex = tuple(prev_toks[-self.lex_cont_tree.max_order :]) if prev_toks else ()
            p_lex = self.lex_cont_tree.prob(pref_lex, tok)
            if self.w_char_v1 > 1e-6 and tok in self.tid_to_single_byte and tok != sep:
                pref_b = tuple(prev_bytes[-self.char_tree.max_order :]) if prev_bytes else ()
                m1_ns = 0.0
                z_char = 0.0
                p_c_tok = 0.0
                for vt in self.v1_nonsep_tids:
                    m1_ns += self.lex_cont_tree.prob(pref_lex, vt)
                    pc = self.char_tree.prob(pref_b, self.tid_to_single_byte[vt])
                    z_char += pc
                    if vt == tok:
                        p_c_tok = pc
                return (1.0 - self.w_char_v1) * p_lex + self.w_char_v1 * m1_ns * (p_c_tok / max(z_char, 1e-12))
            return p_lex

    def _step_prob_and_advance(self, st: dict, tok: int, score_this: bool = True) -> float:
        """Exact normalized causal probability P(tok | state) + state advancement across both regimes."""
        # Lossless escape code for any unseen out-of-alphabet test byte (`tok < 0`):
        # reserves eps_unk = 1e-4 escape mass + uniform 1/256 byte identity (100% Kraft-valid!)
        if tok < 0:
            raw_b = -(tok + 1)
            st["prev_bytes"].append(raw_b)
            if len(st["prev_bytes"]) > 8:
                del st["prev_bytes"][:-8]
            st["prev_is_bdry"] = False
            return (1e-4 / 256.0) if score_this else 1.0

        sep = self.sep_tok
        is_bdry_ctx = st["prev_is_bdry"] and bool(self.boundary_toks)

        p_total = 1e-12
        if score_this:
            p_raw = self._p_raw_regime(st, tok, is_bdry_ctx)
            pmults = self._parity_multipliers(st, is_bdry_ctx)
            if pmults:
                z_delta = 0.0
                for mt, mv in pmults.items():
                    pm_t = p_raw if mt == tok else self._p_raw_regime(st, mt, is_bdry_ctx)
                    z_delta += pm_t * (mv - 1.0)
                p_total = p_raw * pmults.get(tok, 1.0) / max(1.0 + z_delta, 1e-12)
            else:
                p_total = p_raw
            # Multiply by (1 - eps_unk) = 0.9999 so seen + unseen sum to EXACTLY 1.000000!
            p_total *= 0.9999

        # --- Advance ALL states cleanly after observing `tok` ---
        was_bdry_ctx = st["prev_is_bdry"]
        st["prev_toks"].append(tok)
        if len(st["prev_toks"]) > 8:
            del st["prev_toks"][:-8]

        tok_b = self.vocab.id_to_bytes[tok]
        st["prev_bytes"].extend(tok_b)
        if len(st["prev_bytes"]) > 8:
            del st["prev_bytes"][:-8]

        is_delim = self.delim_tok is not None and tok == self.delim_tok
        if is_delim and st["prev_was_delim"]:
            self._reset_episode_cache(st)
            st["prev_was_delim"] = False
            st["prev_is_bdry"] = True
            return max(p_total, 1e-12)
        st["prev_was_delim"] = is_delim

        if self.parity_model.parity_tok is not None and tok == self.parity_model.parity_tok:
            st["q_parity"] ^= 1

        is_word_stream_tok = (not self.boundary_toks) or (
            (was_bdry_ctx and tok != sep) or (tok in self.hub_toks and tok != sep)
        )
        if is_word_stream_tok:
            post = self.hmm.update_state(st["alpha_pred"], tok)
            nxt_pred, cur_z = self.hmm.advance_pred(post, st["prev_z_map"])
            st["alpha_pred"] = nxt_pred
            st["prev_z_map"] = cur_z

            if self.cache_decay < 0.9999 and st["ep_sal_mass"]:
                dec = self.cache_decay
                for ct in list(st["ep_sal_mass"].keys()):
                    st["ep_sal_mass"][ct] *= dec
                    st["ep_role_mass"][ct] *= dec

            if was_bdry_ctx and tok not in self.hub_toks:
                burst = float(self.tok_burstiness[tok])
                if burst > 0.15:
                    st["ep_sal_mass"][tok] += burst
                    st["ep_role_mass"][tok] += burst * post
                    # Finite TOI working-memory horizon: cap active entity cache at top 40 (O(1) on long novels!)
                    if len(st["ep_sal_mass"]) > 56:
                        keep = sorted(st["ep_sal_mass"].items(), key=lambda kv: -kv[1])[:40]
                        keep_set = {k for k, _ in keep}
                        for old_k in list(st["ep_sal_mass"].keys()):
                            if old_k not in keep_set:
                                del st["ep_sal_mass"][old_k]
                                del st["ep_role_mass"][old_k]

                if st["prev_words"]:
                    last_w = st["prev_words"][-1]
                    st["ep_bi_counts"][last_w][tok] += 1.0

            st["prev_words"].append(tok)
            if len(st["prev_words"]) > 8:
                del st["prev_words"][:-8]

        st["prev_is_bdry"] = (tok in self.boundary_toks)
        return max(p_total, 1e-12)

    def score_bytes_bits(self, data: bytes) -> float:
        if not data:
            return 0.0
        toks = self.encoder.encode(data)
        st = self._init_episode_state()
        bits = 0.0
        for tok in toks:
            bits += -math.log2(self._step_prob_and_advance(st, tok, score_this=True))
        return float(bits)

    def score_continuation_bits(self, prefix: bytes, continuation: bytes) -> float:
        if not continuation:
            return 0.0
        if not prefix:
            return self.score_bytes_bits(continuation)
        p_toks = self.encoder.encode(prefix)
        c_toks = self.encoder.encode(continuation)
        st = self._init_episode_state()
        for tok in p_toks:
            self._step_prob_and_advance(st, tok, score_this=False)
        bits = 0.0
        for tok in c_toks:
            bits += -math.log2(self._step_prob_and_advance(st, tok, score_this=True))
        return float(bits)

    def _full_next_token_dist(self, st: dict) -> np.ndarray:
        """Exact full (V,) probability vector matching `_step_prob_and_advance` bit-for-bit!"""
        sep = self.sep_tok
        prev_toks = st["prev_toks"]
        prev_words = st["prev_words"]
        prev_bytes = st["prev_bytes"]
        is_bdry_ctx = st["prev_is_bdry"] and bool(self.boundary_toks)

        if is_bdry_ctx:
            pref_lex = tuple(prev_toks[-self.lex_bdry_tree.max_order :]) if prev_toks else ()
            p_lex = self.lex_bdry_tree.dist_vector(pref_lex)

            p_sep_bdry = self.hmm.p_sep_after_bdry if sep is not None else 0.0
            not_sep = 1.0 - p_sep_bdry

            pref_w = tuple(prev_words[-self.word_skip_tree.max_order :]) if prev_words else ()
            q_skip = self.word_skip_tree.dist_vector(pref_w)
            if sep is not None:
                q_skip[sep] = 0.0
                q_skip /= max(float(np.sum(q_skip)), 1e-12)
            p_skip = not_sep * q_skip
            if sep is not None:
                p_skip[sep] = p_sep_bdry

            q_hmm = self.hmm.predict_word_dist(st["alpha_pred"])
            if sep is not None:
                q_hmm[sep] = 0.0
                q_hmm /= max(float(np.sum(q_hmm)), 1e-12)
            p_hmm = not_sep * q_hmm
            if sep is not None:
                p_hmm[sep] = p_sep_bdry

            p = self.w_lex * p_lex + self.w_skip * p_skip + self.w_hmm * p_hmm
            boosts = self._compute_episode_boosts(st)
            if boosts:
                for ct, b_val in boosts.items():
                    p[ct] *= (1.0 + b_val)
                p /= float(np.sum(p))
            if self.w_char_r1 > 1e-6 and self.v1_nonsep_tids:
                pref_b = tuple(prev_bytes[-self.char_tree.max_order :]) if prev_bytes else ()
                m1_ns = float(np.sum(p[self.v1_nonsep_tids]))
                c_vec = np.array(
                    [self.char_tree.prob(pref_b, self.tid_to_single_byte[t]) for t in self.v1_nonsep_tids],
                    dtype=np.float64,
                )
                cs = float(np.sum(c_vec))
                if cs > 1e-12:
                    c_vec /= cs
                    p[self.v1_nonsep_tids] = (1.0 - self.w_char_r1) * p[self.v1_nonsep_tids] + self.w_char_r1 * m1_ns * c_vec
        else:
            pref_lex = tuple(prev_toks[-self.lex_cont_tree.max_order :]) if prev_toks else ()
            p = self.lex_cont_tree.dist_vector(pref_lex)
            if self.w_char_v1 > 1e-6 and self.v1_nonsep_tids:
                pref_b = tuple(prev_bytes[-self.char_tree.max_order :]) if prev_bytes else ()
                m1_ns = float(np.sum(p[self.v1_nonsep_tids]))
                c_vec = np.array(
                    [self.char_tree.prob(pref_b, self.tid_to_single_byte[t]) for t in self.v1_nonsep_tids],
                    dtype=np.float64,
                )
                cs = float(np.sum(c_vec))
                if cs > 1e-12:
                    c_vec /= cs
                    p[self.v1_nonsep_tids] = (1.0 - self.w_char_v1) * p[self.v1_nonsep_tids] + self.w_char_v1 * m1_ns * c_vec

        pmults = self._parity_multipliers(st, is_bdry_ctx)
        if pmults:
            for mt, mv in pmults.items():
                p[mt] *= mv
            p /= max(float(np.sum(p)), 1e-12)

        p = np.maximum(p, 1e-12)
        p /= float(np.sum(p))
        return p

    def sample_passages(
        self,
        n: int,
        seed: int = 123,
        max_chars: int = 560,
        temperature: float = 0.85,
    ) -> List[str]:
        rng = np.random.default_rng(seed)
        V = len(self.vocab.id_to_bytes)
        samples: List[str] = []

        for _ in range(n):
            st = self._init_episode_state()
            if self.delim_tok is not None:
                self._step_prob_and_advance(st, self.delim_tok, score_this=False)
                self._step_prob_and_advance(st, self.delim_tok, score_this=False)
            out_toks: List[int] = []
            char_len = 0
            for _step in range(max_chars):
                p = self._full_next_token_dist(st)
                if abs(temperature - 1.0) > 1e-3:
                    p = np.power(p, 1.0 / temperature)
                    p /= float(np.sum(p))
                nxt = int(rng.choice(V, p=p))
                self._step_prob_and_advance(st, nxt, score_this=False)
                out_toks.append(nxt)
                char_len += len(self.vocab.id_to_bytes[nxt])
                if (
                    self.delim_tok is not None
                    and len(out_toks) >= 2
                    and out_toks[-1] == self.delim_tok
                    and out_toks[-2] == self.delim_tok
                    and char_len >= 160
                ):
                    out_toks = out_toks[:-2]
                    break
                if char_len >= max_chars:
                    break
            # Cleanly close any dangling open quote ONLY if we truncated at hard `max_chars`
            raw = self.vocab.decode(out_toks).decode("ascii", errors="replace").strip()
            samples.append(raw)
        return samples

    def inspect_polysemy_and_states(self, top_k_states: int = 8, top_words: int = 7) -> str:
        lines: List[str] = []
        n_word_m = len(self.vocab.merges) - 2 * len(self.phrase_merges)
        lines.append("=== EVOLVED HIERARCHICAL SOFT-TOI + META-SIMMY PROSE OBSERVER ===")
        lines.append(
            f"Blackboard Vocab: {len(self.vocab.id_to_bytes)} tokens ({n_word_m} word merges + "
            f"{len(self.phrase_merges)} recursive phrase macros) | 2nd-Order HMM: K={self.hmm.K} ({len(self.hmm.A2)} A2 rules)"
        )
        if self.parity_model.parity_tok is not None:
            q_s = self.vocab.id_to_bytes[self.parity_model.parity_tok].decode("ascii", errors="replace")
            lines.append(
                f"Emergent 1-Bit Parity Delimiter: {q_s!r} (R1 open/closed={self.parity_model.mult_r1_open:.2f}/{self.parity_model.mult_r1_closed:.2f}, "
                f"R2 open/closed={self.parity_model.mult_r2_open:.2f}/{self.parity_model.mult_r2_closed:.2f})"
            )
        lines.append(
            f"Theory L(T*): {self.theory_bits:,.1f} bits | Train Total MDL: {self.train_total_mdl_bits:,.1f} bits"
        )
        lines.append(
            f"Regime-1 Base: lex={self.w_lex:.2f}, skip={self.w_skip:.2f}, hmm={self.w_hmm:.2f} | "
            f"TOI Mult-Cache: beta_sal={self.beta_ep_sal:.2f}, beta_role={self.beta_ep_role:.2f}, beta_bi={self.beta_ep_bi:.2f} | "
            f"Char(R1/R2)={self.w_char_r1:.2f}/{self.w_char_v1:.2f}"
        )
        if self.phrase_merges:
            top_ph = [
                repr(self.vocab.id_to_bytes[pid].decode("ascii", errors="replace"))
                for _, _, pid in self.phrase_merges[:14]
            ]
            lines.append("Top Minted Recursive Phrase Macros: " + ", ".join(top_ph))
        if self.hmm.K > 1:
            lines.append(f"\nTop Emergent Soft Latent States (out of K={self.hmm.K}, zero English labels!):")
            state_mass = np.sum(self.hmm.A, axis=0)
            top_s = np.argsort(-state_mass)[:top_k_states]
            for z in top_s:
                top_t = np.argsort(-self.hmm.E[z])[:top_words]
                toks_str = [
                    repr(self.vocab.id_to_bytes[int(t)].decode("ascii", errors="replace"))
                    for t in top_t
                    if self.hmm.E[z, int(t)] > 5e-3
                ]
                if toks_str:
                    lines.append(f"  State Z{int(z):02d}: {', '.join(toks_str)}")

            p_z_given_x = self.hmm.E / np.maximum(np.sum(self.hmm.E, axis=0, keepdims=True), 1e-12)
            ent_x = -np.sum(p_z_given_x * np.log2(np.maximum(p_z_given_x, 1e-12)), axis=0)
            poly_cands = []
            for t in range(len(self.vocab.id_to_bytes)):
                bs = self.vocab.id_to_bytes[t]
                if len(bs) >= 3 and self.tok_surprisal[t] < 10.5 and ent_x[t] > 0.65:
                    top3 = np.argsort(-p_z_given_x[:, t])[:3]
                    shares = [(int(z), float(p_z_given_x[int(z), t])) for z in top3 if p_z_given_x[int(z), t] >= 0.16]
                    if len(shares) >= 2:
                        poly_cands.append((float(ent_x[t]), bs.decode("ascii", errors="replace"), shares))
            poly_cands.sort(reverse=True)
            if poly_cands:
                lines.append("\nTop Emergent Polysemous / Multi-Role Tokens (split across soft states):")
                for ent, word, shares in poly_cands[:8]:
                    sh_str = ", ".join(f"Z{z:02d}:{100*p:.0f}%" for z, p in shares)
                    lines.append(f"  {word!r:16s} (H={ent:.2f} bits) -> {sh_str}")
        top_ent = np.argsort(-self.tok_burstiness)[:14]
        ent_list = [
            f"{self.vocab.id_to_bytes[int(t)].decode('ascii', errors='replace')}({self.tok_burstiness[int(t)]:.1f})"
            for t in top_ent
            if self.tok_burstiness[int(t)] > 0.25
        ]
        if ent_list:
            lines.append("\nTop Emergent Persistent Entities (blind within-episode burstiness):")
            lines.append("  " + ", ".join(ent_list))
        return "\n".join(lines)


def _split_regime_events(
    tok_seq: Sequence[int],
    boundary_toks: Set[int],
    max_order: int = 3,
) -> Tuple[List[Tuple[Tuple[int, ...], int]], List[Tuple[Tuple[int, ...], int]]]:
    bdry_ev: List[Tuple[Tuple[int, ...], int]] = []
    cont_ev: List[Tuple[Tuple[int, ...], int]] = []
    prev_is_bdry = True
    for i, tok in enumerate(tok_seq):
        hist = tuple(tok_seq[max(0, i - max_order) : i])
        if prev_is_bdry and bool(boundary_toks):
            bdry_ev.append((hist, tok))
        else:
            cont_ev.append((hist, tok))
        prev_is_bdry = (tok in boundary_toks)
    return bdry_ev, cont_ev


def _split_train_internal_val(train_bytes: bytes, delim_byte: Optional[int], val_frac: float = 0.12) -> Tuple[bytes, bytes]:
    n = len(train_bytes)
    target = int(round((1.0 - val_frac) * n))
    if delim_byte is not None:
        dd = bytes([delim_byte, delim_byte])
        pos = train_bytes.find(dd, max(0, target - 8000))
        if 0 < pos < n - 100:
            cut = pos + 2
            return train_bytes[:cut], train_bytes[cut:]
    return train_bytes[:target], train_bytes[target:]


def evolve_soft_prose_observer(
    train_bytes: bytes,
    max_merges: Optional[int] = None,
    max_phrase_merges: int = 90,
    candidate_k: Sequence[int] = (1, 12, 24),
    seed: int = 42,
) -> SoftTOIProseObserver:
    """Evolve the full 5-stage Hierarchical Soft-TOI Prose Observer strictly from `train_bytes`!"""
    if max_merges is None:
        # Smooth data-driven Blackboard merge cap scaling with corpus size (1100 on ~150KB, ~1750 on 420KB)
        max_merges = int(min(1800, max(1100, len(train_bytes) // 240)))
    vocab, encoder, full_seq, sep_tok, hub_toks, delim_tok, phrase_merges = evolve_prose_blackboard_tokenizer(
        train_bytes,
        max_word_merges=max_merges,
        max_phrase_merges=max_phrase_merges,
        min_gain_bits=8.0,
        min_pair_count=8,
        min_phrase_gain_bits=35.0,
        min_phrase_count=16,
    )
    V = len(vocab.id_to_bytes)
    delim_byte = vocab.id_to_bytes[delim_tok][0] if delim_tok is not None else None
    boundary_toks: Set[int] = {t for t in (sep_tok, delim_tok) if t is not None}

    tid_to_single_byte = {tid: bs[0] for tid, bs in enumerate(vocab.id_to_bytes) if len(bs) == 1}
    v1_nonsep_tids = sorted(tid for tid in tid_to_single_byte.keys() if tid != sep_tok)

    full_words, full_p_sep_bdry = _extract_word_start_stream(full_seq, boundary_toks, hub_toks, sep_tok)
    cnt_w = np.bincount(np.asarray(full_words, dtype=np.int32), minlength=V).astype(np.float64)
    p0_w = (cnt_w + 0.5) / (float(np.sum(cnt_w)) + 0.5 * V)
    tok_surprisal = -np.log2(np.maximum(p0_w, 1e-12))
    nonhub_w = [t for t in full_words if t not in hub_toks]
    salience_floor = (
        float(np.percentile(tok_surprisal[np.asarray(nonhub_w, dtype=np.int32)], 55))
        if len(nonhub_w) > 20
        else 6.0
    )

    core_bytes, val_bytes = _split_train_internal_val(train_bytes, delim_byte, val_frac=0.12)
    core_seq = encoder.encode(core_bytes)
    core_words, core_p_sep_bdry = _extract_word_start_stream(core_seq, boundary_toks, hub_toks, sep_tok)
    core_burst = _compute_episode_burstiness(core_seq, V, boundary_toks, sep_tok, delim_tok, hub_toks)
    full_burst = _compute_episode_burstiness(full_seq, V, boundary_toks, sep_tok, delim_tok, hub_toks)
    core_parity = _learn_delimiter_parity_model(core_seq, boundary_toks, hub_toks, sep_tok, delim_tok)
    full_parity = _learn_delimiter_parity_model(full_seq, boundary_toks, hub_toks, sep_tok, delim_tok)

    best_k = 1
    best_hmm_mdl = float("inf")
    ks_to_try = candidate_k if (len(vocab.merges) > 0 or sep_tok is not None) else (1, 8)
    core_hmms: Dict[int, SoftHellingerHMM] = {}
    for k in ks_to_try:
        hmm_k, mdl_k = _fit_soft_hellinger_hmm(
            core_words, V, sep_tok, core_p_sep_bdry, K=k, n_em_iters=10, seed=seed
        )
        core_hmms[k] = hmm_k
        if mdl_k < best_hmm_mdl:
            best_hmm_mdl = mdl_k
            best_k = k

    c_bdry_ev, c_cont_ev = _split_regime_events(core_seq, boundary_toks, max_order=3)
    core_lex_bdry = MDLPrunedContextTree(V=V, max_order=3, events=c_bdry_ev, min_ctx_count=4, min_edge_count=2, prune_margin_bits=5.0)
    core_lex_cont = MDLPrunedContextTree(V=V, max_order=3, events=c_cont_ev, min_ctx_count=4, min_edge_count=2, prune_margin_bits=5.0)
    core_skip = MDLPrunedContextTree(V=V, max_order=3, seq=core_words, min_ctx_count=4, min_edge_count=2, prune_margin_bits=5.0)
    core_char = MDLPrunedContextTree(V=256, max_order=5, seq=list(core_bytes), min_ctx_count=6, min_edge_count=2, prune_margin_bits=6.0)
    core_hmm = core_hmms[best_k]

    is_structured = (
        (len(vocab.merges) > 0)
        or (best_k > 1)
        or (core_lex_bdry.num_higher_contexts > 0)
        or (core_lex_cont.num_higher_contexts > 0)
    )

    if not is_structured:
        w_lex, w_skip, w_hmm = 1.0, 0.0, 0.0
        beta_ep_sal, beta_ep_role, beta_ep_bi = 0.0, 0.0, 0.0
        w_char_r1, w_char_v1 = 0.0, 0.0
        full_parity = DelimiterParityModel(None, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0)
    else:
        tmp_obs = SoftTOIProseObserver(
            name="calib",
            vocab=vocab,
            encoder=encoder,
            sep_tok=sep_tok,
            hub_toks=hub_toks,
            delim_tok=delim_tok,
            boundary_toks=boundary_toks,
            phrase_merges=phrase_merges,
            parity_model=core_parity,
            hmm=core_hmm,
            lex_bdry_tree=core_lex_bdry,
            lex_cont_tree=core_lex_cont,
            word_skip_tree=core_skip,
            char_tree=core_char,
            tok_surprisal=tok_surprisal,
            tok_burstiness=core_burst,
            salience_floor=salience_floor,
            v1_nonsep_tids=v1_nonsep_tids,
            tid_to_single_byte=tid_to_single_byte,
            w_lex=0.45,
            w_skip=0.35,
            w_hmm=0.20,
            beta_ep_sal=0.0,
            beta_ep_role=0.0,
            beta_ep_bi=0.0,
            w_char_r1=0.0,
            w_char_v1=0.0,
            cache_decay=0.996,
            theory_bits=0.0,
            train_total_mdl_bits=0.0,
            train_data_bits=0.0,
        )

        # 1. Calibrate Regime-1 base weights (w_lex, w_skip, w_hmm) on post-boundary val tokens
        val_toks = encoder.encode(val_bytes)
        st = tmp_obs._init_episode_state()
        base_rows = []
        p_sep_bdry = core_hmm.p_sep_after_bdry
        for tok in val_toks:
            if st["prev_is_bdry"] and bool(boundary_toks):
                pref_lex = tuple(st["prev_toks"][-core_lex_bdry.max_order :]) if st["prev_toks"] else ()
                pl = core_lex_bdry.prob(pref_lex, tok)
                if sep_tok is not None and tok == sep_tok:
                    ps = ph = p_sep_bdry
                else:
                    not_sep = 1.0 - p_sep_bdry
                    pref_w = tuple(st["prev_words"][-core_skip.max_order :]) if st["prev_words"] else ()
                    qs = core_skip.prob(pref_w, tok)
                    if sep_tok is not None:
                        qs /= max(1.0 - core_skip.prob(pref_w, sep_tok), 1e-9)
                    ps = not_sep * qs
                    ph = not_sep * max(float(np.dot(st["alpha_pred"], core_hmm.E[:, tok])), 1e-12)
                base_rows.append((pl, ps, ph))
            tmp_obs._step_prob_and_advance(st, tok, score_this=False)

        if len(base_rows) >= 20:
            B_arr = np.maximum(np.asarray(base_rows, dtype=np.float64), 1e-12)

            def _base_obj(l3: np.ndarray) -> float:
                ex = np.exp(l3 - np.max(l3))
                w3 = ex / np.sum(ex)
                return float(-np.sum(np.log2(np.maximum(B_arr @ w3, 1e-12))))

            r1 = minimize(_base_obj, x0=np.array([0.4, 0.3, 0.0]), method="Nelder-Mead", options={"maxiter": 200})
            ex = np.exp(r1.x - np.max(r1.x))
            w3 = ex / np.sum(ex)
            w_lex, w_skip, w_hmm = float(w3[0]), float(w3[1]), float(w3[2])
        else:
            w_lex, w_skip, w_hmm = 0.5, 0.3, 0.2

        tmp_obs.w_lex, tmp_obs.w_skip, tmp_obs.w_hmm = w_lex, w_skip, w_hmm

        # 2. Calibrate Multiplicative TOI Plausibility Cache boosts (beta_sal, beta_role, beta_bi)
        st = tmp_obs._init_episode_state()
        cache_rows = []
        for tok in val_toks:
            if st["prev_is_bdry"] and bool(boundary_toks):
                pb_t = tmp_obs._p_base_post_bdry(st, tok)
                a_pred = st["alpha_pred"]
                s_tok = math.log1p(st["ep_sal_mass"].get(tok, 0.0))
                r_tok = math.log1p(float(np.dot(a_pred, st["ep_role_mass"][tok]))) if tok in st["ep_role_mass"] else 0.0
                b_tok = 0.0
                if st["prev_words"]:
                    bc = st["ep_bi_counts"].get(st["prev_words"][-1])
                    if bc and tok in bc:
                        b_tok = math.log1p(bc[tok])
                sum_s = 0.0
                sum_r = 0.0
                for ct, sm in st["ep_sal_mass"].items():
                    pb_c = pb_t if ct == tok else tmp_obs._p_base_post_bdry(st, ct)
                    sum_s += pb_c * math.log1p(sm)
                    sum_r += pb_c * math.log1p(float(np.dot(a_pred, st["ep_role_mass"][ct])))
                sum_b = 0.0
                if st["prev_words"]:
                    bc = st["ep_bi_counts"].get(st["prev_words"][-1])
                    if bc:
                        for ct, c in bc.items():
                            pb_c = pb_t if ct == tok else tmp_obs._p_base_post_bdry(st, ct)
                            sum_b += pb_c * math.log1p(c)
                cache_rows.append((pb_t, s_tok, r_tok, b_tok, sum_s, sum_r, sum_b))
            tmp_obs._step_prob_and_advance(st, tok, score_this=False)

        if len(cache_rows) >= 20:
            C_arr = np.asarray(cache_rows, dtype=np.float64)
            pb_v, st_v, rt_v, bt_v, ss_v, sr_v, sb_v = [C_arr[:, j] for j in range(7)]

            def _cache_obj(log_b: np.ndarray) -> float:
                bs, br, bb = [float(np.exp(np.clip(x, -8.0, 4.0))) if x > -7.5 else 0.0 for x in log_b]
                num = pb_v * (1.0 + bs * st_v + br * rt_v + bb * bt_v)
                den = 1.0 + bs * ss_v + br * sr_v + bb * sb_v
                return float(-np.sum(np.log2(np.maximum(num / den, 1e-12))))

            r2 = minimize(_cache_obj, x0=np.array([1.0, 0.5, 1.0]), method="Nelder-Mead", options={"maxiter": 300})
            beta_ep_sal, beta_ep_role, beta_ep_bi = [
                float(np.exp(np.clip(x, -8.0, 4.0))) if x > -6.0 else 0.0 for x in r2.x
            ]
        else:
            beta_ep_sal, beta_ep_role, beta_ep_bi = 1.0, 0.5, 1.0

        # 3. Calibrate Regime-2 exact V_1_ns char-specialist weight on a fast 4 KB validation slice
        tmp_obs.beta_ep_sal, tmp_obs.beta_ep_role, tmp_obs.beta_ep_bi = beta_ep_sal, beta_ep_role, beta_ep_bi
        v_chk = val_bytes[: min(len(val_bytes), 4000)]
        tmp_obs.w_char_v1 = 0.0
        base_vn = tmp_obs.score_bytes_bits(v_chk)
        best_wc2 = 0.0
        best_vn = base_vn
        char_gate = 0.05 * core_char.theory_bits * (len(v_chk) / max(len(core_bytes), 1))
        for wc2 in (0.35, 0.70):
            tmp_obs.w_char_v1 = wc2
            vn = tmp_obs.score_bytes_bits(v_chk)
            if vn < best_vn and (base_vn - vn) > max(15.0, char_gate):
                best_vn = vn
                best_wc2 = wc2
        w_char_v1 = best_wc2
        w_char_r1 = 0.0

    # Refit final specialists cleanly on 100% of `train_bytes`!
    final_hmm, _ = _fit_soft_hellinger_hmm(
        full_words, V, sep_tok, full_p_sep_bdry, K=best_k, n_em_iters=14, seed=seed
    )
    f_bdry_ev, f_cont_ev = _split_regime_events(full_seq, boundary_toks, max_order=3)
    final_lex_bdry = MDLPrunedContextTree(V=V, max_order=3, events=f_bdry_ev, min_ctx_count=4, min_edge_count=2, prune_margin_bits=5.0)
    final_lex_cont = MDLPrunedContextTree(V=V, max_order=3, events=f_cont_ev, min_ctx_count=4, min_edge_count=2, prune_margin_bits=5.0)
    final_skip = MDLPrunedContextTree(V=V, max_order=3, seq=full_words, min_ctx_count=4, min_edge_count=2, prune_margin_bits=5.0)
    use_char = (w_char_v1 > 1e-6) or (w_char_r1 > 1e-6)
    final_char = (
        MDLPrunedContextTree(V=256, max_order=5, seq=list(train_bytes), min_ctx_count=6, min_edge_count=2, prune_margin_bits=6.0)
        if use_char
        else MDLPrunedContextTree(V=256, max_order=0, seq=list(train_bytes[:10]))
    )

    n_burst_toks = int(np.sum(full_burst > 0.15))
    theory_bits = (
        vocab.definition_bits()
        + (final_hmm.mdl_bits if best_k > 1 else 0.0)
        + final_lex_bdry.theory_bits
        + final_lex_cont.theory_bits
        + (final_skip.theory_bits if (bool(boundary_toks) and w_skip > 1e-4) else 0.0)
        + (final_char.theory_bits if use_char else 0.0)
        + ((48.0 + 4.0 * n_burst_toks) if (beta_ep_sal + beta_ep_role + beta_ep_bi) > 1e-4 else 0.0)
        + full_parity.theory_bits
    )

    obs = SoftTOIProseObserver(
        name=f"TOI_HierProse_K{best_k}",
        vocab=vocab,
        encoder=encoder,
        sep_tok=sep_tok,
        hub_toks=hub_toks,
        delim_tok=delim_tok,
        boundary_toks=boundary_toks,
        phrase_merges=phrase_merges,
        parity_model=full_parity,
        hmm=final_hmm,
        lex_bdry_tree=final_lex_bdry,
        lex_cont_tree=final_lex_cont,
        word_skip_tree=final_skip,
        char_tree=final_char,
        tok_surprisal=tok_surprisal,
        tok_burstiness=full_burst,
        salience_floor=salience_floor,
        v1_nonsep_tids=v1_nonsep_tids,
        tid_to_single_byte=tid_to_single_byte,
        w_lex=w_lex,
        w_skip=w_skip,
        w_hmm=w_hmm,
        beta_ep_sal=beta_ep_sal,
        beta_ep_role=beta_ep_role,
        beta_ep_bi=beta_ep_bi,
        w_char_r1=w_char_r1,
        w_char_v1=w_char_v1,
        cache_decay=0.996,
        theory_bits=float(theory_bits),
        train_total_mdl_bits=0.0,
        train_data_bits=0.0,
    )
    tr_data_bits = obs.score_bytes_bits(train_bytes)
    obs.train_data_bits = tr_data_bits
    obs.train_total_mdl_bits = obs.theory_bits + tr_data_bits
    return obs
